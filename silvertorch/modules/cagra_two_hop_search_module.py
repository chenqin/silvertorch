# SPDX-License-Identifier: Apache-2.0

# pyre-unsafe

from typing import Optional, Tuple

import silvertorch.ops._load_ops  # noqa: F401
import torch
import torch.nn as nn
from silvertorch.ops import _load_cuvs_ops

_METRICS = ("inner_product", "l2")


class CagraTwoHopSearchModule(nn.Module):
    """Module wrapping the filtered CAGRA graph search (cuVS PASSING_TWO_HOP).

    Stores the index as two buffers, the embedding table and the CAGRA graph, and
    searches it under SilverTorch filtering bit masks (int64, MSB-first, as returned by
    bloom_index_search_batch with return_bool_mask=False). Mask bit i and the returned
    indices are row positions: table, graph and masks must share one row order.

    The search needs the optional cuVS extension (built with SILVERTORCH_CUVS_PREFIX)
    and CUDA buffers. Construction and import work on every build; forward raises
    RuntimeError when the extension is absent.

    Build through CagraTwoHopSearchModuleBuilder, which zero-pads the table to the row
    width cuVS needs and builds or validates the graph. As with the other modules,
    load_state_dict into a fresh module reports a size mismatch against the empty
    placeholder buffers: set buffers of the right shape first. The state dict holds
    the two buffers only: pass the constructor arguments again, query_dim included
    (without it queries of the unpadded width are no longer padded).

    Unlike the Bloom modules, this module cannot be compiled with torch.jit.script.

    Args:
        metric: "inner_product" or "l2". Must be the metric the graph was built for.
        itopk_size: cuVS search parameter. k may not exceed
            32 * max(search_width, ceil(itopk_size / 32)).
        search_width: cuVS search parameter.
        max_iterations: cuVS search parameter; 0 lets cuVS choose.
        num_random_samplings: cuVS search parameter.
        scan_below_pass_count: Queries whose mask passes fewer rows than this are
            flagged in the use_scan output. None flags nothing. The count is taken
            from the mask as given, so Bloom false positives are included.
        query_dim: Width of the queries before zero-padding, when the table was
            padded. Queries of this width are zero-padded to the table width.
        invalid_index_value: Fill value of unfilled index slots.
    """

    def __init__(
        self,
        metric: str,
        itopk_size: int = 64,
        search_width: int = 1,
        max_iterations: int = 0,
        num_random_samplings: int = 1,
        scan_below_pass_count: Optional[int] = None,
        query_dim: Optional[int] = None,
        invalid_index_value: int = -1,
    ) -> None:
        super().__init__()
        if metric not in _METRICS:
            raise ValueError(f'metric must be "inner_product" or "l2" (got "{metric}")')
        self.metric = metric
        self.itopk_size = itopk_size
        self.search_width = search_width
        self.max_iterations = max_iterations
        self.num_random_samplings = num_random_samplings
        self.scan_below_pass_count = scan_below_pass_count
        self.query_dim = query_dim
        self.invalid_index_value = invalid_index_value
        self.register_buffer("embeddings", torch.empty(0, dtype=torch.float32))
        self.register_buffer("graph", torch.empty(0, dtype=torch.int32))

    def set_embeddings(self, embeddings: torch.Tensor) -> None:
        self.embeddings = embeddings

    def set_graph(self, graph: torch.Tensor) -> None:
        """int32 (N, G) row positions in [0, N). Not checked here or by the search;
        CagraTwoHopSearchModuleBuilder.set_graph checks the range once."""
        self.graph = graph

    def forward(
        self,
        queries: torch.Tensor,
        k: int,
        filtering_bit_mask: torch.Tensor,
        filtering_bit_index: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Search the graph under per-query filter masks.

        Args:
            queries: (B, D) or, when query_dim is set, (B, query_dim). Cast to the
                dtype of the table.
            k: Number of results per query.
            filtering_bit_mask: int64 (M, W), MSB-first: row i is bit 63 - (i % 64)
                of word i / 64. A Bloom mask is accepted as is.
            filtering_bit_index: Optional int64 (B,): query b uses mask row
                filtering_bit_index[b]. Without it M must equal B.

        Returns:
            Tuple of (scores, indices, use_scan). scores is float32 (B, k): dot
            products, descending, for "inner_product"; squared L2 distances,
            ascending, for "l2". indices is int32 (B, k) row positions, with
            invalid_index_value in unfilled slots. use_scan is bool (B,): True where
            the query's mask passes fewer than scan_below_pass_count rows. It is a
            routing hint only: the graph search has run for every query, and the
            caller may overwrite the flagged rows with a scan (fused_kmean_ann) over
            the same mask rows.
        """
        _load_cuvs_ops.require_cuvs()
        embeddings = self.embeddings
        if embeddings.dim() != 2 or self.graph.dim() != 2:
            raise RuntimeError(
                "CagraTwoHopSearchModule: embeddings and graph must be set before "
                "forward (use CagraTwoHopSearchModuleBuilder)"
            )

        queries = queries.to(embeddings.dtype)
        table_dim = embeddings.size(1)
        if (
            self.query_dim is not None
            and queries.dim() == 2
            and queries.size(1) == self.query_dim
            and self.query_dim < table_dim
        ):
            queries = torch.nn.functional.pad(queries, (0, table_dim - self.query_dim))
        queries = queries.contiguous()

        bitset, pass_counts = torch.ops.st.filtering_bit_mask_to_bitset(
            filtering_bit_mask, embeddings.size(0)
        )

        # The search validates filtering_bit_index; it must run before the gather
        # below, where an out-of-range index on CUDA is a device assert.
        scores, indices = self._search(queries, k, bitset, filtering_bit_index)

        if filtering_bit_index is None:
            per_query = pass_counts
        else:
            per_query = pass_counts[filtering_bit_index]
        if self.scan_below_pass_count is None:
            use_scan = torch.zeros_like(per_query, dtype=torch.bool)
        else:
            use_scan = per_query < self.scan_below_pass_count
        return scores, indices, use_scan

    def _search(
        self,
        queries: torch.Tensor,
        k: int,
        bitset: torch.Tensor,
        filtering_bit_index: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.st.cagra_two_hop_search(
            self.embeddings,
            self.graph,
            queries,
            k,
            self.metric,
            bitset,
            filtering_bit_index,
            self.itopk_size,
            self.search_width,
            self.max_iterations,
            self.num_random_samplings,
            self.invalid_index_value,
        )
