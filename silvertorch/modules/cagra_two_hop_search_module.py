# SPDX-License-Identifier: Apache-2.0

# pyre-unsafe

from typing import Optional, Tuple

import silvertorch.ops._load_ops  # noqa: F401
import torch
import torch.nn as nn
from silvertorch.ops import _load_cuvs_ops
from silvertorch.ops.cagra_utils import rerank_candidates

_FLT_MAX = float(torch.finfo(torch.float32).max)

_METRICS = ("inner_product", "l2")


class CagraTwoHopSearchModule(nn.Module):
    """Module wrapping the filtered CAGRA graph search (cuVS PASSING_TWO_HOP).

    Stores the index as two buffers, the embedding table and the CAGRA graph, and
    searches it under SilverTorch filtering bit masks (int64, MSB-first, as returned by
    bloom_index_search_batch with return_bool_mask=False). Mask bit i and the returned
    indices are row positions: table, graph and masks must share one row order.

    The search needs the optional cuVS extension (built with SILVERTORCH_WITH_CUVS=1)
    and CUDA buffers. Construction and import work on every build; forward raises
    RuntimeError when the extension is absent.

    Build through CagraTwoHopSearchModuleBuilder, which zero-pads the table to the row
    width cuVS needs and builds or validates the graph. As with the other modules,
    load_state_dict into a fresh module reports a size mismatch against the empty
    placeholder buffers: set buffers of the right shape first. The state dict holds
    the two buffers only: pass the constructor arguments again, query_dim included
    (without it queries of the unpadded width are no longer padded).

    The table may be float32, float16 or int8. An int8 table is searched as the
    integers it holds and takes int8 queries, quantized by the caller the way the
    rows were; float queries are rejected, not cast (a cast would truncate them).

    Optional re-rank: after set_rerank_embeddings(table) the module searches for
    rerank_candidates rows per query (k when that is None), then re-scores them on
    that full-precision table with silvertorch.ops.cagra_utils.rerank_candidates and
    returns the best k. The re-rank table is a third buffer, "rerank_embeddings",
    that exists only once it has been set, so a state dict saved with it has three
    keys: call set_rerank_embeddings with a table of the right shape before
    load_state_dict, or the key is reported as unexpected. The re-rank is ordinary
    torch code after the search op, not part of it.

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
        rerank_candidates: Rows searched per query when a re-rank table is set;
            None means k. It is the caller's choice: no default count is claimed.
            Values below k are raised to k, and the count is bound like k by
            32 * max(search_width, ceil(itopk_size / 32)). Ignored without a
            re-rank table.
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
        rerank_candidates: Optional[int] = None,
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
        if rerank_candidates is not None and rerank_candidates < 1:
            raise ValueError(
                f"rerank_candidates must be positive or None (got {rerank_candidates})"
            )
        self.rerank_candidates = rerank_candidates
        self.register_buffer("embeddings", torch.empty(0, dtype=torch.float32))
        self.register_buffer("graph", torch.empty(0, dtype=torch.int32))

    def set_embeddings(self, embeddings: torch.Tensor) -> None:
        self.embeddings = embeddings

    def set_graph(self, graph: torch.Tensor) -> None:
        """int32 (N, G) row positions in [0, N). Not checked here or by the search;
        CagraTwoHopSearchModuleBuilder.set_graph checks the range once."""
        self.graph = graph

    def set_rerank_embeddings(self, rerank_embeddings: torch.Tensor) -> None:
        """Full-precision table for the re-rank step: float32 or float16 (N, R), in
        the row order of the search table, on any device (move it with the module or
        beforehand). Its width R is the width of the float queries: the unpadded
        table, as a rule. Setting it turns the re-rank on."""
        if rerank_embeddings.dim() != 2 or rerank_embeddings.dtype not in (
            torch.float32,
            torch.float16,
        ):
            raise ValueError(
                "rerank_embeddings must be a 2-D float32 or float16 tensor "
                f"(got {tuple(rerank_embeddings.shape)}, {rerank_embeddings.dtype})"
            )
        if "rerank_embeddings" in self._buffers:
            self.rerank_embeddings = rerank_embeddings
        else:
            self.register_buffer("rerank_embeddings", rerank_embeddings)

    def forward(
        self,
        queries: torch.Tensor,
        k: int,
        filtering_bit_mask: torch.Tensor,
        filtering_bit_index: Optional[torch.Tensor] = None,
        rerank_queries: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Search the graph under per-query filter masks.

        Args:
            queries: (B, D) or, when query_dim is set, (B, query_dim). For a float
                table they are cast to its dtype. For an int8 table they must be
                int8 already.
            k: Number of results per query.
            filtering_bit_mask: int64 (M, W), MSB-first: row i is bit 63 - (i % 64)
                of word i / 64. A Bloom mask is accepted as is.
            filtering_bit_index: Optional int64 (B,): query b uses mask row
                filtering_bit_index[b]. Without it M must equal B.
            rerank_queries: Float (B, R) queries for the re-rank table, R its
                width. Needed when a re-rank table is set and queries are int8;
                otherwise the float queries given are used, cut or zero-padded
                between query_dim and the table width as needed. Not allowed
                without a re-rank table.

        Returns:
            Tuple of (scores, indices, use_scan). scores is float32 (B, k): dot
            products, descending, for "inner_product"; squared L2 distances,
            ascending, for "l2". indices is int32 (B, k) row positions, with
            invalid_index_value in unfilled slots. use_scan is bool (B,): True where
            the query's mask passes fewer than scan_below_pass_count rows. It is a
            routing hint only: the graph search has run for every query, and the
            caller may overwrite the flagged rows with a scan (fused_kmean_ann) over
            the same mask rows.

            With a re-rank table, scores are the float32 scores of that table for
            the returned rows (same sign and order conventions, same fill values),
            and indices are the best k of the searched candidates. They are on
            the device of the re-rank table: keep it on the device of the search
            table to get all three outputs on one device.
        """
        _load_cuvs_ops.require_cuvs()
        embeddings = self.embeddings
        if embeddings.dim() != 2 or self.graph.dim() != 2:
            raise RuntimeError(
                "CagraTwoHopSearchModule: embeddings and graph must be set before "
                "forward (use CagraTwoHopSearchModuleBuilder)"
            )

        rerank_table = self._buffers.get("rerank_embeddings")
        if rerank_queries is not None and rerank_table is None:
            raise ValueError(
                "CagraTwoHopSearchModule: rerank_queries were given but no re-rank "
                "table is set (use set_rerank_embeddings)"
            )
        float_queries = queries if rerank_queries is None else rerank_queries
        if rerank_table is not None:
            if rerank_table.dim() != 2 or rerank_table.size(0) != embeddings.size(0):
                raise RuntimeError(
                    "CagraTwoHopSearchModule: rerank_embeddings must have the "
                    f"{embeddings.size(0)} rows of embeddings "
                    f"(got shape {tuple(rerank_table.shape)})"
                )
            if not float_queries.is_floating_point():
                raise ValueError(
                    "CagraTwoHopSearchModule: the re-rank needs floating-point "
                    f"queries (got {float_queries.dtype}); pass rerank_queries"
                )

        if embeddings.dtype == torch.int8:
            if queries.dtype != torch.int8:
                raise ValueError(
                    "CagraTwoHopSearchModule: an int8 table needs int8 queries, "
                    f"quantized like its rows (got {queries.dtype}); a cast would "
                    "truncate them"
                )
        else:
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
        if rerank_table is None:
            scores, indices = self._search(queries, k, bitset, filtering_bit_index)
        else:
            count = max(k, self.rerank_candidates or k)
            _, candidates = self._search(queries, count, bitset, filtering_bit_index)
            scores, indices = self._rerank(
                rerank_table, float_queries, candidates, k, table_dim
            )

        if filtering_bit_index is None:
            per_query = pass_counts
        else:
            per_query = pass_counts[filtering_bit_index]
        if self.scan_below_pass_count is None:
            use_scan = torch.zeros_like(per_query, dtype=torch.bool)
        else:
            use_scan = per_query < self.scan_below_pass_count
        return scores, indices, use_scan

    def _rerank(
        self,
        rerank_table: torch.Tensor,
        float_queries: torch.Tensor,
        candidates: torch.Tensor,
        k: int,
        table_dim: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The re-rank step, in the output contract of the search: float32 scores
        with -FLT_MAX / +FLT_MAX and int32 indices with invalid_index_value in the
        unfilled slots."""
        width = rerank_table.size(1)
        if float_queries.dim() == 2 and float_queries.size(1) != width:
            given = float_queries.size(1)
            # Only the zero columns of the padding may be dropped or added.
            if self.query_dim is not None and self.query_dim <= width <= table_dim:
                if given == self.query_dim:
                    float_queries = torch.nn.functional.pad(
                        float_queries, (0, width - given)
                    )
                elif given == table_dim:
                    float_queries = float_queries[:, :width]
        scores, indices = rerank_candidates(
            rerank_table,
            float_queries,
            candidates,
            k,
            self.metric,
            self.invalid_index_value,
        )
        worst = -_FLT_MAX if self.metric == "inner_product" else _FLT_MAX
        unfilled = indices == self.invalid_index_value
        scores = scores.masked_fill(unfilled, worst)
        return scores, indices.to(torch.int32)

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
