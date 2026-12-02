# SPDX-License-Identifier: Apache-2.0

# pyre-unsafe

from typing import Optional

import silvertorch.ops._load_ops  # noqa: F401
import torch
from silvertorch.modules.cagra_two_hop_search_module import CagraTwoHopSearchModule
from silvertorch.ops import _load_cuvs_ops
from silvertorch.ops.cagra_utils import pad_rows_for_cagra

# Upper bound on the graph degree of the MULTI_CTA search in cuVS.
_MAX_GRAPH_DEGREE = 224


class CagraTwoHopSearchModuleBuilder:
    """Builder for constructing CagraTwoHopSearchModule instances.

    Example, building the graph with cuVS (needs the cuVS extension and CUDA)::

        module = (
            CagraTwoHopSearchModuleBuilder(metric="inner_product")
            .set_embeddings(embeddings)
            .set_search_params(itopk_size=256)
            .set_device(torch.device("cuda"))
            .build()
        )

    Or with a graph from another source (int32 (N, G), row positions)::

        module = (
            CagraTwoHopSearchModuleBuilder(metric="l2")
            .set_embeddings(embeddings)
            .set_graph(graph)
            .build()
        )

    An int8 table with a re-rank on the float rows it was quantized from::

        module = (
            CagraTwoHopSearchModuleBuilder(metric="inner_product")
            .set_embeddings(int8_rows)
            .set_rerank(float_rows, candidates=20)   # your count; no default
            .set_device(torch.device("cuda"))
            .build()
        )
        scores, indices, use_scan = module(int8_queries, 10, mask,
                                           rerank_queries=float_queries)

    The embeddings (float32, float16 or int8) must be in the row order of the
    filter masks. build() zero-pads
    the table to the row width cuVS needs (a multiple of 16 bytes) and records the
    original width as the module's query_dim, so the module accepts queries of the
    original width. When no padding or realignment is needed the module's buffer
    shares storage with the tensor given.

    Args:
        metric: "inner_product" or "l2".
    """

    def __init__(self, metric: str) -> None:
        if metric not in ("inner_product", "l2"):
            raise ValueError(f'metric must be "inner_product" or "l2" (got "{metric}")')
        self._metric = metric
        self._embeddings: Optional[torch.Tensor] = None
        self._graph: Optional[torch.Tensor] = None
        self._graph_degree: int = 64
        self._intermediate_graph_degree: int = 128
        self._itopk_size: int = 64
        self._search_width: int = 1
        self._max_iterations: int = 0
        self._num_random_samplings: int = 1
        self._scan_below_pass_count: Optional[int] = None
        self._invalid_index_value: int = -1
        self._device: Optional[torch.device] = None
        self._rerank_embeddings: Optional[torch.Tensor] = None
        self._rerank_candidates: Optional[int] = None

    def set_embeddings(
        self, embeddings: torch.Tensor
    ) -> "CagraTwoHopSearchModuleBuilder":
        self._embeddings = embeddings
        return self

    def set_graph(self, graph: torch.Tensor) -> "CagraTwoHopSearchModuleBuilder":
        """Optional. Without a graph, build() builds one with cuVS."""
        self._graph = graph
        return self

    def set_graph_build_params(
        self, graph_degree: int = 64, intermediate_graph_degree: int = 128
    ) -> "CagraTwoHopSearchModuleBuilder":
        """Degrees of the graph build. Unused when a graph is supplied."""
        self._graph_degree = graph_degree
        self._intermediate_graph_degree = intermediate_graph_degree
        return self

    def set_search_params(
        self,
        itopk_size: int = 64,
        search_width: int = 1,
        max_iterations: int = 0,
        num_random_samplings: int = 1,
    ) -> "CagraTwoHopSearchModuleBuilder":
        self._itopk_size = itopk_size
        self._search_width = search_width
        self._max_iterations = max_iterations
        self._num_random_samplings = num_random_samplings
        return self

    def set_scan_below_pass_count(
        self, count: Optional[int]
    ) -> "CagraTwoHopSearchModuleBuilder":
        self._scan_below_pass_count = count
        return self

    def set_invalid_index_value(self, value: int) -> "CagraTwoHopSearchModuleBuilder":
        self._invalid_index_value = value
        return self

    def set_rerank(
        self, rerank_embeddings: torch.Tensor, candidates: Optional[int] = None
    ) -> "CagraTwoHopSearchModuleBuilder":
        """Optional. Turns on the module's re-rank step.

        Args:
            rerank_embeddings: Full-precision table, float32 or float16 (N, R), in
                the row order of the embeddings. It is not padded. build() moves it
                to the device given with set_device.
            candidates: Rows searched per query before the re-rank; None means k.
                The caller's choice: no default count is claimed.
        """
        self._rerank_embeddings = rerank_embeddings
        self._rerank_candidates = candidates
        return self

    def set_device(self, device: torch.device) -> "CagraTwoHopSearchModuleBuilder":
        self._device = device
        return self

    def build(self) -> CagraTwoHopSearchModule:
        if self._embeddings is None:
            raise ValueError(
                "embeddings (via set_embeddings) must be set before building"
            )
        embeddings = self._embeddings
        if embeddings.dim() != 2 or embeddings.dtype not in (
            torch.float32,
            torch.float16,
            torch.int8,
        ):
            raise ValueError(
                "embeddings must be a 2-D float32, float16 or int8 tensor "
                f"(got {tuple(embeddings.shape)}, {embeddings.dtype})"
            )
        num_rows = embeddings.size(0)
        if not 1 <= num_rows < 2**31:
            raise ValueError(
                f"embeddings must have between 1 and 2^31 - 1 rows (got {num_rows})"
            )

        rerank_embeddings = self._rerank_embeddings
        if rerank_embeddings is not None:
            if (
                rerank_embeddings.dim() != 2
                or rerank_embeddings.dtype not in (torch.float32, torch.float16)
                or rerank_embeddings.size(0) != num_rows
            ):
                raise ValueError(
                    "the re-rank table must be a float32 or float16 tensor of shape "
                    f"({num_rows}, R) (got {tuple(rerank_embeddings.shape)}, "
                    f"{rerank_embeddings.dtype})"
                )
            if self._rerank_candidates is not None and self._rerank_candidates < 1:
                raise ValueError(
                    "the re-rank candidate count must be positive or None "
                    f"(got {self._rerank_candidates})"
                )
            if self._device is not None:
                rerank_embeddings = rerank_embeddings.to(self._device)

        # Device first, padding second: the alignment rule applies to the memory the
        # search will read.
        if self._device is not None:
            embeddings = embeddings.to(self._device)
        query_dim = embeddings.size(1)
        embeddings = pad_rows_for_cagra(embeddings)

        if self._graph is not None:
            graph = self._validated_graph(self._graph, num_rows, embeddings.device)
        else:
            _load_cuvs_ops.require_cuvs()
            if not embeddings.is_cuda:
                raise ValueError(
                    "building the graph needs CUDA embeddings: call "
                    'set_device(torch.device("cuda")) or pass a CUDA tensor'
                )
            # cuVS allocates outside torch's allocator: hand cached blocks back first.
            torch.cuda.empty_cache()
            graph = torch.ops.st.cagra_build(
                embeddings,
                self._metric,
                self._graph_degree,
                self._intermediate_graph_degree,
            )

        module = CagraTwoHopSearchModule(
            metric=self._metric,
            itopk_size=self._itopk_size,
            search_width=self._search_width,
            max_iterations=self._max_iterations,
            num_random_samplings=self._num_random_samplings,
            scan_below_pass_count=self._scan_below_pass_count,
            query_dim=query_dim,
            invalid_index_value=self._invalid_index_value,
            rerank_candidates=(
                self._rerank_candidates if rerank_embeddings is not None else None
            ),
        )
        module.set_embeddings(embeddings)
        module.set_graph(graph)
        if rerank_embeddings is not None:
            module.set_rerank_embeddings(rerank_embeddings)
        return module

    @staticmethod
    def _validated_graph(
        graph: torch.Tensor, num_rows: int, device: torch.device
    ) -> torch.Tensor:
        """Checks a supplied graph once; the search op does not range-check per call."""
        if graph.dtype != torch.int32 or graph.dim() != 2 or graph.size(0) != num_rows:
            raise ValueError(
                f"graph must be an int32 tensor of shape ({num_rows}, G) "
                f"(got {tuple(graph.shape)}, {graph.dtype})"
            )
        degree = graph.size(1)
        if not 1 <= degree <= _MAX_GRAPH_DEGREE:
            raise ValueError(
                f"graph degree {degree} is outside [1, {_MAX_GRAPH_DEGREE}], "
                "the range of the MULTI_CTA search"
            )
        graph = graph.to(device).contiguous()
        low, high = torch.aminmax(graph)
        low, high = int(low), int(high)
        if low < 0 or high >= num_rows:
            raise ValueError(
                f"graph values must be row positions in [0, {num_rows}) "
                f"(got min {low}, max {high})"
            )
        return graph
