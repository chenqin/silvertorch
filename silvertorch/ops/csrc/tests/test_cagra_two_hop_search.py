# SPDX-License-Identifier: Apache-2.0

# pyre-unsafe

"""Tests for cagra_two_hop_search and cagra_build (the optional cuVS extension).

The whole class needs CUDA and a build with SILVERTORCH_WITH_CUVS=1; it skips
otherwise. An extension that was built but does not load is an error, not a
skip. The search is approximate and its results vary from run to run, so
no test compares ids or recall for equality: every test checks invariants
(returned ids pass their filter, are unique, form a best-first prefix, carry
exact scores, unfilled slots carry the sentinels) and, where stated, a recall
floor against an exact filtered search under the very same mask.
"""

import os
import subprocess
import sys
import threading
import unittest

import silvertorch.ops._load_ops  # noqa: F401
import torch
from silvertorch.ops import cagra_utils
from silvertorch.ops._load_cuvs_ops import HAS_CUVS, LOAD_ERROR

HAS_CUDA = torch.cuda.is_available()

FLT_MAX = float(torch.finfo(torch.float32).max)

# The main fixture: one clustered table, one shared mask.
N_ROWS = 200_000
N_QUERIES = 64
DIM = 64
SEED = 1234
PASS_RATE = 0.02
K = 10
ITOPK = 256

# A second, small table for tests that only need "a graph and a search".
SMALL_ROWS = 20_000
SMALL_DIM = 32
SMALL_PASS_RATE = 0.05

# Recall floors. Measured over 35 runs of these tests on one GPU model (B200):
# 1.0 in most tests, lowest single value 0.9969 with skewed norms, 0.9984 with
# float16 rows and 1.0 with the exact kNN graph. The floors are well below
# those values on purpose: they catch a broken search, not a small shift on
# other hardware or another cuVS build.
RECALL_FLOOR = 0.95
RECALL_FLOOR_SKEWED_NORMS = 0.90
RECALL_FLOOR_FLOAT16 = 0.90
RECALL_FLOOR_EXACT_KNN_GRAPH = 0.5
# int8 rows (the fixture quantized with one global scale), against exact search
# on those int8 rows, counted with ties (see _tie_aware_recall). The values
# seen are in the README; the floors are set the same way as the ones above.
RECALL_FLOOR_INT8 = 0.90
# int8 search for RERANK_CANDIDATES rows, re-ranked on the float rows, against
# exact search on the float rows.
RECALL_FLOOR_INT8_RERANK = 0.90
RERANK_CANDIDATES = 2 * K

_VIOLATION_KEYS = ("failing", "duplicates", "out_of_range", "non_prefix")

_CLEAN_EXIT_SCRIPT = """
import silvertorch.ops._load_ops  # noqa: F401
import torch
from silvertorch.ops import cagra_utils
from silvertorch.ops._load_cuvs_ops import HAS_CUVS, LOAD_ERROR

assert HAS_CUVS, LOAD_ERROR
rows, queries = cagra_utils.make_clustered_data(20000, 8, 32, seed=7, device="cuda")
graph = torch.ops.st.cagra_build(rows, "l2", 32, 64)
gen = torch.Generator()
gen.manual_seed(7)
passes = (torch.rand(1, rows.size(0), generator=gen) < 0.05).to(rows.device)
bitset = cagra_utils.pack_bitset(passes)
index = torch.zeros(queries.size(0), dtype=torch.int64, device=rows.device)
scores, indices = torch.ops.st.cagra_two_hop_search(
    rows, graph, queries, 5, "l2", bitset, index, itopk_size=64
)
assert tuple(indices.shape) == (queries.size(0), 5), tuple(indices.shape)
violations = cagra_utils.count_violations(indices, passes[0])
assert not any(violations.values()), violations
print("CLEAN_EXIT_OK", flush=True)
"""


def _random_passes(m: int, n: int, rate: float, seed: int, device) -> torch.Tensor:
    """bool (m, n), each bit set with probability `rate`. Drawn on the CPU so
    the masks do not depend on the device they are moved to."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return (torch.rand(m, n, generator=gen) < rate).to(device)


def _to_bitset(passes: torch.Tensor) -> torch.Tensor:
    """bool (M, n) -> cuVS bitset through the SilverTorch mask layout and the
    conversion op, the path a Bloom mask takes."""
    mask = cagra_utils.pack_filtering_bit_mask(passes)
    bitset, _ = torch.ops.st.filtering_bit_mask_to_bitset(mask, passes.size(1))
    return bitset


def _search(
    rows, graph, queries, metric, bitset, index=None, k=K, itopk=ITOPK, **kwargs
):
    return torch.ops.st.cagra_two_hop_search(
        rows,
        graph,
        queries,
        k,
        metric,
        bitset,
        filtering_bit_index=index,
        itopk_size=itopk,
        **kwargs,
    )


class TestCagraTwoHopSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # The gate comes before the fixture: setUpClass runs before any test
        # body, so an ungated fixture would error on a default build.
        if not HAS_CUDA:
            raise unittest.SkipTest("CUDA not available")
        # Built but not loadable (a missing cuVS library, an undefined symbol) is a
        # broken build: it must not pass as "not built".
        if LOAD_ERROR is not None:
            raise RuntimeError(LOAD_ERROR)
        if not HAS_CUVS:
            raise unittest.SkipTest("built without SILVERTORCH_WITH_CUVS=1")

        cls.dev = torch.device("cuda")
        cls.rows, cls.queries = cagra_utils.make_clustered_data(
            N_ROWS, N_QUERIES, DIM, seed=SEED, device="cuda"
        )
        cls.graphs = {
            metric: torch.ops.st.cagra_build(cls.rows, metric)
            for metric in ("l2", "inner_product")
        }
        cls.passes = _random_passes(1, N_ROWS, PASS_RATE, SEED, cls.dev)
        cls.mask = cagra_utils.pack_filtering_bit_mask(cls.passes)
        cls.bitset, cls.pass_counts = torch.ops.st.filtering_bit_mask_to_bitset(
            cls.mask, N_ROWS
        )
        cls.zero_index = torch.zeros(N_QUERIES, dtype=torch.int64, device=cls.dev)
        cls.truth = {
            metric: cagra_utils.exact_filtered_topk(
                cls.rows, cls.queries, K, metric, cls.passes[0]
            )
            for metric in ("l2", "inner_product")
        }

    @classmethod
    def tearDownClass(cls) -> None:
        for name in (
            "rows",
            "queries",
            "graphs",
            "passes",
            "mask",
            "bitset",
            "pass_counts",
            "zero_index",
            "truth",
        ):
            if hasattr(cls, name):
                delattr(cls, name)
        if HAS_CUDA:
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _assert_raises_with(self, fragment: str, fn, *args, **kwargs) -> None:
        """fn raises RuntimeError whose message contains `fragment`. A plain
        substring test: the messages are full of regex metacharacters."""
        with self.assertRaises(RuntimeError) as caught:
            fn(*args, **kwargs)
        self.assertIn(fragment, str(caught.exception))

    def _check_invariants(
        self,
        scores: torch.Tensor,
        indices: torch.Tensor,
        passes: torch.Tensor,
        metric: str,
        rows: torch.Tensor,
        queries: torch.Tensor,
        invalid_index_value: int = -1,
        rtol: float = 1e-4,
        atol: float = 1e-4,
    ) -> torch.Tensor:
        """The documented output contract of one search result. `passes` is the
        bool (N,) or (B, N) filter the queries were given; `rows` and `queries`
        are the tensors that were searched. Returns the bool (B, k) map of
        filled slots."""
        n = rows.size(0)
        self.assertEqual(scores.dtype, torch.float32)
        self.assertEqual(indices.dtype, torch.int32)
        self.assertEqual(tuple(scores.shape), tuple(indices.shape))
        self.assertEqual(indices.size(0), queries.size(0))
        self.assertEqual(scores.device, rows.device)
        self.assertEqual(indices.device, rows.device)

        violations = cagra_utils.count_violations(indices, passes, invalid_index_value)
        self.assertEqual(
            {key: int(violations[key]) for key in _VIOLATION_KEYS},
            {key: 0 for key in _VIOLATION_KEYS},
        )

        ids = indices.to(torch.int64)
        valid = (ids >= 0) & (ids < n)
        self.assertTrue(
            bool((ids[~valid] == invalid_index_value).all()),
            "an unfilled slot does not hold invalid_index_value",
        )
        sentinel = FLT_MAX if metric == "l2" else -FLT_MAX
        self.assertTrue(
            bool((scores[~valid] == sentinel).all()),
            "an unfilled slot does not hold the metric's sentinel score",
        )

        # Best first among the filled slots (they form a prefix, checked above).
        s = scores.to(torch.float64)
        both = valid[:, 1:] & valid[:, :-1]
        if metric == "l2":
            ordered = s[:, 1:] >= s[:, :-1]
        else:
            ordered = s[:, 1:] <= s[:, :-1]
        self.assertTrue(bool((ordered | ~both).all()), "scores are not best first")

        # Scores are the metric's exact values for the returned rows.
        gathered = rows[ids.clamp(min=0, max=n - 1)].to(torch.float64)
        q = queries.to(torch.float64).unsqueeze(1)
        if metric == "l2":
            exact = ((gathered - q) ** 2).sum(dim=-1)
        else:
            exact = (gathered * q).sum(dim=-1)
        error = (s - exact).abs()[valid]
        bound = (atol + rtol * exact.abs())[valid]
        if error.numel() > 0:
            self.assertTrue(
                bool((error <= bound).all()),
                f"scores differ from exact values by up to {float(error.max()):.3e}",
            )
        return valid

    def _assert_recall(
        self, indices: torch.Tensor, truth_indices: torch.Tensor, floor: float
    ):
        value = cagra_utils.recall(indices.to(torch.int64), truth_indices)
        self.assertGreaterEqual(value, floor, f"recall {value:.4f}")

    def _tie_aware_recall(
        self, scores: torch.Tensor, truth_scores: torch.Tensor, metric: str
    ) -> float:
        """Recall for integer scores, where rows tie: a result counts when its
        score is at least as good as the k-th exact score, whichever of the
        tied rows it is. `scores` are the search's own scores, which
        _check_invariants has compared with the exact values."""
        kth = truth_scores[:, -1:].to(torch.float64)
        self.assertTrue(bool(torch.isfinite(kth).all()), "a truth row is not full")
        s = scores.to(torch.float64)
        hits = (s <= kth) if metric == "l2" else (s >= kth)
        return float(hits.to(torch.float64).mean())

    def _int8_fixture(self):
        """The main fixture as int8: rows and queries with the rows' scale."""
        rows, scale = cagra_utils.quantize_to_int8(self.rows)
        queries, _ = cagra_utils.quantize_to_int8(self.queries, scale=scale)
        return rows, queries

    def _small_table(
        self, seed: int, n: int = SMALL_ROWS, dim: int = SMALL_DIM, nq: int = N_QUERIES
    ):
        return cagra_utils.make_clustered_data(n, nq, dim, seed=seed, device="cuda")

    # ------------------------------------------------------------------
    # Registration and the basic configurations
    # ------------------------------------------------------------------

    def test_registered(self) -> None:
        self.assertTrue(hasattr(torch.ops.st, "cagra_two_hop_search"))
        self.assertTrue(hasattr(torch.ops.st, "cagra_build"))

    def test_l2_shared_mask(self) -> None:
        self.assertEqual(tuple(self.bitset.shape), (1, 2 * ((N_ROWS + 63) // 64)))
        self.assertEqual(int(self.pass_counts[0]), int(self.passes.sum()))
        scores, indices = _search(
            self.rows,
            self.graphs["l2"],
            self.queries,
            "l2",
            self.bitset,
            self.zero_index,
        )
        self.assertEqual(tuple(indices.shape), (N_QUERIES, K))
        self._check_invariants(
            scores, indices, self.passes[0], "l2", self.rows, self.queries
        )
        self._assert_recall(indices, self.truth["l2"][1], RECALL_FLOOR)

    def test_inner_product_per_query_masks(self) -> None:
        passes = _random_passes(N_QUERIES, N_ROWS, PASS_RATE, SEED + 1, self.dev)
        bitset = _to_bitset(passes)
        self.assertEqual(bitset.size(0), N_QUERIES)
        scores, indices = _search(
            self.rows,
            self.graphs["inner_product"],
            self.queries,
            "inner_product",
            bitset,
        )
        self._check_invariants(
            scores, indices, passes, "inner_product", self.rows, self.queries
        )
        _, truth_indices = cagra_utils.exact_filtered_topk(
            self.rows, self.queries, K, "inner_product", passes
        )
        self._assert_recall(indices, truth_indices, RECALL_FLOOR)

    def test_inner_product_skewed_norms(self) -> None:
        gen = torch.Generator()
        gen.manual_seed(SEED + 2)
        scale = torch.exp(0.5 * torch.randn(N_ROWS, 1, generator=gen)).to(self.dev)
        rows = (self.rows * scale).contiguous()
        graph = torch.ops.st.cagra_build(rows, "inner_product")
        scores, indices = _search(
            rows, graph, self.queries, "inner_product", self.bitset, self.zero_index
        )
        self._check_invariants(
            scores, indices, self.passes[0], "inner_product", rows, self.queries
        )
        _, truth_indices = cagra_utils.exact_filtered_topk(
            rows, self.queries, K, "inner_product", self.passes[0]
        )
        self._assert_recall(indices, truth_indices, RECALL_FLOOR_SKEWED_NORMS)

    # ------------------------------------------------------------------
    # Per-query masks through the index, unfilled slots
    # ------------------------------------------------------------------

    def test_disjoint_masks_through_index(self) -> None:
        # Four disjoint masks of about 2% each. A result row of query b may
        # only come from mask index[b]; an id from any other source (another
        # query's mask, or the filter object's anchor read as a bitset) fails.
        gen = torch.Generator()
        gen.manual_seed(SEED + 3)
        labels = torch.randint(0, 50, (N_ROWS,), generator=gen).to(self.dev)
        passes = torch.stack([labels == m for m in range(4)])
        bitset = _to_bitset(passes)
        index = torch.tensor([3, 1, 0, 2] * 4, dtype=torch.int64, device=self.dev)
        queries = self.queries[:16].contiguous()

        scores, indices = _search(
            self.rows, self.graphs["l2"], queries, "l2", bitset, index
        )
        valid = self._check_invariants(
            scores, indices, passes[index], "l2", self.rows, queries
        )
        owner = labels[indices.to(torch.int64).clamp(min=0)]
        self.assertTrue(bool((owner == index.unsqueeze(1))[valid].all()))
        self.assertTrue(bool(valid.any(dim=1).all()), "a query returned nothing")

    def test_empty_filter(self) -> None:
        passes = torch.zeros(1, N_ROWS, dtype=torch.bool, device=self.dev)
        bitset = _to_bitset(passes)
        for metric in ("l2", "inner_product"):
            with self.subTest(metric=metric):
                scores, indices = _search(
                    self.rows,
                    self.graphs[metric],
                    self.queries,
                    metric,
                    bitset,
                    self.zero_index,
                )
                self.assertEqual(tuple(indices.shape), (N_QUERIES, K))
                self.assertTrue(bool((indices == -1).all()))
                sentinel = FLT_MAX if metric == "l2" else -FLT_MAX
                self.assertTrue(bool((scores == sentinel).all()))

    def _three_row_filter(self):
        passing = torch.tensor([5, N_ROWS // 2, N_ROWS - 1], device=self.dev)
        passes = torch.zeros(1, N_ROWS, dtype=torch.bool, device=self.dev)
        passes[0, passing] = True
        return passes, _to_bitset(passes)

    def test_fewer_than_k_pass(self) -> None:
        passes, bitset = self._three_row_filter()
        scores, indices = _search(
            self.rows, self.graphs["l2"], self.queries, "l2", bitset, self.zero_index
        )
        # Subset of the three rows, unique, a prefix, sentinels behind it.
        valid = self._check_invariants(
            scores, indices, passes[0], "l2", self.rows, self.queries
        )
        # No lower bound per query: the search finds its seed rows by probing
        # random words of the bitset, so under a filter this narrow a query
        # may return nothing. Some query of the batch does find a row.
        found = valid.sum(dim=1)
        self.assertGreaterEqual(int(found.max()), 1)
        self.assertLessEqual(int(found.max()), 3)

    def test_invalid_index_value(self) -> None:
        passes, bitset = self._three_row_filter()
        scores, indices = _search(
            self.rows,
            self.graphs["l2"],
            self.queries,
            "l2",
            bitset,
            self.zero_index,
            invalid_index_value=-7,
        )
        self._check_invariants(
            scores,
            indices,
            passes[0],
            "l2",
            self.rows,
            self.queries,
            invalid_index_value=-7,
        )
        # At most three rows pass, so at least K - 3 slots per query are unfilled.
        self.assertTrue(bool(((indices == -7).sum(dim=1) >= K - 3).all()))
        self.assertFalse(bool((indices == -1).any()))

    # ------------------------------------------------------------------
    # Row width and element type
    # ------------------------------------------------------------------

    def test_dim_65_rejected_and_padded(self) -> None:
        rows, queries = cagra_utils.make_clustered_data(
            N_ROWS, N_QUERIES, 65, seed=SEED + 4, device="cuda"
        )
        # The graph argument only has to get past the device check: the row
        # width is checked before the graph.
        self._assert_raises_with(
            "multiple of 16 bytes",
            _search,
            rows,
            self.graphs["l2"],
            queries,
            "l2",
            self.bitset,
            self.zero_index,
        )
        self._assert_raises_with(
            "multiple of 16 bytes", torch.ops.st.cagra_build, rows, "l2"
        )

        padded_rows = cagra_utils.pad_rows_for_cagra(rows)
        padded_queries = cagra_utils.pad_rows_for_cagra(queries)
        self.assertEqual(tuple(padded_rows.shape), (N_ROWS, 68))
        self.assertEqual(tuple(padded_queries.shape), (N_QUERIES, 68))
        graph = torch.ops.st.cagra_build(padded_rows, "l2")
        scores, indices = _search(
            padded_rows, graph, padded_queries, "l2", self.bitset, self.zero_index
        )
        self._check_invariants(
            scores, indices, self.passes[0], "l2", padded_rows, padded_queries
        )
        # Truth on the unpadded rows: zero columns change no distance.
        _, truth_indices = cagra_utils.exact_filtered_topk(
            rows, queries, K, "l2", self.passes[0]
        )
        self._assert_recall(indices, truth_indices, RECALL_FLOOR)

    def test_float16(self) -> None:
        rows = self.rows.to(torch.float16)
        queries = self.queries.to(torch.float16)
        for metric in ("l2", "inner_product"):
            with self.subTest(metric=metric):
                graph = torch.ops.st.cagra_build(rows, metric)
                self.assertEqual(tuple(graph.shape), (N_ROWS, 64))
                self.assertEqual(graph.dtype, torch.int32)
                scores, indices = _search(
                    rows, graph, queries, metric, self.bitset, self.zero_index
                )
                self._check_invariants(
                    scores,
                    indices,
                    self.passes[0],
                    metric,
                    rows,
                    queries,
                    rtol=2e-2,
                    atol=2e-2,
                )
                # Truth over the float16 values themselves (exact in float32).
                _, truth_indices = cagra_utils.exact_filtered_topk(
                    rows.to(torch.float32),
                    queries.to(torch.float32),
                    K,
                    metric,
                    self.passes[0],
                )
                self._assert_recall(indices, truth_indices, RECALL_FLOOR_FLOAT16)

        # 65 float16 dimensions are 130-byte rows: rejected. Padded to 72
        # dimensions (144 bytes) they work.
        small_rows, small_queries = self._small_table(seed=SEED + 5, dim=65)
        small_rows = small_rows.to(torch.float16)
        small_queries = small_queries.to(torch.float16)
        passes = _random_passes(1, SMALL_ROWS, SMALL_PASS_RATE, SEED + 5, self.dev)
        bitset = _to_bitset(passes)
        dummy_graph = torch.zeros(SMALL_ROWS, 32, dtype=torch.int32, device=self.dev)
        self._assert_raises_with(
            "multiple of 16 bytes",
            _search,
            small_rows,
            dummy_graph,
            small_queries,
            "l2",
            bitset,
            self.zero_index,
        )
        self._assert_raises_with(
            "multiple of 16 bytes", torch.ops.st.cagra_build, small_rows, "l2", 32, 64
        )
        padded_rows = cagra_utils.pad_rows_for_cagra(small_rows)
        padded_queries = cagra_utils.pad_rows_for_cagra(small_queries)
        self.assertEqual(tuple(padded_rows.shape), (SMALL_ROWS, 72))
        self.assertEqual(padded_rows.dtype, torch.float16)
        graph = torch.ops.st.cagra_build(padded_rows, "l2", 32, 64)
        scores, indices = _search(
            padded_rows, graph, padded_queries, "l2", bitset, self.zero_index
        )
        self._check_invariants(
            scores,
            indices,
            passes[0],
            "l2",
            padded_rows,
            padded_queries,
            rtol=2e-2,
            atol=2e-2,
        )

    def test_int8(self) -> None:
        rows, queries = self._int8_fixture()
        self.assertEqual(rows.dtype, torch.int8)
        per_query = _random_passes(N_QUERIES, N_ROWS, 0.05, SEED + 20, self.dev)
        per_query_bitset = _to_bitset(per_query)
        for metric in ("l2", "inner_product"):
            truth_scores, _ = cagra_utils.exact_filtered_topk(
                rows, queries, K, metric, self.passes[0]
            )
            # A graph built on the int8 rows, and the fixture's graph, which
            # was built on the float rows: a graph is only row positions.
            built = torch.ops.st.cagra_build(rows, metric)
            self.assertEqual(tuple(built.shape), (N_ROWS, 64))
            self.assertEqual(built.dtype, torch.int32)
            graphs = (("int8", built), ("float32", self.graphs[metric]))
            for built_on, graph in graphs:
                with self.subTest(metric=metric, graph_built_on=built_on):
                    scores, indices = _search(
                        rows, graph, queries, metric, self.bitset, self.zero_index
                    )
                    # Scores are the integer sums themselves: every value here
                    # is below 2^24, so float32 holds it exactly.
                    self._check_invariants(
                        scores,
                        indices,
                        self.passes[0],
                        metric,
                        rows,
                        queries,
                        rtol=0.0,
                        atol=0.0,
                    )
                    self.assertTrue(bool((indices >= 0).all()))
                    value = self._tie_aware_recall(scores, truth_scores, metric)
                    self.assertGreaterEqual(
                        value, RECALL_FLOOR_INT8, f"recall {value:.4f}"
                    )

            with self.subTest(metric=metric, masks="one per query"):
                scores, indices = _search(
                    rows, built, queries, metric, per_query_bitset
                )
                self._check_invariants(
                    scores,
                    indices,
                    per_query,
                    metric,
                    rows,
                    queries,
                    rtol=0.0,
                    atol=0.0,
                )
                per_query_truth, _ = cagra_utils.exact_filtered_topk(
                    rows, queries, K, metric, per_query
                )
                value = self._tie_aware_recall(scores, per_query_truth, metric)
                self.assertGreaterEqual(value, RECALL_FLOOR_INT8, f"recall {value:.4f}")

        # Fewer than k rows pass: found rows first, then the sentinels.
        passes, bitset = self._three_row_filter()
        scores, indices = _search(
            rows,
            self.graphs["l2"],
            queries,
            "l2",
            bitset,
            self.zero_index,
            invalid_index_value=-7,
        )
        valid = self._check_invariants(
            scores,
            indices,
            passes[0],
            "l2",
            rows,
            queries,
            invalid_index_value=-7,
            rtol=0.0,
            atol=0.0,
        )
        self.assertLessEqual(int(valid.sum(dim=1).max()), 3)
        self.assertTrue(bool(((indices == -7).sum(dim=1) >= K - 3).all()))

        # No row passes.
        empty = torch.zeros_like(self.bitset)
        scores, indices = _search(
            rows,
            self.graphs["inner_product"],
            queries,
            "inner_product",
            empty,
            self.zero_index,
        )
        self.assertTrue(bool((indices == -1).all()))
        self.assertTrue(bool((scores == -FLT_MAX).all()))

    def test_int8_row_width(self) -> None:
        # 65 int8 columns are 65-byte rows. 72 columns, the width a float16
        # table of 65 columns is padded to, are not enough either: int8 rows
        # need 80.
        small_rows, small_queries = self._small_table(seed=SEED + 21, dim=65)
        rows65, scale = cagra_utils.quantize_to_int8(small_rows)
        queries65, _ = cagra_utils.quantize_to_int8(small_queries, scale=scale)
        passes = _random_passes(1, SMALL_ROWS, SMALL_PASS_RATE, SEED + 21, self.dev)
        bitset = _to_bitset(passes)
        dummy_graph = torch.zeros(SMALL_ROWS, 32, dtype=torch.int32, device=self.dev)
        for width in (65, 72):
            with self.subTest(width=width):
                rows = torch.nn.functional.pad(rows65, (0, width - 65)).contiguous()
                queries = torch.nn.functional.pad(queries65, (0, width - 65))
                self._assert_raises_with(
                    "multiple of 16 bytes",
                    _search,
                    rows,
                    dummy_graph,
                    queries.contiguous(),
                    "l2",
                    bitset,
                    self.zero_index,
                )
                self._assert_raises_with(
                    "int8: D % 16 == 0", torch.ops.st.cagra_build, rows, "l2", 32, 64
                )
        rows = cagra_utils.pad_rows_for_cagra(rows65)
        queries = cagra_utils.pad_rows_for_cagra(queries65)
        self.assertEqual(tuple(rows.shape), (SMALL_ROWS, 80))
        self.assertEqual(tuple(queries.shape), (N_QUERIES, 80))
        self.assertEqual(rows.dtype, torch.int8)
        for metric in ("l2", "inner_product"):
            with self.subTest(metric=metric):
                graph = torch.ops.st.cagra_build(rows, metric, 32, 64)
                scores, indices = _search(
                    rows, graph, queries, metric, bitset, self.zero_index
                )
                self._check_invariants(
                    scores,
                    indices,
                    passes[0],
                    metric,
                    rows,
                    queries,
                    rtol=0.0,
                    atol=0.0,
                )
                # Truth on the unpadded int8 rows: zero columns change no score.
                truth_scores, _ = cagra_utils.exact_filtered_topk(
                    rows65, queries65, K, metric, passes[0]
                )
                value = self._tie_aware_recall(scores, truth_scores, metric)
                self.assertGreaterEqual(value, RECALL_FLOOR_INT8, f"recall {value:.4f}")

    def test_int8_validation(self) -> None:
        rows, queries = self._int8_fixture()
        graph = self.graphs["l2"]

        def call(embeddings, q):
            return _search(embeddings, graph, q, "l2", self.bitset, self.zero_index)

        # Rows and queries must have one element type: nothing is cast.
        self._assert_raises_with(
            "queries must be contiguous (B, 64) int8", call, rows, self.queries
        )
        self._assert_raises_with(
            "queries must be contiguous (B, 64) int8",
            call,
            rows,
            self.queries.to(torch.float16),
        )
        self._assert_raises_with(
            "queries must be contiguous (B, 64) float32", call, self.rows, queries
        )
        self._assert_raises_with(
            "queries must be contiguous (B, 64) float16",
            call,
            self.rows.to(torch.float16),
            queries,
        )
        # Other integer types are not accepted, for rows or for the build.
        for dtype in (torch.uint8, torch.int16, torch.int32):
            with self.subTest(dtype=dtype):
                other = rows.to(dtype)
                self._assert_raises_with(
                    "embeddings must be a contiguous 2-D float32, float16 or int8",
                    call,
                    other,
                    queries.to(dtype),
                )
                self._assert_raises_with(
                    "embeddings must be a contiguous 2-D float32, float16 or int8",
                    torch.ops.st.cagra_build,
                    other,
                    "l2",
                )
        # The remaining checks are shared with the float types: one of each
        # kind through the int8 path.
        self._assert_raises_with(
            "must be in [1, 32 * max(search_width, ceil(itopk_size / 32))",
            _search,
            rows,
            graph,
            queries,
            "l2",
            self.bitset,
            self.zero_index,
            k=ITOPK + 1,
        )
        self._assert_raises_with(
            "queries must be contiguous (B, 64) int8",
            call,
            rows,
            queries[:, :48].contiguous(),
        )
        misaligned = torch.empty(N_ROWS * DIM + 1, dtype=torch.int8, device=self.dev)
        misaligned = misaligned[1:].view(N_ROWS, DIM)
        misaligned.copy_(rows)
        self._assert_raises_with("not 16-byte aligned", call, misaligned, queries)

    def test_int8_then_rerank(self) -> None:
        # The search runs on int8 rows and returns RERANK_CANDIDATES rows; the
        # separate re-rank step scores them on the float rows and keeps K.
        rows, queries = self._int8_fixture()
        for metric in ("l2", "inner_product"):
            with self.subTest(metric=metric):
                graph = torch.ops.st.cagra_build(rows, metric)
                _, candidates = _search(
                    rows,
                    graph,
                    queries,
                    metric,
                    self.bitset,
                    self.zero_index,
                    k=RERANK_CANDIDATES,
                )
                self.assertEqual(
                    tuple(candidates.shape), (N_QUERIES, RERANK_CANDIDATES)
                )
                scores, indices = cagra_utils.rerank_candidates(
                    self.rows, self.queries, candidates, K, metric
                )
                self.assertEqual(scores.dtype, torch.float32)
                self.assertEqual(indices.dtype, torch.int64)
                violations = cagra_utils.count_violations(indices, self.passes[0])
                self.assertFalse(any(violations.values()), violations)
                # Exactly the best K of the candidates by the float rows.
                is_candidate = torch.zeros(
                    (N_QUERIES, N_ROWS), dtype=torch.bool, device=self.dev
                )
                is_candidate.scatter_(1, candidates.to(torch.int64), True)
                want_scores, want_indices = cagra_utils.exact_filtered_topk(
                    self.rows, self.queries, K, metric, is_candidate
                )
                self.assertTrue(
                    torch.allclose(scores, want_scores, rtol=1e-4, atol=1e-4)
                )
                overlap = cagra_utils.recall(indices, want_indices)
                self.assertGreaterEqual(overlap, 0.999, f"overlap {overlap:.4f}")
                # Against exact search on the float rows under the same mask.
                self._assert_recall(
                    indices, self.truth[metric][1], RECALL_FLOOR_INT8_RERANK
                )

        # Unfilled candidate slots (three passing rows, 20 slots) are skipped by
        # the re-rank and its own unfilled slots come last.
        passes, bitset = self._three_row_filter()
        _, candidates = _search(
            rows,
            self.graphs["l2"],
            queries,
            "l2",
            bitset,
            self.zero_index,
            k=RERANK_CANDIDATES,
        )
        scores, indices = cagra_utils.rerank_candidates(
            self.rows, self.queries, candidates, K, "l2"
        )
        violations = cagra_utils.count_violations(indices, passes[0])
        self.assertFalse(any(violations.values()), violations)
        filled = indices >= 0
        self.assertTrue(torch.equal(filled.sum(dim=1), (candidates >= 0).sum(dim=1)))
        self.assertTrue(bool(torch.isinf(scores[~filled]).all()))
        self.assertTrue(bool(torch.isfinite(scores[filled]).all()))

    # ------------------------------------------------------------------
    # Graphs
    # ------------------------------------------------------------------

    def test_exact_knn_graph(self) -> None:
        # A graph that cuVS did not make. An exact kNN graph has only local
        # edges, so the filter is one spatial cluster: the 5% of the rows
        # nearest to one row. Its rows are each other's graph neighbours.
        rows, queries = self._small_table(seed=SEED + 6)
        graph = cagra_utils.exact_knn_graph(rows, 32, "l2")
        self.assertEqual(graph.dtype, torch.int32)
        self.assertEqual(tuple(graph.shape), (SMALL_ROWS, 32))
        graph = graph.to(self.dev).contiguous()

        distance_to_anchor = ((rows - rows[0:1]) ** 2).sum(dim=1)
        nearest = torch.topk(
            distance_to_anchor, SMALL_ROWS // 20, largest=False
        ).indices
        passes = torch.zeros(1, SMALL_ROWS, dtype=torch.bool, device=self.dev)
        passes[0, nearest] = True
        bitset = _to_bitset(passes)

        scores, indices = _search(rows, graph, queries, "l2", bitset, self.zero_index)
        self._check_invariants(scores, indices, passes[0], "l2", rows, queries)
        _, truth_indices = cagra_utils.exact_filtered_topk(
            rows, queries, K, "l2", passes[0]
        )
        self._assert_recall(indices, truth_indices, RECALL_FLOOR_EXACT_KNN_GRAPH)

    def test_prepacked_bitset_width(self) -> None:
        # 19,990 rows: 19,990 % 64 == 22, so ceil(N / 32) = 625 words is odd
        # and one word narrower than the conversion op's output. This is the
        # width of a bitset packed elsewhere, such as the filters.u32 file of
        # the benchmark's dataset directory.
        n = 19_990
        self.assertTrue(1 <= n % 64 <= 32)
        rows, queries = self._small_table(seed=SEED + 7)
        rows = rows[:n].contiguous()
        graph = torch.ops.st.cagra_build(rows, "l2", 32, 64)

        passes = _random_passes(4, n, SMALL_PASS_RATE, SEED + 7, self.dev)
        full = cagra_utils.pack_bitset(passes)
        words = (n + 31) // 32
        self.assertEqual(full.size(1), words + 1)
        bitset = full[:, :words].contiguous()
        index = torch.arange(N_QUERIES, device=self.dev) % 4

        scores, indices = _search(rows, graph, queries, "l2", bitset, index)
        valid = self._check_invariants(
            scores, indices, passes[index], "l2", rows, queries
        )
        self.assertTrue(bool(valid.any()))

        # The same four rows one word wider than the minimum: the untruncated
        # packing and the conversion op's output (the shape a Bloom mask
        # arrives in, with a partial tail word). Rows 1..3 are found only when
        # the per-query pointers step by the bitset's own width, not by
        # ceil(N / 32) words.
        converted = _to_bitset(passes)
        self.assertEqual(tuple(converted.shape), (4, words + 1))
        for name, wide in (("pack_bitset", full), ("conversion op", converted)):
            with self.subTest(bitset=name):
                self.assertEqual(wide.size(1), words + 1)
                scores, indices = _search(rows, graph, queries, "l2", wide, index)
                valid = self._check_invariants(
                    scores, indices, passes[index], "l2", rows, queries
                )
                self.assertTrue(
                    bool(valid.any(dim=1).all()), "a query returned nothing"
                )

    def test_cagra_build(self) -> None:
        for metric in ("l2", "inner_product"):
            graph = self.graphs[metric]
            self.assertEqual(graph.dtype, torch.int32)
            self.assertEqual(tuple(graph.shape), (N_ROWS, 64))
            self.assertEqual(graph.device, self.rows.device)
            self.assertGreaterEqual(int(graph.min()), 0)
            self.assertLess(int(graph.max()), N_ROWS)

        rows, _ = self._small_table(seed=SEED + 8)
        graph = torch.ops.st.cagra_build(rows, "l2", 32, 64)
        self.assertEqual(graph.dtype, torch.int32)
        self.assertEqual(tuple(graph.shape), (SMALL_ROWS, 32))
        self.assertTrue(graph.is_contiguous())
        self.assertGreaterEqual(int(graph.min()), 0)
        self.assertLess(int(graph.max()), SMALL_ROWS)

        build = torch.ops.st.cagra_build
        self._assert_raises_with(
            "graph_degree must be in [1, 224]", build, rows, "l2", 256, 512
        )
        self._assert_raises_with(
            "graph_degree must be in [1, 224]", build, rows, "l2", 0, 64
        )
        # intermediate < graph
        self._assert_raises_with(
            "need graph_degree <= intermediate_graph_degree <= N - 1",
            build,
            rows,
            "l2",
            64,
            32,
        )
        # intermediate >= N
        few = rows[:100].contiguous()
        self._assert_raises_with(
            "need graph_degree <= intermediate_graph_degree <= N - 1",
            build,
            few,
            "l2",
            32,
            100,
        )
        self._assert_raises_with(
            'metric must be "inner_product" or "l2"', build, rows, "cosine"
        )
        self._assert_raises_with(
            "embeddings must be a contiguous 2-D float32, float16 or int8 tensor",
            build,
            rows.to(torch.float64),
            "l2",
        )
        self._assert_raises_with(
            "embeddings must have between 2 and 2^31 - 1 rows",
            build,
            rows[:1].contiguous(),
            "l2",
            1,
            1,
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def test_validation(self) -> None:
        dev = self.dev
        min_words = (N_ROWS + 31) // 32

        def call(**overrides):
            args = {
                "embeddings": self.rows,
                "graph": self.graphs["l2"],
                "queries": self.queries,
                "k": K,
                "metric": "l2",
                "filtering_bitset": self.bitset,
                "filtering_bit_index": self.zero_index,
                "itopk_size": ITOPK,
            }
            args.update(overrides)
            return torch.ops.st.cagra_two_hop_search(**args)

        wide_queries = torch.cat([self.queries, self.queries], dim=1)
        wide_bitset = torch.cat([self.bitset, self.bitset], dim=1)
        out_of_range = self.zero_index.clone()
        out_of_range[N_QUERIES // 2] = 1  # the bitset has one row
        negative = self.zero_index.clone()
        negative[0] = -1

        # Each case breaks one check and satisfies every earlier one: the op
        # checks its arguments in the order of this list.
        cases = [
            (
                "queries on the CPU",
                {"queries": self.queries.cpu()},
                "all tensors must be on the same CUDA device",
            ),
            (
                "index on the CPU",
                {"filtering_bit_index": self.zero_index.cpu()},
                "all tensors must be on the same CUDA device",
            ),
            (
                "float64 embeddings",
                {"embeddings": self.rows.to(torch.float64)},
                "embeddings must be a contiguous 2-D float32, float16 or int8 tensor",
            ),
            (
                "non-contiguous embeddings",
                {"embeddings": self.rows[::2]},
                "embeddings must be a contiguous 2-D float32, float16 or int8 tensor",
            ),
            (
                "62-dimension rows",
                {"embeddings": self.rows[:, :62].contiguous()},
                "multiple of 16 bytes",
            ),
            (
                "no rows",
                {"embeddings": self.rows[:0].contiguous()},
                "embeddings must have between 1 and 2^31 - 1 rows",
            ),
            (
                "int64 graph",
                {"graph": self.graphs["l2"].to(torch.int64)},
                "graph must be a contiguous int32 tensor of shape",
            ),
            (
                "graph with too few rows",
                {"graph": self.graphs["l2"][:-1].contiguous()},
                "graph must be a contiguous int32 tensor of shape",
            ),
            (
                "non-contiguous graph",
                {
                    "graph": torch.zeros(N_ROWS, 128, dtype=torch.int32, device=dev)[
                        :, ::2
                    ]
                },
                "graph must be a contiguous int32 tensor of shape",
            ),
            (
                "graph degree 256",
                {"graph": torch.zeros(N_ROWS, 256, dtype=torch.int32, device=dev)},
                "is outside [1, 224]",
            ),
            (
                "queries of another dtype",
                {"queries": self.queries.to(torch.float16)},
                "queries must be contiguous (B, 64)",
            ),
            (
                "queries of another width",
                {"queries": self.queries[:, :60].contiguous()},
                "queries must be contiguous (B, 64)",
            ),
            (
                "non-contiguous queries",
                {"queries": wide_queries[:, ::2]},
                "queries must be contiguous (B, 64)",
            ),
            (
                "unknown metric",
                {"metric": "cosine"},
                'metric must be "inner_product" or "l2"',
            ),
            (
                "itopk_size 0",
                {"itopk_size": 0},
                "must be >= 1 and max_iterations >= 0",
            ),
            (
                "negative max_iterations",
                {"max_iterations": -1},
                "must be >= 1 and max_iterations >= 0",
            ),
            (
                "num_random_samplings past 32 bits",
                {"num_random_samplings": 2**32},
                "must not exceed 2^31 - 1",
            ),
            (
                "search_width past 32 bits",
                {"search_width": 2**32 + 1},
                "must not exceed 2^31 - 1",
            ),
            ("k above the bound", {"k": ITOPK + 1}, "raise itopk_size"),
            (
                "k above the default bound",
                {"k": 65, "itopk_size": 64},
                "raise itopk_size",
            ),
            ("k 0", {"k": 0}, "raise itopk_size"),
            (
                # 4096 * 2^20 = 2^32 output slots; rejected before any allocation.
                "B * k past 32 bits",
                {
                    "queries": self.queries.repeat(64, 1),
                    "filtering_bit_index": self.zero_index.repeat(64),
                    "k": 2**20,
                    "itopk_size": 2**20,
                },
                "must be below 2^32",
            ),
            (
                # 2049 thread blocks per query * 65535 queries is above 2^27.
                "thread blocks of one launch past 2^27",
                {
                    "queries": self.queries.repeat(1024, 1)[:65535].contiguous(),
                    "filtering_bit_index": self.zero_index.repeat(1024)[
                        :65535
                    ].contiguous(),
                    "itopk_size": 65568,
                },
                "must not exceed 2^27",
            ),
            (
                "SilverTorch mask as bitset",
                {"filtering_bitset": self.mask},
                "torch.ops.st.filtering_bit_mask_to_bitset",
            ),
            (
                "narrow bitset",
                {"filtering_bitset": self.bitset[:, : min_words - 1].contiguous()},
                f"at least {min_words} words per row",
            ),
            (
                "non-contiguous bitset",
                {"filtering_bitset": wide_bitset[:, ::2]},
                "filtering_bitset must be contiguous 2-D",
            ),
            (
                "one bitset row for 64 queries without an index",
                {"filtering_bit_index": None},
                "pass filtering_bit_index to share rows",
            ),
            (
                "index value past the last bitset row",
                {"filtering_bit_index": out_of_range},
                "filtering_bit_index must be int64 of shape",
            ),
            (
                "negative index value",
                {"filtering_bit_index": negative},
                "filtering_bit_index must be int64 of shape",
            ),
            (
                "int32 index",
                {"filtering_bit_index": self.zero_index.to(torch.int32)},
                "filtering_bit_index must be int64 of shape",
            ),
            (
                "index of another length",
                {"filtering_bit_index": self.zero_index[:-1].contiguous()},
                "filtering_bit_index must be int64 of shape",
            ),
            (
                "invalid_index_value outside int32",
                {"invalid_index_value": 2**31},
                "invalid_index_value must fit in int32",
            ),
        ]
        for name, overrides, fragment in cases:
            with self.subTest(case=name):
                self._assert_raises_with(fragment, call, **overrides)

        # A rejected call leaves nothing behind: the next valid call is correct.
        scores, indices = call()
        self._check_invariants(
            scores, indices, self.passes[0], "l2", self.rows, self.queries
        )
        self._assert_recall(indices, self.truth["l2"][1], RECALL_FLOOR)

        with self.subTest(case="misaligned table"):
            # Width already aligned, base pointer 4 bytes past an allocation.
            buffer = torch.empty(N_ROWS * DIM + 1, dtype=torch.float32, device="cuda")
            misaligned = buffer[1:].view(N_ROWS, DIM)
            misaligned.copy_(self.rows)
            self.assertTrue(misaligned.is_contiguous())
            self.assertNotEqual(misaligned.data_ptr() % 16, 0)
            self._assert_raises_with("not 16-byte aligned", call, embeddings=misaligned)
            self._assert_raises_with(
                "not 16-byte aligned", torch.ops.st.cagra_build, misaligned, "l2"
            )
            aligned = misaligned.clone()
            self.assertEqual(aligned.data_ptr() % 16, 0)
            scores, indices = call(embeddings=aligned)
            self._check_invariants(
                scores, indices, self.passes[0], "l2", aligned, self.queries
            )

        with self.subTest(case="empty batch"):
            scores, indices = call(
                queries=self.queries[:0].contiguous(),
                filtering_bit_index=self.zero_index[:0].contiguous(),
            )
            self.assertEqual(tuple(scores.shape), (0, K))
            self.assertEqual(tuple(indices.shape), (0, K))
            self.assertEqual(scores.dtype, torch.float32)
            self.assertEqual(indices.dtype, torch.int32)

        with self.subTest(case="CPU tensors"):
            # No CPU kernel is registered: the dispatcher's own error.
            with self.assertRaises(RuntimeError) as caught:
                call(
                    embeddings=self.rows[:1000].cpu(),
                    graph=torch.zeros(1000, 32, dtype=torch.int32),
                    queries=self.queries.cpu(),
                    filtering_bitset=self.bitset.cpu(),
                    filtering_bit_index=self.zero_index.cpu(),
                )
            self.assertIn("CPU", str(caught.exception))
            with self.assertRaises(RuntimeError) as caught:
                torch.ops.st.cagra_build(self.rows[:1000].cpu(), "l2")
            self.assertIn("CPU", str(caught.exception))

    # ------------------------------------------------------------------
    # State, memory, streams, threads, process exit, devices
    # ------------------------------------------------------------------

    def test_no_stale_state(self) -> None:
        # Table A, then table B at the very same address: one tensor,
        # overwritten in place. cuVS caches a dataset descriptor per (pointer,
        # rows, dim, stride, metric), so the second search hits the entry made
        # for table A; its results must be B's.
        rows_a, _ = cagra_utils.make_clustered_data(
            N_ROWS, 1, DIM, seed=SEED + 9, device="cuda"
        )
        table = torch.empty(N_ROWS, DIM, dtype=torch.float32, device=self.dev)
        table.copy_(rows_a)
        del rows_a
        address = table.data_ptr()
        graph = torch.ops.st.cagra_build(table, "l2")
        scores, indices = _search(
            table, graph, self.queries, "l2", self.bitset, self.zero_index
        )
        self._check_invariants(
            scores, indices, self.passes[0], "l2", table, self.queries
        )
        del graph, scores, indices

        table.copy_(self.rows)
        self.assertEqual(table.data_ptr(), address)
        scores, indices = _search(
            table, self.graphs["l2"], self.queries, "l2", self.bitset, self.zero_index
        )
        self._check_invariants(
            scores, indices, self.passes[0], "l2", table, self.queries
        )
        self._assert_recall(indices, self.truth["l2"][1], RECALL_FLOOR)

    def _free_memory_drop(self, calls: int) -> int:
        """Runs `calls` searches, each on a bitset at a new address, and returns
        how far the free memory of the device fell between call 20 and the last
        call. Also checks the process-local side: torch's allocated bytes after
        the loop equal those after the first call."""
        # Fill torch's cache first, so the bitsets kept alive below come out of
        # memory torch already holds and do not move the device's free memory.
        warm = [self.bitset.clone() for _ in range(calls)]
        del warm

        live = []
        last = None
        allocated_after_first = None
        free_after_20 = None
        for i in range(calls):
            # A new allocation per call, kept alive so that no two calls see
            # the same bitset address.
            live.append(self.bitset.clone())
            last = _search(
                self.rows,
                self.graphs["l2"],
                self.queries,
                "l2",
                live[-1],
                self.zero_index,
            )
            if i < calls - 1:
                last = None
            if i == 0:
                allocated_after_first = torch.cuda.memory_allocated()
            if i == 19:
                free_after_20 = torch.cuda.mem_get_info()[0]
        free_after_last = torch.cuda.mem_get_info()[0]

        self.assertEqual(len({bitset.data_ptr() for bitset in live}), calls)
        self._check_invariants(
            last[0], last[1], self.passes[0], "l2", self.rows, self.queries
        )
        del last
        del live[1:]
        self.assertEqual(torch.cuda.memory_allocated(), allocated_after_first)
        return free_after_20 - free_after_last

    def test_memory_stable(self) -> None:
        # A guard against gross leaks only. It cannot see cuVS's filter-payload
        # cache: an entry there is a few tens of bytes, so even one entry per
        # call stays far below the threshold. That the cache does not grow
        # with fresh bitsets rests on the code, not on this test: the bridge
        # anchors the filter object on the graph pointer, and the kernel takes
        # every word from the per-query pointer array.
        #
        # cuVS allocates outside torch, so its side is only visible in the free
        # memory of the whole device, which another process on the same GPU
        # also moves. A leak shows in every attempt; an unrelated allocation is
        # unlikely to fall into three windows of a fraction of a second each.
        drops = []
        for _ in range(3):
            drops.append(self._free_memory_drop(300))
            if drops[-1] < 16 << 20:
                break
        self.assertLess(
            min(drops),
            16 << 20,
            f"free device memory fell by {drops} bytes over 280 searches in every attempt",
        )

    def test_non_default_stream(self) -> None:
        # One mask per query and no filtering_bit_index, so the op does no host
        # read of its own: its wait on the current stream is the only thing
        # between the queued conversion and cuVS, which reads the bitset on
        # another stream. Slow work is queued ahead of the conversion so that
        # the bitset is certainly not written yet when the search is called.
        cpu_passes = _random_passes(N_QUERIES, N_ROWS, PASS_RATE, SEED + 10, "cpu")
        slow = torch.randn(4096, 4096, device=self.dev)
        slow_out = torch.empty_like(slow)
        # The same kind of call once first: one bitset row per query and no
        # index. The first use of a kernel in a process (the search's own,
        # linked at run time, and the ones the op uses for its pointer array)
        # blocks on the host, and the queued work finishes meanwhile. Run
        # alone, this test then passed against an op with its wait removed.
        warm_bitset = self.bitset.expand(N_QUERIES, -1).contiguous()
        _search(self.rows, self.graphs["l2"], self.queries, "l2", warm_bitset)
        del warm_bitset
        torch.cuda.synchronize()

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            # Host-to-device copies wait for the stream, and the packing makes
            # one: both come before the slow work.
            passes = cpu_passes.to(self.dev)
            mask = cagra_utils.pack_filtering_bit_mask(passes)
            for _ in range(20):
                torch.mm(slow, slow, out=slow_out)
            # Nothing from here to the search reads back from the device.
            bitset, _ = torch.ops.st.filtering_bit_mask_to_bitset(mask, N_ROWS)
            pending = not stream.query()
            scores, indices = _search(
                self.rows, self.graphs["l2"], self.queries, "l2", bitset
            )
        torch.cuda.synchronize()
        if not pending:
            # The queued work had finished before the search was called (a much
            # faster device, or a descheduled host thread): nothing was tested.
            self.skipTest("the stream was idle at the call: the test checks nothing")
        self.assertEqual(bitset.size(0), N_QUERIES)
        self._check_invariants(scores, indices, passes, "l2", self.rows, self.queries)
        _, truth_indices = cagra_utils.exact_filtered_topk(
            self.rows, self.queries, K, "l2", passes
        )
        self._assert_recall(indices, truth_indices, RECALL_FLOOR)

    def test_two_threads(self) -> None:
        metrics = ("l2", "inner_product")
        results = {metric: [] for metric in metrics}
        errors = []

        def worker(metric: str) -> None:
            try:
                for _ in range(50):
                    results[metric].append(
                        _search(
                            self.rows,
                            self.graphs[metric],
                            self.queries,
                            metric,
                            self.bitset,
                            self.zero_index,
                        )
                    )
            except BaseException as e:  # noqa: B902  reported by the main thread
                errors.append(e)

        threads = [
            threading.Thread(target=worker, args=(metric,), daemon=True)
            for metric in metrics
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=300)
        self.assertFalse(
            any(thread.is_alive() for thread in threads), "a search thread hangs"
        )
        self.assertEqual(errors, [])

        for metric in metrics:
            self.assertEqual(len(results[metric]), 50)
            for scores, indices in results[metric]:
                self._check_invariants(
                    scores, indices, self.passes[0], metric, self.rows, self.queries
                )
            self._assert_recall(
                results[metric][-1][1], self.truth[metric][1], RECALL_FLOOR
            )

    def test_clean_exit(self) -> None:
        import silvertorch

        env = dict(os.environ)
        package_parent = os.path.dirname(
            os.path.dirname(os.path.abspath(silvertorch.__file__))
        )
        env["PYTHONPATH"] = os.pathsep.join(
            [package_parent]
            + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        )
        done = subprocess.run(
            [sys.executable, "-c", _CLEAN_EXIT_SCRIPT],
            capture_output=True,
            text=True,
            timeout=600,
            env=env,
        )
        self.assertEqual(done.returncode, 0, done.stderr[-4000:])
        self.assertIn("CLEAN_EXIT_OK", done.stdout)
        suspicious = [
            line
            for line in done.stderr.splitlines()
            if "error" in line.lower() or "terminate" in line.lower()
        ]
        self.assertEqual(suspicious, [])

    def test_second_device(self) -> None:
        if torch.cuda.device_count() < 2:
            self.skipTest("needs two CUDA devices")
        second = torch.device("cuda:1")

        def search_first_device() -> None:
            scores, indices = _search(
                self.rows,
                self.graphs["l2"],
                self.queries,
                "l2",
                self.bitset,
                self.zero_index,
            )
            self._check_invariants(
                scores, indices, self.passes[0], "l2", self.rows, self.queries
            )
            self._assert_recall(indices, self.truth["l2"][1], RECALL_FLOOR)

        search_first_device()

        rows = self.rows.to(second)
        queries = self.queries.to(second)
        passes = self.passes.to(second)
        graph = torch.ops.st.cagra_build(rows, "l2")
        self.assertEqual(graph.device, second)
        bitset = _to_bitset(passes)
        scores, indices = _search(
            rows, graph, queries, "l2", bitset, self.zero_index.to(second)
        )
        self.assertEqual(indices.device, second)
        self._check_invariants(scores, indices, passes[0], "l2", rows, queries)
        self._assert_recall(indices, self.truth["l2"][1], RECALL_FLOOR)

        search_first_device()


if __name__ == "__main__":
    unittest.main()
