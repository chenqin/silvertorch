# SPDX-License-Identifier: Apache-2.0

# pyre-unsafe

"""Tests for the pure-torch helpers of silvertorch.ops.cagra_utils that deal
with int8 rows and with the re-rank step.

Nothing here needs CUDA or the cuVS extension: every test runs on the CPU, on
every build. The search ops themselves are tested in
test_cagra_two_hop_search.py.
"""

import unittest

import torch
from silvertorch.ops import cagra_utils

INF = float("inf")


def _candidate_passes(candidates: torch.Tensor, num_rows: int) -> torch.Tensor:
    """bool (B, N): True where the row is a valid candidate of the query."""
    passes = torch.zeros((candidates.size(0), num_rows), dtype=torch.bool)
    ids = candidates.to(torch.int64)
    valid = (ids >= 0) & (ids < num_rows)
    rows = torch.arange(candidates.size(0)).unsqueeze(1).expand_as(ids)
    passes[rows[valid], ids[valid]] = True
    return passes


def _distinct_candidates(b: int, num_rows: int, count: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.stack(
        [torch.randperm(num_rows, generator=gen)[:count] for _ in range(b)]
    )


class TestCagraRowWidthInt8(unittest.TestCase):
    def test_row_width(self) -> None:
        self.assertEqual(cagra_utils.cagra_row_width(65, torch.int8), 80)
        self.assertEqual(cagra_utils.cagra_row_width(64, torch.int8), 64)
        self.assertEqual(cagra_utils.cagra_row_width(72, torch.int8), 80)
        self.assertEqual(cagra_utils.cagra_row_width(1, torch.int8), 16)
        self.assertEqual(cagra_utils.cagra_row_width(16, torch.int8), 16)
        # The float rules are unchanged.
        self.assertEqual(cagra_utils.cagra_row_width(65, torch.float32), 68)
        self.assertEqual(cagra_utils.cagra_row_width(65, torch.float16), 72)
        for dtype in (torch.uint8, torch.int16, torch.float64):
            with self.assertRaisesRegex(ValueError, "dtype must be"):
                cagra_utils.cagra_row_width(64, dtype)
        with self.assertRaisesRegex(ValueError, "dim must be positive"):
            cagra_utils.cagra_row_width(0, torch.int8)

    def test_pad_rows(self) -> None:
        gen = torch.Generator().manual_seed(3)
        x = torch.randint(-128, 128, (10, 65), generator=gen, dtype=torch.int8)
        padded = cagra_utils.pad_rows_for_cagra(x)
        self.assertEqual(padded.dtype, torch.int8)
        self.assertEqual(tuple(padded.shape), (10, 80))
        self.assertTrue(torch.equal(padded[:, :65], x))
        self.assertTrue(bool((padded[:, 65:] == 0).all()))
        self.assertTrue(padded.is_contiguous())
        self.assertEqual(padded.data_ptr() % 16, 0)

        # 72 columns, the float16 width of a 65-column table, is not an int8 width.
        self.assertEqual(
            tuple(cagra_utils.pad_rows_for_cagra(padded[:, :72]).shape), (10, 80)
        )

        # An aligned table is returned as it is.
        aligned = cagra_utils.pad_rows_for_cagra(padded)
        self.assertEqual(aligned.data_ptr(), padded.data_ptr())

        with self.assertRaisesRegex(ValueError, "dtype must be"):
            cagra_utils.pad_rows_for_cagra(x.to(torch.uint8))


class TestQuantizeToInt8(unittest.TestCase):
    def test_default_scale(self) -> None:
        gen = torch.Generator().manual_seed(11)
        x = torch.randn(1000, 24, generator=gen)
        q, scale = cagra_utils.quantize_to_int8(x)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(tuple(q.shape), tuple(x.shape))
        self.assertIsInstance(scale, float)
        self.assertAlmostEqual(scale, 127.0 / float(x.abs().max()), places=4)
        expected = (x * scale).round().clamp(-127, 127).to(torch.int8)
        self.assertTrue(torch.equal(q, expected))
        # The largest value maps to +-127 and -128 is never produced.
        self.assertEqual(int(q.to(torch.int16).abs().max()), 127)
        self.assertGreaterEqual(int(q.min()), -127)
        # Rounding moves a value by at most half a step.
        error = (q.to(torch.float32) / scale - x).abs().max()
        self.assertLessEqual(float(error), 0.5 / scale + 1e-6)

        # The chunk size changes nothing, and float16 input works.
        chunked, chunked_scale = cagra_utils.quantize_to_int8(x, chunk_rows=7)
        self.assertTrue(torch.equal(chunked, q))
        self.assertEqual(chunked_scale, scale)
        half, _ = cagra_utils.quantize_to_int8(x.to(torch.float16), scale=scale)
        self.assertEqual(half.dtype, torch.int8)
        self.assertLessEqual(
            int((half.to(torch.int16) - q.to(torch.int16)).abs().max()), 1
        )

    def test_given_scale(self) -> None:
        x = torch.tensor([[0.0, 0.26, -0.24, 1.0, -1.0, 3.0, -3.0, 0.5]])
        q, scale = cagra_utils.quantize_to_int8(x, scale=100.0)
        self.assertEqual(scale, 100.0)
        # 3.0 and -3.0 are clamped; 0.5 * 100 is exact.
        self.assertEqual(q.tolist(), [[0, 26, -24, 100, -100, 127, -127, 50]])

        # Queries quantized with the rows' scale: the same function, the same scale.
        rows = torch.tensor([[1.0, -2.0], [0.5, 0.25]])
        q_rows, row_scale = cagra_utils.quantize_to_int8(rows)
        self.assertEqual(row_scale, 63.5)
        q_queries, query_scale = cagra_utils.quantize_to_int8(
            torch.tensor([[1.0, 1.0]]), scale=row_scale
        )
        self.assertEqual(query_scale, row_scale)
        self.assertEqual(q_rows.tolist(), [[64, -127], [32, 16]])
        self.assertEqual(q_queries.tolist(), [[64, 64]])

    def test_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "2-D floating-point"):
            cagra_utils.quantize_to_int8(torch.zeros(4, 4, dtype=torch.int32))
        with self.assertRaisesRegex(ValueError, "2-D floating-point"):
            cagra_utils.quantize_to_int8(torch.zeros(4))
        with self.assertRaisesRegex(ValueError, "cannot derive a scale"):
            cagra_utils.quantize_to_int8(torch.zeros(4, 4))
        with self.assertRaisesRegex(ValueError, "cannot derive a scale"):
            cagra_utils.quantize_to_int8(torch.zeros(0, 4))
        with self.assertRaisesRegex(ValueError, "cannot derive a scale"):
            cagra_utils.quantize_to_int8(torch.tensor([[1.0, INF]]))
        for scale in (0.0, -1.0, INF, float("nan")):
            with self.assertRaisesRegex(ValueError, "scale must be positive"):
                cagra_utils.quantize_to_int8(torch.ones(2, 2), scale=scale)
        with self.assertRaisesRegex(ValueError, "chunk_rows"):
            cagra_utils.quantize_to_int8(torch.ones(2, 2), chunk_rows=0)
        # An empty table with a given scale is fine.
        q, _ = cagra_utils.quantize_to_int8(torch.zeros(0, 4), scale=2.0)
        self.assertEqual(tuple(q.shape), (0, 4))


class TestRerankCandidates(unittest.TestCase):
    N = 3000
    D = 24
    B = 16
    C = 50
    K = 10

    @classmethod
    def setUpClass(cls) -> None:
        cls.rows, cls.queries = cagra_utils.make_clustered_data(
            cls.N, cls.B, cls.D, seed=21, device="cpu", n_clusters=32
        )

    def _assert_matches_brute_force(
        self, table, queries, candidates, k, metric, atol=1e-4
    ) -> None:
        """The re-rank equals an exact filtered top-k whose filter is the
        candidate set, computed in float64 on the same table values."""
        scores, indices = cagra_utils.rerank_candidates(
            table, queries, candidates, k, metric
        )
        self.assertEqual(scores.dtype, torch.float32)
        self.assertEqual(indices.dtype, torch.int64)
        self.assertEqual(tuple(scores.shape), (candidates.size(0), k))
        self.assertEqual(tuple(indices.shape), (candidates.size(0), k))
        want_scores, want_indices = cagra_utils.exact_filtered_topk(
            table.to(torch.float32),
            queries,
            k,
            metric,
            _candidate_passes(candidates, table.size(0)),
        )
        self.assertTrue(
            torch.equal(indices, want_indices),
            f"{metric}: ids differ from the brute-force reference",
        )
        filled = indices >= 0
        self.assertTrue(
            torch.allclose(scores[filled], want_scores[filled], rtol=1e-4, atol=atol)
        )
        fill = -INF if metric == "inner_product" else INF
        self.assertTrue(bool((scores[~filled] == fill).all()))
        # Sentinels last: the filled slots are a prefix.
        after_hole = (~filled).to(torch.int64).cumsum(dim=1) > 0
        self.assertFalse(bool((filled & after_hole).any()))

    def test_matches_brute_force(self) -> None:
        candidates = _distinct_candidates(self.B, self.N, self.C, seed=5)
        for metric in ("inner_product", "l2"):
            for dtype in (torch.int64, torch.int32):
                with self.subTest(metric=metric, dtype=dtype):
                    self._assert_matches_brute_force(
                        self.rows, self.queries, candidates.to(dtype), self.K, metric
                    )
            with self.subTest(metric=metric, table="float16"):
                # The reference sees the float16 values, so it stays exact.
                self._assert_matches_brute_force(
                    self.rows.to(torch.float16),
                    self.queries,
                    candidates,
                    self.K,
                    metric,
                )
            with self.subTest(metric=metric, queries="float64"):
                self._assert_matches_brute_force(
                    self.rows,
                    self.queries.to(torch.float64),
                    candidates,
                    self.K,
                    metric,
                )

    def test_candidate_order_is_irrelevant(self) -> None:
        candidates = _distinct_candidates(self.B, self.N, self.C, seed=6)
        shuffled = candidates.flip(1)
        for metric in ("inner_product", "l2"):
            with self.subTest(metric=metric):
                a = cagra_utils.rerank_candidates(
                    self.rows, self.queries, candidates, self.K, metric
                )
                b = cagra_utils.rerank_candidates(
                    self.rows, self.queries, shuffled, self.K, metric
                )
                self.assertTrue(torch.equal(a[1], b[1]))
                self.assertTrue(torch.allclose(a[0], b[0], rtol=1e-5, atol=1e-5))

    def test_sentinels_and_duplicates(self) -> None:
        candidates = _distinct_candidates(self.B, self.N, self.C, seed=7)
        # Holes anywhere in the row, as in a scan output: the fill value, other
        # negative ids and ids past the table.
        candidates[:, 0] = -1
        candidates[:, 7] = self.N
        candidates[:, 19] = -5
        candidates[:, 33] = self.N + 1000
        candidates[:, -1] = -1
        # Duplicates: slot 2 repeats slot 1, slot 40 repeats slot 3.
        candidates[:, 2] = candidates[:, 1]
        candidates[:, 40] = candidates[:, 3]
        # Row 1: three valid candidates. Row 2: none. Row 3: one id everywhere.
        candidates[1, 3:] = -1
        candidates[2] = -1
        candidates[3] = 17
        for metric in ("inner_product", "l2"):
            with self.subTest(metric=metric):
                self._assert_matches_brute_force(
                    self.rows, self.queries, candidates, self.K, metric
                )
                scores, indices = cagra_utils.rerank_candidates(
                    self.rows, self.queries, candidates, self.K, metric
                )
                # No id twice, no hole id in the output.
                for row in indices.tolist():
                    filled = [i for i in row if i != -1]
                    self.assertEqual(len(filled), len(set(filled)))
                    self.assertTrue(all(0 <= i < self.N for i in filled))
                # Row 1 holds its one distinct valid id (slots 1 and 2 are the
                # same row, slot 0 is a hole), row 2 nothing, row 3 id 17 once.
                self.assertEqual(int((indices[1] != -1).sum()), 1)
                self.assertEqual(int(indices[1, 0]), int(candidates[1, 1]))
                self.assertTrue(bool((indices[2] == -1).all()))
                self.assertEqual(indices[3].tolist(), [17] + [-1] * (self.K - 1))
                fill = -INF if metric == "inner_product" else INF
                self.assertTrue(bool((scores[2] == fill).all()))

    def test_valid_row_scoring_the_fill_value(self) -> None:
        # A valid candidate whose score equals the fill value (a table row
        # holding -inf) ties with the skipped slots. It must still come first:
        # filled slots are a prefix whatever order the ties come out in.
        rows = self.rows.clone()
        rows[7] = -INF
        queries = self.queries[:2].abs() + 1.0
        candidates = torch.tensor([[-1, -1, -1, 7], [-1, 7, self.N, -1]])
        scores, indices = cagra_utils.rerank_candidates(
            rows, queries, candidates, 4, "inner_product"
        )
        self.assertEqual(indices.tolist(), [[7, -1, -1, -1]] * 2)
        self.assertTrue(bool((scores == -INF).all()))

    def test_invalid_index_value(self) -> None:
        candidates = 100 * torch.arange(1, 25).view(4, 6)
        # With fill 0, row 0 of the table is a hole and -1 is merely out of range.
        candidates[:, 1] = 0
        candidates[:, 4] = -1
        scores, indices = cagra_utils.rerank_candidates(
            self.rows, self.queries[:4], candidates, 6, "l2", invalid_index_value=0
        )
        self.assertEqual(int((indices != 0).sum()), 4 * 4)
        self.assertTrue(bool((indices[:, 4:] == 0).all()))
        self.assertTrue(bool((scores[:, 4:] == INF).all()))
        self.assertTrue(bool(torch.isfinite(scores[:, :4]).all()))
        self.assertFalse(bool((indices == -1).any()))

        scores, indices = cagra_utils.rerank_candidates(
            self.rows, self.queries[:4], candidates, 6, "l2", invalid_index_value=-9
        )
        # Row 0 of the table is a candidate again; -1 stays a hole.
        self.assertEqual(int((indices == 0).sum()), 4)
        self.assertTrue(bool((indices[:, 5:] == -9).all()))
        self.assertTrue(bool((indices[:, :5] >= 0).all()))

    def test_shapes(self) -> None:
        candidates = _distinct_candidates(self.B, self.N, 4, seed=9)
        for metric, fill in (("inner_product", -INF), ("l2", INF)):
            with self.subTest(metric=metric):
                # k above the candidate count: the tail is unfilled.
                scores, indices = cagra_utils.rerank_candidates(
                    self.rows, self.queries, candidates, 7, metric
                )
                self.assertEqual(tuple(indices.shape), (self.B, 7))
                self.assertTrue(bool((indices[:, :4] >= 0).all()))
                self.assertTrue(bool((indices[:, 4:] == -1).all()))
                self.assertTrue(bool((scores[:, 4:] == fill).all()))
                self.assertTrue(
                    torch.equal(
                        indices[:, :4].sort(dim=1).values, candidates.sort(dim=1).values
                    )
                )
                # No candidates and no queries.
                scores, indices = cagra_utils.rerank_candidates(
                    self.rows, self.queries, candidates[:, :0], 3, metric
                )
                self.assertEqual(tuple(indices.shape), (self.B, 3))
                self.assertTrue(bool((indices == -1).all()))
                self.assertTrue(bool((scores == fill).all()))
                scores, indices = cagra_utils.rerank_candidates(
                    self.rows, self.queries[:0], candidates[:0], 3, metric
                )
                self.assertEqual(tuple(scores.shape), (0, 3))
                self.assertEqual(tuple(indices.shape), (0, 3))

    def test_chunked(self) -> None:
        # A block bound small enough that the queries are processed one by one.
        candidates = _distinct_candidates(self.B, self.N, self.C, seed=10)
        whole = cagra_utils.rerank_candidates(
            self.rows, self.queries, candidates, self.K, "l2"
        )
        saved = cagra_utils._SCORE_BLOCK_ELEMENTS
        cagra_utils._SCORE_BLOCK_ELEMENTS = self.C * self.D
        try:
            pieces = cagra_utils.rerank_candidates(
                self.rows, self.queries, candidates, self.K, "l2"
            )
        finally:
            cagra_utils._SCORE_BLOCK_ELEMENTS = saved
        self.assertTrue(torch.equal(whole[1], pieces[1]))
        self.assertTrue(torch.equal(whole[0], pieces[0]))

    def test_validation(self) -> None:
        candidates = _distinct_candidates(self.B, self.N, 4, seed=12)
        rows, queries = self.rows, self.queries

        def call(**overrides):
            args = {
                "embeddings": rows,
                "queries": queries,
                "candidates": candidates,
                "k": 3,
                "metric": "l2",
            }
            args.update(overrides)
            return cagra_utils.rerank_candidates(**args)

        cases = [
            ({"metric": "cosine"}, "metric must be"),
            ({"embeddings": rows.to(torch.int8)}, "embeddings must be a 2-D float32"),
            ({"embeddings": rows.to(torch.float64)}, "embeddings must be a 2-D"),
            ({"embeddings": rows[0]}, "embeddings must be a 2-D"),
            ({"queries": queries.to(torch.int8)}, "queries must be floating point"),
            ({"queries": queries[:, :-1]}, "queries must be floating point"),
            (
                {"candidates": candidates.to(torch.float32)},
                "candidates must be integer",
            ),
            ({"candidates": candidates[:-1]}, "candidates must be integer"),
            ({"candidates": candidates[0]}, "candidates must be integer"),
            ({"k": 0}, "k must be positive"),
        ]
        for overrides, message in cases:
            with self.subTest(case=message, keys=sorted(overrides)):
                with self.assertRaisesRegex(ValueError, message):
                    call(**overrides)


class TestInt8ThenRerank(unittest.TestCase):
    """The two steps together, with exact searches in place of the engines: an
    exact top-C on the int8 rows, then the re-rank on the float rows. It shows
    what the helpers do on one synthetic table; it is not a statement about any
    engine or any production table."""

    def test_rerank_recovers_float_order(self) -> None:
        n, nq, dim, k, count = 20_000, 32, 32, 10, 40
        rows, queries = cagra_utils.make_clustered_data(
            n, nq, dim, seed=31, device="cpu", n_clusters=64
        )
        gen = torch.Generator().manual_seed(31)
        passes = torch.rand(nq, n, generator=gen) < 0.2
        q_rows, scale = cagra_utils.quantize_to_int8(rows)
        for metric in ("inner_product", "l2"):
            with self.subTest(metric=metric):
                # Inner product: the queries may have a scale of their own.
                query_scale = None if metric == "inner_product" else scale
                q_queries, _ = cagra_utils.quantize_to_int8(queries, scale=query_scale)
                _, truth = cagra_utils.exact_filtered_topk(
                    rows, queries, k, metric, passes
                )
                _, int8_top = cagra_utils.exact_filtered_topk(
                    q_rows, q_queries, count, metric, passes
                )
                int8_recall = cagra_utils.recall(int8_top[:, :k], truth)
                scores, indices = cagra_utils.rerank_candidates(
                    rows, queries, int8_top, k, metric
                )
                reranked_recall = cagra_utils.recall(indices, truth)
                violations = cagra_utils.count_violations(indices, passes)
                self.assertFalse(any(violations.values()), violations)
                self.assertGreaterEqual(reranked_recall, int8_recall)
                # Every true neighbour that is among the candidates is returned:
                # the re-rank loses nothing that the first stage found.
                candidate_recall = cagra_utils.recall(int8_top, truth)
                self.assertAlmostEqual(reranked_recall, candidate_recall, places=6)
                self.assertGreaterEqual(reranked_recall, 0.95)
                # Scores are those of the float rows.
                want = cagra_utils.exact_filtered_topk(
                    rows, queries, k, metric, _candidate_passes(int8_top, n)
                )
                self.assertTrue(torch.equal(indices, want[1]))
                self.assertTrue(torch.allclose(scores, want[0], rtol=1e-4, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
