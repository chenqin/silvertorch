# SPDX-License-Identifier: Apache-2.0

# pyre-unsafe

import unittest
from typing import List, Optional, Tuple
from unittest import mock

import silvertorch.ops._load_ops  # noqa: F401
import torch
from silvertorch.modules.bloom_index_search_module import BloomIndexSearchModule
from silvertorch.modules.cagra_two_hop_search_module import CagraTwoHopSearchModule
from silvertorch.modules.cagra_two_hop_search_module_builder import (
    CagraTwoHopSearchModuleBuilder,
)
from silvertorch.modules.filter_query_parser_module import FilterQueryParserModule
from silvertorch.ops._load_cuvs_ops import HAS_CUVS, LOAD_ERROR
from silvertorch.ops.cagra_utils import (
    count_violations,
    exact_filtered_topk,
    make_clustered_data,
    pack_filtering_bit_mask,
    quantize_to_int8,
    recall,
    rerank_candidates,
)

HAS_CUDA = torch.cuda.is_available()

FLT_MAX = float(torch.finfo(torch.float32).max)

_REQUIRE_CUVS = "silvertorch.ops._load_cuvs_ops.require_cuvs"
_VIOLATION_KEYS = ("failing", "duplicates", "out_of_range", "non_prefix")


def _random_graph(num_rows: int, degree: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(7)
    return torch.randint(
        0, num_rows, (num_rows, degree), generator=generator, dtype=torch.int32
    )


class TestCagraTwoHopSearchModule(unittest.TestCase):
    def test_import_without_extension(self) -> None:
        from silvertorch.modules import (
            CagraTwoHopSearchModule as ExportedModule,
            CagraTwoHopSearchModuleBuilder as ExportedBuilder,
        )

        self.assertIs(ExportedModule, CagraTwoHopSearchModule)
        self.assertIs(ExportedBuilder, CagraTwoHopSearchModuleBuilder)
        self.assertTrue(issubclass(ExportedModule, torch.nn.Module))

        module = ExportedModule("l2")
        if HAS_CUVS:
            return
        # An extension that was built but does not load says so, instead of
        # claiming it was never built.
        if LOAD_ERROR is None:
            message = "built without the cuVS extension"
        else:
            message = "built but cannot be used"
        with self.assertRaisesRegex(RuntimeError, message):
            module(
                torch.zeros(1, 4),
                1,
                torch.zeros(1, 1, dtype=torch.int64),
            )
        # Building a graph needs the extension as well; supplying one does not.
        with self.assertRaisesRegex(RuntimeError, message):
            ExportedBuilder("l2").set_embeddings(torch.zeros(8, 4)).build()

    def test_buffers(self) -> None:
        module = CagraTwoHopSearchModule("inner_product")
        buffers = dict(module.named_buffers())
        self.assertEqual(set(buffers), {"embeddings", "graph"})
        self.assertEqual(buffers["embeddings"].dtype, torch.float32)
        self.assertEqual(buffers["graph"].dtype, torch.int32)
        self.assertEqual(buffers["embeddings"].numel(), 0)
        self.assertEqual(buffers["graph"].numel(), 0)
        self.assertEqual(len(list(module.parameters())), 0)

        embeddings = torch.randn(6, 8)
        graph = _random_graph(6, 3)
        module.set_embeddings(embeddings)
        module.set_graph(graph)
        self.assertTrue(torch.equal(module.embeddings, embeddings))
        self.assertTrue(torch.equal(module.graph, graph))
        state = module.state_dict()
        self.assertEqual(set(state), {"embeddings", "graph"})
        self.assertTrue(torch.equal(state["embeddings"], embeddings))
        self.assertTrue(torch.equal(state["graph"], graph))

        # .to() reaches the buffers: a dtype move casts the float table only.
        module.to(torch.float16)
        self.assertEqual(module.embeddings.dtype, torch.float16)
        self.assertEqual(module.graph.dtype, torch.int32)
        self.assertTrue(torch.equal(module.graph, graph))

        if HAS_CUDA:
            module.to("cuda")
            self.assertTrue(module.embeddings.is_cuda)
            self.assertTrue(module.graph.is_cuda)
            self.assertTrue(torch.equal(module.graph.cpu(), graph))

    def test_builder_validation(self) -> None:
        num_rows = 300
        embeddings = torch.randn(num_rows, 8)

        with self.assertRaisesRegex(ValueError, "embeddings"):
            CagraTwoHopSearchModuleBuilder("l2").build()

        def build_with(graph: torch.Tensor) -> CagraTwoHopSearchModule:
            return (
                CagraTwoHopSearchModuleBuilder("l2")
                .set_embeddings(embeddings)
                .set_graph(graph)
                .build()
            )

        too_high = _random_graph(num_rows, 4)
        too_high[17, 2] = num_rows
        with self.assertRaisesRegex(ValueError, "row positions"):
            build_with(too_high)

        negative = _random_graph(num_rows, 4)
        negative[0, 0] = -1
        with self.assertRaisesRegex(ValueError, "row positions"):
            build_with(negative)

        with self.assertRaisesRegex(ValueError, "int32"):
            build_with(_random_graph(num_rows, 4).to(torch.int64))

        with self.assertRaisesRegex(ValueError, "graph must be"):
            build_with(_random_graph(num_rows - 1, 4))

        with self.assertRaisesRegex(ValueError, "graph degree 256"):
            build_with(_random_graph(num_rows, 256))

        with self.assertRaisesRegex(ValueError, "metric"):
            CagraTwoHopSearchModuleBuilder("cosine")

        # The largest degree the search accepts passes.
        module = build_with(_random_graph(num_rows, 224))
        self.assertEqual(tuple(module.graph.shape), (num_rows, 224))

    def test_builder_pads(self) -> None:
        num_rows = 10
        graph = _random_graph(num_rows, 4)

        # A supplied graph needs neither the cuVS extension nor CUDA.
        with mock.patch(_REQUIRE_CUVS) as require_cuvs:
            for dtype, padded_dim in (
                (torch.float32, 68),
                (torch.float16, 72),
                (torch.int8, 80),
            ):
                with self.subTest(dtype=dtype):
                    embeddings = (20 * torch.randn(num_rows, 65)).to(dtype)
                    module = (
                        CagraTwoHopSearchModuleBuilder("inner_product")
                        .set_embeddings(embeddings)
                        .set_graph(graph)
                        .build()
                    )
                    self.assertEqual(module.query_dim, 65)
                    self.assertEqual(module.embeddings.dtype, dtype)
                    self.assertEqual(
                        tuple(module.embeddings.shape), (num_rows, padded_dim)
                    )
                    self.assertTrue(torch.equal(module.embeddings[:, :65], embeddings))
                    self.assertTrue(bool((module.embeddings[:, 65:] == 0).all()))
                    self.assertTrue(module.embeddings.is_contiguous())
                    self.assertEqual(module.embeddings.data_ptr() % 16, 0)
                    self.assertTrue(torch.equal(module.graph, graph))

            # A table of an aligned width whose memory starts at an odd offset: only
            # the clone rule applies. Of three consecutive float32 offsets at most
            # one is 16-byte aligned.
            storage = torch.randn(num_rows * 64 + 3)
            view: Optional[torch.Tensor] = None
            for offset in (1, 2, 3):
                candidate = storage[offset : offset + num_rows * 64].view(num_rows, 64)
                if candidate.data_ptr() % 16 != 0:
                    view = candidate
                    break
            assert view is not None
            expected = view.clone()
            module = (
                CagraTwoHopSearchModuleBuilder("l2")
                .set_embeddings(view)
                .set_graph(graph)
                .build()
            )
            self.assertEqual(module.query_dim, 64)
            self.assertEqual(tuple(module.embeddings.shape), (num_rows, 64))
            self.assertEqual(module.embeddings.data_ptr() % 16, 0)
            self.assertTrue(torch.equal(module.embeddings, expected))

            require_cuvs.assert_not_called()

    def test_routing_rule(self) -> None:
        # The pass counts come from the real conversion op, so a count of 10**6
        # needs a table of that many rows.
        num_rows = 10**6
        passes = torch.zeros(3, num_rows, dtype=torch.bool)
        passes[1, [5, 64, num_rows - 1]] = True
        passes[2] = True
        mask = pack_filtering_bit_mask(passes)
        del passes

        module = CagraTwoHopSearchModule("l2", scan_below_pass_count=10, query_dim=3)
        module.set_embeddings(torch.zeros(num_rows, 4))
        module.set_graph(torch.zeros(num_rows, 1, dtype=torch.int32))

        calls: List[Tuple[torch.Tensor, int, torch.Tensor, Optional[torch.Tensor]]] = []

        def fake_search(
            queries: torch.Tensor,
            k: int,
            bitset: torch.Tensor,
            filtering_bit_index: Optional[torch.Tensor],
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            calls.append((queries, k, bitset, filtering_bit_index))
            return (
                torch.zeros(queries.size(0), k),
                torch.zeros(queries.size(0), k, dtype=torch.int32),
            )

        module._search = fake_search

        with mock.patch(_REQUIRE_CUVS) as require_cuvs:
            # One mask row per query; queries of width query_dim, in another dtype.
            narrow = torch.arange(1, 10, dtype=torch.float64).view(3, 3)
            scores, indices, use_scan = module(narrow, 5, mask)
            require_cuvs.assert_called_once()
            self.assertEqual(tuple(scores.shape), (3, 5))
            self.assertEqual(tuple(indices.shape), (3, 5))
            self.assertEqual(use_scan.dtype, torch.bool)
            self.assertEqual(use_scan.tolist(), [True, True, False])

            seen_queries, seen_k, seen_bitset, seen_index = calls[-1]
            self.assertEqual(seen_k, 5)
            self.assertIsNone(seen_index)
            self.assertEqual(seen_queries.dtype, torch.float32)
            self.assertEqual(tuple(seen_queries.shape), (3, 4))
            self.assertTrue(seen_queries.is_contiguous())
            self.assertTrue(torch.equal(seen_queries[:, :3], narrow.to(torch.float32)))
            self.assertTrue(bool((seen_queries[:, 3] == 0).all()))
            self.assertEqual(seen_bitset.dtype, torch.int32)
            self.assertEqual(tuple(seen_bitset.shape), (3, 2 * ((num_rows + 63) // 64)))

            # Shared mask rows through filtering_bit_index; queries of table width
            # pass through unchanged.
            index = torch.tensor([2, 0, 1, 1, 2], dtype=torch.int64)
            full = torch.randn(5, 4)
            _, _, use_scan = module(full, 2, mask, index)
            self.assertEqual(use_scan.tolist(), [False, True, True, True, False])
            seen_queries, seen_k, seen_bitset, seen_index = calls[-1]
            self.assertEqual(seen_k, 2)
            self.assertIs(seen_index, index)
            self.assertTrue(torch.equal(seen_queries, full))
            self.assertEqual(seen_bitset.size(0), 3)

            # The comparison is strict: a count equal to the threshold stays.
            module.scan_below_pass_count = 3
            _, _, use_scan = module(narrow, 5, mask)
            self.assertEqual(use_scan.tolist(), [True, False, False])

            # No threshold: nothing is routed, with or without an index.
            module.scan_below_pass_count = None
            _, _, use_scan = module(narrow, 5, mask)
            self.assertEqual(use_scan.dtype, torch.bool)
            self.assertEqual(use_scan.tolist(), [False, False, False])
            _, _, use_scan = module(full, 2, mask, index)
            self.assertEqual(use_scan.dtype, torch.bool)
            self.assertEqual(use_scan.tolist(), [False] * 5)

    def test_rerank_buffer_and_builder(self) -> None:
        num_rows = 12
        graph = _random_graph(num_rows, 4)
        float_rows = torch.randn(num_rows, 65)
        int8_rows, _ = quantize_to_int8(float_rows)

        # The third buffer exists only once a re-rank table has been set.
        module = CagraTwoHopSearchModule("l2", rerank_candidates=7)
        self.assertEqual(set(dict(module.named_buffers())), {"embeddings", "graph"})
        module.set_rerank_embeddings(float_rows)
        self.assertEqual(
            set(module.state_dict()), {"embeddings", "graph", "rerank_embeddings"}
        )
        self.assertTrue(torch.equal(module.rerank_embeddings, float_rows))
        module.set_rerank_embeddings(float_rows.to(torch.float16))
        self.assertEqual(module.rerank_embeddings.dtype, torch.float16)
        self.assertEqual(len(dict(module.named_buffers())), 3)
        with self.assertRaisesRegex(ValueError, "rerank_embeddings must be"):
            module.set_rerank_embeddings(int8_rows)
        with self.assertRaisesRegex(ValueError, "rerank_embeddings must be"):
            module.set_rerank_embeddings(float_rows[0])
        with self.assertRaisesRegex(ValueError, "rerank_candidates"):
            CagraTwoHopSearchModule("l2", rerank_candidates=0)

        with mock.patch(_REQUIRE_CUVS) as require_cuvs:

            def builder() -> CagraTwoHopSearchModuleBuilder:
                return (
                    CagraTwoHopSearchModuleBuilder("inner_product")
                    .set_embeddings(int8_rows)
                    .set_graph(graph)
                )

            module = builder().set_rerank(float_rows, candidates=20).build()
            self.assertEqual(module.embeddings.dtype, torch.int8)
            self.assertEqual(tuple(module.embeddings.shape), (num_rows, 80))
            self.assertEqual(module.query_dim, 65)
            self.assertEqual(module.rerank_candidates, 20)
            # The re-rank table is kept as given: not padded, not cast.
            self.assertEqual(tuple(module.rerank_embeddings.shape), (num_rows, 65))
            self.assertTrue(torch.equal(module.rerank_embeddings, float_rows))
            # A dtype move reaches the float table and leaves the int8 one alone.
            module.to(torch.float16)
            self.assertEqual(module.embeddings.dtype, torch.int8)
            self.assertEqual(module.rerank_embeddings.dtype, torch.float16)

            module = builder().set_rerank(float_rows).build()
            self.assertIsNone(module.rerank_candidates)
            module = builder().build()
            self.assertNotIn("rerank_embeddings", dict(module.named_buffers()))
            self.assertIsNone(module.rerank_candidates)

            with self.assertRaisesRegex(ValueError, "re-rank table must be"):
                builder().set_rerank(float_rows[:-1]).build()
            with self.assertRaisesRegex(ValueError, "re-rank table must be"):
                builder().set_rerank(int8_rows).build()
            with self.assertRaisesRegex(ValueError, "candidate count"):
                builder().set_rerank(float_rows, candidates=0).build()
            with self.assertRaisesRegex(ValueError, "float32, float16 or int8"):
                (
                    CagraTwoHopSearchModuleBuilder("l2")
                    .set_embeddings(int8_rows.to(torch.uint8))
                    .set_graph(graph)
                    .build()
                )
            require_cuvs.assert_not_called()

    def test_int8_and_rerank_rule(self) -> None:
        # The search is replaced by a function that returns fixed candidates, so
        # this runs on every build: it tests what the module does around the op.
        num_rows, query_dim, table_dim, k, count = 500, 5, 16, 4, 9
        gen = torch.Generator().manual_seed(5)
        float_rows = torch.randn(num_rows, query_dim, generator=gen)
        float_queries = torch.randn(3, query_dim, generator=gen)
        int8_rows, scale = quantize_to_int8(float_rows)
        int8_queries, _ = quantize_to_int8(float_queries, scale=scale)
        mask = pack_filtering_bit_mask(torch.ones(3, num_rows, dtype=torch.bool))

        # Candidates as the op returns them: int32, best first, unfilled slots
        # last; query 1 has two and query 2 none.
        candidates = torch.stack(
            [torch.randperm(num_rows, generator=gen)[:count] for _ in range(3)]
        ).to(torch.int32)
        candidates[1, 2:] = -3
        candidates[2] = -3

        calls: List[Tuple[torch.Tensor, int]] = []

        def fake_search(
            queries: torch.Tensor,
            k: int,
            bitset: torch.Tensor,
            filtering_bit_index: Optional[torch.Tensor],
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            calls.append((queries, k))
            return torch.zeros(queries.size(0), k), candidates[:, :k].clone()

        def make(metric: str, rerank_count: Optional[int]) -> CagraTwoHopSearchModule:
            module = CagraTwoHopSearchModule(
                metric,
                query_dim=query_dim,
                invalid_index_value=-3,
                rerank_candidates=rerank_count,
            )
            module.set_embeddings(
                torch.nn.functional.pad(int8_rows, (0, table_dim - query_dim))
            )
            module.set_graph(torch.zeros(num_rows, 1, dtype=torch.int32))
            module._search = fake_search
            return module

        with mock.patch(_REQUIRE_CUVS):
            module = make("l2", count)

            # An int8 table takes int8 queries: float ones are not cast.
            with self.assertRaisesRegex(ValueError, "int8 table needs int8 queries"):
                module(float_queries, k, mask)
            with self.assertRaisesRegex(ValueError, "no re-rank"):
                module(int8_queries, k, mask, rerank_queries=float_queries)
            self.assertEqual(calls, [])

            # Without a re-rank table: the op's k and outputs, int8 queries padded.
            scores, indices, _ = module(int8_queries, k, mask)
            seen_queries, seen_k = calls[-1]
            self.assertEqual(seen_k, k)
            self.assertEqual(seen_queries.dtype, torch.int8)
            self.assertEqual(tuple(seen_queries.shape), (3, table_dim))
            self.assertTrue(torch.equal(seen_queries[:, :query_dim], int8_queries))
            self.assertTrue(bool((seen_queries[:, query_dim:] == 0).all()))
            self.assertTrue(torch.equal(indices, candidates[:, :k]))

            for metric in ("l2", "inner_product"):
                with self.subTest(metric=metric):
                    module = make(metric, count)
                    module.set_rerank_embeddings(float_rows)
                    # int8 queries cannot serve the float table.
                    with self.assertRaisesRegex(ValueError, "pass rerank_queries"):
                        module(int8_queries, k, mask)

                    scores, indices, use_scan = module(
                        int8_queries, k, mask, rerank_queries=float_queries
                    )
                    seen_queries, seen_k = calls[-1]
                    # The search is asked for the candidate count, not for k.
                    self.assertEqual(seen_k, count)
                    self.assertEqual(seen_queries.dtype, torch.int8)
                    self.assertEqual(scores.dtype, torch.float32)
                    self.assertEqual(indices.dtype, torch.int32)
                    self.assertEqual(tuple(scores.shape), (3, k))
                    self.assertEqual(tuple(indices.shape), (3, k))
                    self.assertEqual(use_scan.tolist(), [False] * 3)

                    want_scores, want_indices = rerank_candidates(
                        float_rows, float_queries, candidates, k, metric, -3
                    )
                    self.assertTrue(torch.equal(indices.to(torch.int64), want_indices))
                    filled = want_indices != -3
                    self.assertTrue(torch.equal(scores[filled], want_scores[filled]))
                    # The op's fill values, not the helper's infinities.
                    worst = FLT_MAX if metric == "l2" else -FLT_MAX
                    self.assertTrue(bool((scores[~filled] == worst).all()))
                    self.assertEqual(filled.sum(dim=1).tolist(), [k, 2, 0])
                    # And the best k of the candidates by the float rows.
                    is_candidate = torch.zeros(3, num_rows, dtype=torch.bool)
                    is_candidate[0, candidates[0].long()] = True
                    is_candidate[1, candidates[1, :2].long()] = True
                    _, truth = exact_filtered_topk(
                        float_rows, float_queries, k, metric, is_candidate
                    )
                    truth = truth.masked_fill(truth < 0, -3)
                    self.assertTrue(torch.equal(indices.to(torch.int64), truth))

                    # Float queries of the padded width are cut to the table's.
                    padded = torch.nn.functional.pad(
                        float_queries, (0, table_dim - query_dim)
                    )
                    again = module(int8_queries, k, mask, rerank_queries=padded)
                    self.assertTrue(torch.equal(again[1], indices))

                    # A count below k is raised to k; no count means k.
                    module.rerank_candidates = 2
                    module(int8_queries, k, mask, rerank_queries=float_queries)
                    self.assertEqual(calls[-1][1], k)
                    module.rerank_candidates = None
                    module(int8_queries, k, mask, rerank_queries=float_queries)
                    self.assertEqual(calls[-1][1], k)

                    # A table with another row count is refused.
                    module.set_rerank_embeddings(float_rows[:-1])
                    with self.assertRaisesRegex(RuntimeError, "rows of embeddings"):
                        module(int8_queries, k, mask, rerank_queries=float_queries)

            # A float table with a re-rank table: the float queries serve both.
            module = CagraTwoHopSearchModule(
                "l2", invalid_index_value=-3, rerank_candidates=count
            )
            module.set_embeddings(float_rows.to(torch.float16))
            module.set_graph(torch.zeros(num_rows, 1, dtype=torch.int32))
            module.set_rerank_embeddings(float_rows)
            module._search = fake_search
            scores, indices, _ = module(float_queries, k, mask)
            seen_queries, seen_k = calls[-1]
            self.assertEqual(seen_k, count)
            self.assertEqual(seen_queries.dtype, torch.float16)
            want_scores, want_indices = rerank_candidates(
                float_rows, float_queries, candidates, k, "l2", -3
            )
            self.assertTrue(torch.equal(indices.to(torch.int64), want_indices))

    def test_int8_rerank_end_to_end(self) -> None:
        if not HAS_CUDA:
            self.skipTest("CUDA not available")
        if LOAD_ERROR is not None:
            self.fail(LOAD_ERROR)
        if not HAS_CUVS:
            self.skipTest("built without SILVERTORCH_WITH_CUVS=1")

        device = torch.device("cuda")
        num_rows, dim, num_queries, k, count = 100_000, 65, 64, 10, 20
        rows, queries = make_clustered_data(
            num_rows, num_queries, dim, seed=4321, device=device
        )
        int8_rows, scale = quantize_to_int8(rows)
        int8_queries, _ = quantize_to_int8(queries, scale=scale)
        generator = torch.Generator().manual_seed(4321)
        passes = (torch.rand(num_queries, num_rows, generator=generator) < 0.03).to(
            device
        )
        mask = pack_filtering_bit_mask(passes)

        for metric in ("l2", "inner_product"):
            with self.subTest(metric=metric):
                module = (
                    CagraTwoHopSearchModuleBuilder(metric)
                    .set_embeddings(int8_rows)
                    .set_rerank(rows, candidates=count)
                    .set_search_params(itopk_size=256)
                    .set_device(device)
                    .build()
                )
                # 65 int8 columns are padded to 80; the float table is not padded.
                self.assertEqual(module.embeddings.dtype, torch.int8)
                self.assertEqual(tuple(module.embeddings.shape), (num_rows, 80))
                self.assertEqual(module.query_dim, dim)
                self.assertEqual(tuple(module.rerank_embeddings.shape), (num_rows, dim))

                _, truth_indices = exact_filtered_topk(rows, queries, k, metric, passes)

                scores, indices, _ = module(
                    int8_queries, k, mask, rerank_queries=queries
                )
                self.assertEqual(scores.dtype, torch.float32)
                self.assertEqual(indices.dtype, torch.int32)
                self.assertEqual(tuple(indices.shape), (num_queries, k))
                violations = count_violations(indices, passes)
                for key in _VIOLATION_KEYS:
                    self.assertEqual(violations[key], 0, (key, violations))
                self.assertTrue(bool((indices >= 0).all()))
                # Scores are those of the float rows, best first.
                gathered = rows[indices.long()].to(torch.float64)
                q = queries.to(torch.float64).unsqueeze(1)
                if metric == "l2":
                    exact = ((gathered - q) ** 2).sum(dim=-1)
                    ordered = scores[:, 1:] >= scores[:, :-1]
                else:
                    exact = (gathered * q).sum(dim=-1)
                    ordered = scores[:, 1:] <= scores[:, :-1]
                self.assertTrue(bool(ordered.all()))
                self.assertTrue(
                    torch.allclose(
                        scores.to(torch.float64), exact, rtol=1e-4, atol=1e-4
                    )
                )
                found = recall(indices, truth_indices)
                self.assertGreaterEqual(found, 0.90, f"recall {found}")

                # The same module without the re-rank table: scores in int8 units.
                plain = (
                    CagraTwoHopSearchModuleBuilder(metric)
                    .set_embeddings(int8_rows)
                    .set_graph(module.graph)
                    .set_search_params(itopk_size=256)
                    .set_device(device)
                    .build()
                )
                plain_scores, plain_indices, _ = plain(int8_queries, k, mask)
                violations = count_violations(plain_indices, passes)
                for key in _VIOLATION_KEYS:
                    self.assertEqual(violations[key], 0, (key, violations))
                gathered = int8_rows[plain_indices.long()].to(torch.float64)
                q = int8_queries.to(torch.float64).unsqueeze(1)
                if metric == "l2":
                    exact = ((gathered - q) ** 2).sum(dim=-1)
                else:
                    exact = (gathered * q).sum(dim=-1)
                self.assertTrue(torch.equal(plain_scores.to(torch.float64), exact))
                with self.assertRaisesRegex(ValueError, "int8 table needs int8"):
                    plain(queries, k, mask)

    def test_bloom_to_cagra_end_to_end(self) -> None:
        if not HAS_CUDA:
            self.skipTest("CUDA not available")
        # Built but not loadable is a broken build, not a reason to skip.
        if LOAD_ERROR is not None:
            self.fail(LOAD_ERROR)
        if not HAS_CUVS:
            self.skipTest("built without SILVERTORCH_WITH_CUVS=1")

        device = torch.device("cuda")
        num_rows, dim, num_queries, k = 200_000, 64, 64, 10
        num_labels, rare_label, threshold = 50, 1000, 1000
        bloom_k, bloom_hash_k = 4, 7

        rows, queries = make_clustered_data(
            num_rows, num_queries, dim, seed=1234, device=device
        )

        # One Bloom feature (id 1) with one value per row: a uniform label, so a
        # single-label query passes about 2% of the rows; three rows carry a rare
        # label for the routed queries.
        generator = torch.Generator().manual_seed(99)
        labels = torch.randint(0, num_labels, (num_rows,), generator=generator)
        labels[[11, 70_001, 150_003]] = rare_label
        bloom_index, bloom_bundle_b_offsets = torch.ops.st.bloom_index_build(
            torch.tensor([1], dtype=torch.int32, device=device),
            torch.arange(num_rows + 1, dtype=torch.int64, device=device),
            labels.to(device),
            32.0,
            bloom_k,
        )
        bloom = BloomIndexSearchModule(k=bloom_k, hash_k=bloom_hash_k)
        bloom.set_bloom_index(bloom_index)
        bloom.set_bloom_bundle_b_offsets(bloom_bundle_b_offsets)

        expressions = [f"1:{q % num_labels}" for q in range(num_queries - 8)]
        expressions += ["1:3 OR 1:4", "1:20 OR 1:41"]
        # Plans with NOT set the mask's padding bits.
        expressions += ["1:7 AND NOT 1:8", "1:30 AND NOT 1:2"]
        expressions += [f"1:{rare_label}"] * 4
        self.assertEqual(len(expressions), num_queries)
        routed = [False] * (num_queries - 4) + [True] * 4

        _, plans = FilterQueryParserModule(hash_k=bloom_hash_k)(
            expressions, torch.ones(1, dtype=torch.long)
        )
        plans_data, plans_offsets = plans[0].to(device), plans[1].to(device)
        mask = bloom(plans_data, plans_offsets, return_bool_mask=False)
        # The Bloom mask is the filter the engine receives: results are judged
        # against it, false positives included.
        passes = bloom(plans_data, plans_offsets, return_bool_mask=True)[:, :num_rows]
        self.assertEqual(mask.dtype, torch.int64)
        self.assertEqual(mask.size(0), num_queries)
        self.assertGreaterEqual(mask.size(1) * 64, num_rows)

        counts = passes.sum(dim=1)
        for query, count in enumerate(counts.tolist()):
            if routed[query]:
                self.assertTrue(3 <= count <= 200, (expressions[query], count))
            else:
                self.assertTrue(3000 <= count <= 9000, (expressions[query], count))

        shared_index = torch.arange(num_queries, device=device) % 4

        for metric in ("l2", "inner_product"):
            with self.subTest(metric=metric):
                module = (
                    CagraTwoHopSearchModuleBuilder(metric)
                    .set_embeddings(rows)
                    .set_search_params(itopk_size=256)
                    .set_scan_below_pass_count(threshold)
                    .set_device(device)
                    .build()
                )
                self.assertEqual(module.query_dim, dim)
                self.assertEqual(module.graph.dtype, torch.int32)
                self.assertEqual(tuple(module.graph.shape), (num_rows, 64))
                self.assertTrue(module.graph.is_cuda)

                scores, indices, use_scan = module(queries, k, mask)
                self.assertEqual(tuple(scores.shape), (num_queries, k))
                self.assertEqual(tuple(indices.shape), (num_queries, k))
                self.assertEqual(scores.dtype, torch.float32)
                self.assertEqual(indices.dtype, torch.int32)

                violations = count_violations(indices, passes)
                for key in _VIOLATION_KEYS:
                    self.assertEqual(violations[key], 0, (key, violations))

                # Best first; unfilled slots carry the worst score of the metric.
                if metric == "l2":
                    ordered = scores[:, 1:] >= scores[:, :-1]
                else:
                    ordered = scores[:, 1:] <= scores[:, :-1]
                self.assertTrue(bool(ordered.all()))

                self.assertEqual(use_scan.dtype, torch.bool)
                self.assertTrue(torch.equal(use_scan, counts < threshold))
                self.assertEqual(use_scan.tolist(), routed)

                # Queries flagged for the scan are the caller's to overwrite; the
                # floor applies to the ones the graph search keeps.
                _, truth_indices = exact_filtered_topk(rows, queries, k, metric, passes)
                keep = ~use_scan
                found = recall(indices[keep], truth_indices[keep])
                self.assertGreaterEqual(found, 0.90, f"recall {found}")

                # Four mask rows shared by all queries through filtering_bit_index.
                _, shared_indices, shared_use_scan = module(
                    queries, k, mask[:4].contiguous(), shared_index
                )
                shared_passes = passes[shared_index]
                violations = count_violations(shared_indices, shared_passes)
                for key in _VIOLATION_KEYS:
                    self.assertEqual(violations[key], 0, (key, violations))
                self.assertTrue(
                    torch.equal(shared_use_scan, counts[shared_index] < threshold)
                )
                _, truth_indices = exact_filtered_topk(
                    rows, queries, k, metric, shared_passes
                )
                found = recall(shared_indices, truth_indices)
                self.assertGreaterEqual(found, 0.90, f"recall {found} (shared rows)")


if __name__ == "__main__":
    unittest.main()
