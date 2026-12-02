# SPDX-License-Identifier: Apache-2.0

# pyre-unsafe

"""Tests for filtering_bit_mask_to_bitset: the pure-torch reference, the CPU
kernel against the reference, and the CUDA kernel against the CPU kernel."""

import re
import unittest
from typing import List, Tuple

import silvertorch.ops._load_ops  # noqa: F401
import torch
from silvertorch.ops.cagra_utils import (
    pack_bitset,
    pack_filtering_bit_mask,
    reference_filtering_bit_mask_to_bitset,
    unpack_bitset,
    unpack_filtering_bit_mask,
)

HAS_CUDA = torch.cuda.is_available()

# Document counts around the 32-bit and 64-bit word boundaries and around the
# 2048-document padding unit of the Bloom index.
NUM_DOCS = [1, 31, 32, 33, 63, 64, 65, 100, 2048, 2049]


def _used_words(num_docs: int) -> int:
    return (num_docs + 63) // 64


def _random_words(rows: int, words: int, gen: torch.Generator) -> torch.Tensor:
    """int64 (rows, words) with all 64 bits random."""
    hi = torch.randint(0, 1 << 32, (rows, words), generator=gen, dtype=torch.int64)
    lo = torch.randint(0, 1 << 32, (rows, words), generator=gen, dtype=torch.int64)
    return (hi << 32) | lo


def _with_garbage(
    mask: torch.Tensor, num_docs: int, extra_words: int, gen: torch.Generator
) -> torch.Tensor:
    """Set random padding bits in the last used word and append random words."""
    rows, used = mask.shape
    out = mask.clone()
    pad_bits = used * 64 - num_docs
    if pad_bits > 0:
        # Document i is bit 63 - (i % 64): the padding documents are the low bits.
        out[:, -1] |= _random_words(rows, 1, gen)[:, 0] & ((1 << pad_bits) - 1)
    if extra_words > 0:
        out = torch.cat([out, _random_words(rows, extra_words, gen)], dim=1)
    return out.contiguous()


def _convert(mask: torch.Tensor, num_docs: int) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.st.filtering_bit_mask_to_bitset(mask, num_docs)


class TestFilteringBitMaskToBitset(unittest.TestCase):
    def _assert_contract(
        self, bitset: torch.Tensor, pass_counts: torch.Tensor, rows: int, num_docs: int
    ) -> None:
        self.assertEqual(bitset.dtype, torch.int32)
        self.assertEqual(tuple(bitset.shape), (rows, 2 * _used_words(num_docs)))
        self.assertEqual(pass_counts.dtype, torch.int64)
        self.assertEqual(tuple(pass_counts.shape), (rows,))

    def test_registered(self) -> None:
        self.assertTrue(hasattr(torch.ops.st, "filtering_bit_mask_to_bitset"))

    def test_reference_bit_by_bit(self) -> None:
        gen = torch.Generator().manual_seed(11)
        for num_docs in NUM_DOCS:
            with self.subTest(num_docs=num_docs):
                passes = torch.rand(3, num_docs, generator=gen) < 0.5
                mask = pack_filtering_bit_mask(passes)
                self.assertEqual(tuple(mask.shape), (3, _used_words(num_docs)))
                self.assertTrue(
                    torch.equal(unpack_filtering_bit_mask(mask, num_docs), passes)
                )

                bitset, pass_counts = reference_filtering_bit_mask_to_bitset(
                    mask, num_docs
                )
                self._assert_contract(bitset, pass_counts, 3, num_docs)
                self.assertTrue(torch.equal(unpack_bitset(bitset, num_docs), passes))
                self.assertTrue(torch.equal(pass_counts, passes.sum(dim=1)))
                # The reference and the direct packer are independent code.
                self.assertTrue(torch.equal(bitset, pack_bitset(passes)))

    def test_cpu_matches_reference(self) -> None:
        gen = torch.Generator().manual_seed(12)
        for num_docs in NUM_DOCS:
            for extra_words in (0, 3):
                with self.subTest(num_docs=num_docs, extra_words=extra_words):
                    passes = torch.rand(3, num_docs, generator=gen) < 0.3
                    mask = _with_garbage(
                        pack_filtering_bit_mask(passes), num_docs, extra_words, gen
                    )
                    before = mask.clone()

                    bitset, pass_counts = _convert(mask, num_docs)
                    expected_bitset, expected_counts = (
                        reference_filtering_bit_mask_to_bitset(mask, num_docs)
                    )

                    self._assert_contract(bitset, pass_counts, 3, num_docs)
                    self.assertTrue(torch.equal(bitset, expected_bitset))
                    self.assertTrue(torch.equal(pass_counts, expected_counts))
                    # Garbage beyond num_docs changes nothing.
                    self.assertTrue(torch.equal(bitset, pack_bitset(passes)))
                    self.assertTrue(torch.equal(pass_counts, passes.sum(dim=1)))
                    # The conversion is a copy.
                    self.assertTrue(torch.equal(mask, before))

    def test_padding_cleared(self) -> None:
        rows, num_docs, words = 3, 100, 32
        mask = torch.full((rows, words), -1, dtype=torch.int64)

        bitset, pass_counts = _convert(mask, num_docs)

        self.assertEqual(tuple(bitset.shape), (rows, 4))
        all_bits = unpack_bitset(bitset, bitset.size(1) * 32)
        self.assertTrue(bool(all_bits[:, :num_docs].all()))
        self.assertEqual(all_bits.sum(dim=1).tolist(), [num_docs] * rows)
        self.assertEqual(pass_counts.tolist(), [num_docs] * rows)

    def test_bloom_output(self) -> None:
        # The 4-document corpus of the README quick start.
        feature_ids = torch.tensor([1, 2], dtype=torch.int32)
        feature_values = torch.tensor(
            [100, 200, 201, 100, 101, 200, 102, 202, 100, 200, 203],
            dtype=torch.long,
        )
        feature_offsets = torch.tensor([0, 1, 3, 5, 6, 7, 8, 9, 11], dtype=torch.long)
        num_docs = feature_offsets.numel() // feature_ids.numel()
        k, hash_k, b_multiplier = 3, 7, 5.0
        bloom_index, bundle_b_offsets = torch.ops.st.bloom_index_build(
            feature_ids, feature_offsets, feature_values, b_multiplier, k
        )

        expressions = [
            "1:100",  # TERM
            "1:100 AND 2:200",  # AND
            "NOT 1:100",  # NOT
            "1:100 AND NOT 2:201",
            "",  # the empty expression matches everything
        ]
        not_row, empty_row = 2, 4
        silvertorch_ks = torch.full((len(expressions),), k, dtype=torch.long)
        _, tensors = torch.ops.st.parse_expression_query_batch(
            expressions, silvertorch_ks, hash_k, True, 5
        )
        plans_data, plans_offsets = tensors[0], tensors[1]

        def search(return_bool_mask: bool) -> torch.Tensor:
            return torch.ops.st.bloom_index_search_batch(
                bloom_index,
                bundle_b_offsets,
                plans_data,
                plans_offsets,
                k,
                hash_k,
                return_bool_mask,
            )

        bool_mask = search(True)
        packed = search(False)
        self.assertEqual(packed.dtype, torch.int64)
        padded_docs = packed.size(1) * 64
        self.assertEqual(tuple(bool_mask.shape), (len(expressions), padded_docs))
        self.assertGreater(padded_docs, num_docs)

        # NOT and the empty expression set bits of documents that do not
        # exist; the conversion has to drop them.
        padding = unpack_filtering_bit_mask(packed, padded_docs)[:, num_docs:]
        self.assertTrue(bool(padding[not_row].any()))
        self.assertTrue(bool(padding[empty_row].all()))

        bitset, pass_counts = _convert(packed, num_docs)

        self._assert_contract(bitset, pass_counts, len(expressions), num_docs)
        expected = bool_mask[:, :num_docs]
        self.assertTrue(torch.equal(unpack_bitset(bitset, num_docs), expected))
        self.assertTrue(torch.equal(pass_counts, expected.sum(dim=1)))
        self.assertEqual(int(pass_counts[empty_row]), num_docs)
        all_bits = unpack_bitset(bitset, bitset.size(1) * 32)
        self.assertFalse(bool(all_bits[:, num_docs:].any()))

        # The whole padded width taken as documents converts bit for bit.
        bitset, pass_counts = _convert(packed, padded_docs)
        self.assertTrue(torch.equal(unpack_bitset(bitset, padded_docs), bool_mask))
        self.assertTrue(torch.equal(pass_counts, bool_mask.sum(dim=1)))

    def test_shapes_and_dtypes(self) -> None:
        gen = torch.Generator().manual_seed(13)
        cases: List[Tuple[int, int, int]] = [
            # rows, mask words, num_docs
            (1, 1, 1),
            (1, 1, 64),
            (2, 2, 65),
            (5, 4, 129),
            (3, 40, 2049),
            (4, 40, 100),
        ]
        for rows, words, num_docs in cases:
            with self.subTest(rows=rows, words=words, num_docs=num_docs):
                bitset, pass_counts = _convert(
                    _random_words(rows, words, gen), num_docs
                )
                self._assert_contract(bitset, pass_counts, rows, num_docs)
                self.assertTrue(bitset.is_contiguous())

        for words, num_docs in ((5, 300), (1, 1)):
            with self.subTest(rows=0, words=words, num_docs=num_docs):
                bitset, pass_counts = _convert(
                    torch.empty((0, words), dtype=torch.int64), num_docs
                )
                self._assert_contract(bitset, pass_counts, 0, num_docs)

    def test_validation(self) -> None:
        prefix = "filtering_bit_mask_to_bitset: "

        def zeros(
            shape: Tuple[int, ...], dtype: torch.dtype, device: str
        ) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        # Each case builds its mask on the device: a copy to another device
        # would make the non-contiguous one contiguous.
        cases = [
            (
                lambda d: zeros((2, 2), torch.int32, d),
                64,
                "filtering_bit_mask must be int64 (got ",
            ),
            (
                lambda d: zeros((2, 2), torch.float32, d),
                64,
                "filtering_bit_mask must be int64 (got ",
            ),
            (
                lambda d: zeros((4,), torch.int64, d),
                64,
                "filtering_bit_mask must be a contiguous 2-D tensor",
            ),
            (
                lambda d: zeros((2, 2, 2), torch.int64, d),
                64,
                "filtering_bit_mask must be a contiguous 2-D tensor",
            ),
            (
                lambda d: zeros((4, 6), torch.int64, d)[:, ::2],
                64,
                "filtering_bit_mask must be a contiguous 2-D tensor",
            ),
            (
                lambda d: zeros((2, 2), torch.int64, d),
                0,
                "num_docs must be positive (got 0)",
            ),
            (
                lambda d: zeros((2, 2), torch.int64, d),
                -3,
                "num_docs must be positive (got -3)",
            ),
            (
                lambda d: zeros((2, 2), torch.int64, d),
                129,
                "filtering_bit_mask has 128 bits per row, fewer than num_docs = 129",
            ),
        ]
        devices = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]
        for device in devices:
            self.assertFalse(zeros((4, 6), torch.int64, device)[:, ::2].is_contiguous())
            for make_mask, num_docs, message in cases:
                with self.subTest(device=device, message=message, num_docs=num_docs):
                    with self.assertRaisesRegex(
                        RuntimeError, re.escape(prefix + message)
                    ):
                        _convert(make_mask(device), num_docs)
            # The largest num_docs this width accepts.
            bitset, pass_counts = _convert(zeros((2, 2), torch.int64, device), 128)
            self._assert_contract(bitset, pass_counts, 2, 128)
            self.assertEqual(pass_counts.tolist(), [0, 0])

    def test_cuda_matches_cpu(self) -> None:
        if not HAS_CUDA:
            self.skipTest("CUDA not available")
        gen = torch.Generator().manual_seed(14)
        # rows, num_docs, extra mask words
        cases: List[Tuple[int, int, int]] = []
        for num_docs in NUM_DOCS:
            cases.append((1, num_docs, 0))
            cases.append((7, num_docs, 2))
        # The kernel covers a row in blocks of 1024 words: 128 threads, each
        # taking 8 words 128 apart. A block adds its count to the row's counter.
        cases += [
            # 601 used words: 89 threads take 5 words, the others 4.
            (3, 64 * 600 + 17, 1),
            # 517 used words: 5 threads take 5 words, the others 4.
            (3, 64 * 517 - 20, 0),
            # 512 used words: every thread takes 4 words.
            (2, 64 * 512, 0),
            # 1023 used words: only the last thread stops one word short.
            (2, 64 * 1023 - 9, 0),
            # 1024 used words: one full block per row, with and without a
            # partial last word.
            (3, 64 * 1024, 0),
            (3, 64 * 1024 - 1, 2),
            # 1025 used words: the second block holds one word, 1 document.
            (3, 64 * 1024 + 1, 1),
            # 2048 used words: two full blocks per row.
            (2, 64 * 2048, 0),
            # 3202 used words: three full blocks and a block of 130 words.
            (3, 64 * 3202 - 47, 2),
            # More rows than one launch covers (gridDim.y <= 65535).
            (65540, 70, 1),
        ]
        for rows, num_docs, extra_words in cases:
            with self.subTest(rows=rows, num_docs=num_docs, extra_words=extra_words):
                used = _used_words(num_docs)
                mask = _random_words(rows, used + extra_words, gen)

                bitset_cpu, counts_cpu = _convert(mask, num_docs)
                bitset_cuda, counts_cuda = _convert(mask.cuda(), num_docs)

                self.assertTrue(bitset_cuda.is_cuda)
                self.assertTrue(counts_cuda.is_cuda)
                self._assert_contract(bitset_cuda, counts_cuda, rows, num_docs)
                self.assertTrue(torch.equal(bitset_cuda.cpu(), bitset_cpu))
                self.assertTrue(torch.equal(counts_cuda.cpu(), counts_cpu))

        with self.subTest(rows=0):
            bitset, pass_counts = _convert(
                torch.empty((0, 5), dtype=torch.int64, device="cuda"), 300
            )
            self.assertTrue(bitset.is_cuda)
            self._assert_contract(bitset, pass_counts, 0, 300)

        # Every bit set: each full block counts 65,536 documents, and the
        # counts of all blocks of a row must add up to num_docs exactly.
        with self.subTest(all_ones=True):
            rows, num_docs = 3, 64 * 3202 - 47
            mask = torch.full((rows, 3204), -1, dtype=torch.int64, device="cuda")
            bitset, pass_counts = _convert(mask, num_docs)
            self._assert_contract(bitset, pass_counts, rows, num_docs)
            self.assertEqual(pass_counts.tolist(), [num_docs] * rows)
            all_bits = unpack_bitset(bitset.cpu(), bitset.size(1) * 32)
            self.assertTrue(bool(all_bits[:, :num_docs].all()))
            self.assertFalse(bool(all_bits[:, num_docs:].any()))

        # Sparse masks: one set bit per row, once in every warp of every
        # block, and an empty last row. A block whose first warp holds no bit
        # must still add its count, and the words that are zero must still be
        # written to the output.
        with self.subTest(sparse=True):
            num_docs, used = 64 * 3202 - 47, 3202
            # (block, warp) -> word: thread 32 * warp + 7 of the block, in its
            # third loop iteration except in the last block (130 words).
            words = [
                1024 * block + (256 if block < 3 else 0) + 32 * warp + 7
                for block in range(4)
                for warp in range(4)
            ]
            rows = len(words) + 1
            mask = torch.zeros((rows, used + 2), dtype=torch.int64)
            for row, word in enumerate(words):
                mask[row, word] = 1 << (row + 3)
            mask_cuda = mask.cuda()
            # Best effort: leave non-zero bytes where the output is likely to
            # be allocated (after every other allocation of this subtest), so
            # that a word the kernel skipped would show.
            stale = torch.full((rows, 2 * used), -1, dtype=torch.int32, device="cuda")
            del stale

            bitset_cpu, counts_cpu = _convert(mask, num_docs)
            bitset_cuda, counts_cuda = _convert(mask_cuda, num_docs)

            self._assert_contract(bitset_cuda, counts_cuda, rows, num_docs)
            self.assertEqual(counts_cpu.tolist(), [1] * len(words) + [0])
            self.assertEqual(counts_cuda.tolist(), [1] * len(words) + [0])
            self.assertTrue(torch.equal(bitset_cuda.cpu(), bitset_cpu))
