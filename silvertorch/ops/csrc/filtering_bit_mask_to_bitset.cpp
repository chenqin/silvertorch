// SPDX-License-Identifier: Apache-2.0

#include <torch/library.h> // @manual
#include <torch/torch.h> // @manual

#include <cstdint>
#include <cstring>
#include <tuple>

// The output words are written as 64-bit values and read by the consumer as
// pairs of 32-bit words; that is only the same layout on a little-endian host.
static_assert(
    __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
    "filtering_bit_mask_to_bitset needs a little-endian host");

namespace st::ops::filtering_bit_mask_to_bitset {

using at::Tensor;

namespace {

inline uint64_t reverse_bits_64(uint64_t x) {
  x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
  x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
  x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
  x = ((x >> 8) & 0x00FF00FF00FF00FFULL) | ((x & 0x00FF00FF00FF00FFULL) << 8);
  x = ((x >> 16) & 0x0000FFFF0000FFFFULL) | ((x & 0x0000FFFF0000FFFFULL) << 16);
  return (x >> 32) | (x << 32);
}

// mask:        [row_count, mask_words] int64 words, MSB-first.
// bitset:      storage of [row_count, 2 * used_words] int32 words; one 8-byte
//              store per input word (memcpy: the storage is typed int32).
// pass_counts: [row_count].
void convert_rows(
    const int64_t* mask,
    int64_t row_count,
    int64_t mask_words,
    int64_t used_words,
    int64_t num_docs,
    int32_t* bitset,
    int64_t* pass_counts) {
  const int64_t tail_docs = num_docs % 64;
  const uint64_t tail_mask =
      tail_docs != 0 ? (1ULL << tail_docs) - 1ULL : ~0ULL;
  for (int64_t row = 0; row < row_count; ++row) {
    const int64_t* in = mask + row * mask_words;
    int32_t* out = bitset + row * used_words * 2;
    int64_t count = 0;
    for (int64_t word = 0; word < used_words; ++word) {
      uint64_t x = reverse_bits_64(static_cast<uint64_t>(in[word]));
      if (word == used_words - 1) {
        x &= tail_mask;
      }
      std::memcpy(out + word * 2, &x, sizeof(x));
      count += __builtin_popcountll(x);
    }
    pass_counts[row] = count;
  }
}

} // namespace

static std::tuple<Tensor, Tensor> filtering_bit_mask_to_bitset_cpu(
    const Tensor& filtering_bit_mask,
    int64_t num_docs) {
  TORCH_CHECK(
      filtering_bit_mask.scalar_type() == at::kLong,
      "filtering_bit_mask_to_bitset: filtering_bit_mask must be int64 (got ",
      filtering_bit_mask.scalar_type(),
      ")");
  TORCH_CHECK(
      filtering_bit_mask.dim() == 2 && filtering_bit_mask.is_contiguous(),
      "filtering_bit_mask_to_bitset: filtering_bit_mask must be a contiguous "
      "2-D tensor");
  TORCH_CHECK(
      num_docs >= 1,
      "filtering_bit_mask_to_bitset: num_docs must be positive (got ",
      num_docs,
      ")");
  const int64_t row_count = filtering_bit_mask.size(0);
  const int64_t mask_words = filtering_bit_mask.size(1);
  // Compared in words: mask_words * 64 cannot overflow for a real tensor, and
  // (num_docs - 1) / 64 + 1 cannot overflow for any positive num_docs.
  const int64_t used_words = (num_docs - 1) / 64 + 1;
  TORCH_CHECK(
      mask_words >= used_words,
      "filtering_bit_mask_to_bitset: filtering_bit_mask has ",
      mask_words * 64,
      " bits per row, fewer than num_docs = ",
      num_docs);

  const auto options =
      at::TensorOptions().device(filtering_bit_mask.device());
  Tensor bitset = at::empty({row_count, used_words * 2}, options.dtype(at::kInt));
  Tensor pass_counts = at::empty({row_count}, options.dtype(at::kLong));
  if (row_count > 0) {
    convert_rows(
        filtering_bit_mask.data_ptr<int64_t>(),
        row_count,
        mask_words,
        used_words,
        num_docs,
        bitset.data_ptr<int32_t>(),
        pass_counts.data_ptr<int64_t>());
  }
  return std::make_tuple(std::move(bitset), std::move(pass_counts));
}

TORCH_LIBRARY_FRAGMENT(st, m) {
  // filtering_bit_mask_to_bitset: convert SilverTorch filtering bit masks to
  // the bitset layout of cuVS (the layout cagra_two_hop_search takes), and
  // count the passing documents of each mask.
  //
  // The two layouts hold the same information in opposite bit orders:
  //   SilverTorch mask: int64 words, MSB-first. Document i is bit
  //     63 - (i % 64) of word i / 64. This is what bloom_index_search_batch
  //     returns with return_bool_mask=False and what the GPU fused_kmean_ann
  //     reads as filtering_bit_mask.
  //   cuVS bitset: 32-bit words, LSB-first. Row i is bit i & 31 of word
  //     i >> 5 (the int32 words read as uint32).
  // The conversion reverses the bits of each 64-bit word and stores the
  // result as two 32-bit words. It is a copy: the input is left untouched, so
  // it can still be passed to fused_kmean_ann.
  //
  // Bits at positions >= num_docs are cleared in the output and do not count,
  // whatever the input holds there. A Bloom mask can therefore be passed as
  // is: its rows are padded to a multiple of 2048 documents, and query plans
  // with NOT or an empty expression set the padding bits.
  //
  // Mask bit i is row position i. Nothing is reordered: the masks, the
  // embedding table and the CAGRA graph must share one row order.
  //
  // Runs on CPU and CUDA; the outputs are on the device of the input.
  //
  // Args:
  //   filtering_bit_mask: 2-D int64 tensor of shape (M, W), contiguous. One
  //     mask per row, W * 64 >= num_docs. Words at or beyond
  //     ceil(num_docs / 64) are ignored.
  //   num_docs: int >= 1. Number of documents (rows of the embedding table)
  //     each mask covers.
  //
  // Returns:
  //   A tuple of two tensors:
  //     bitset: int32 tensor of shape (M, 2 * ceil(num_docs / 64)). Every bit
  //       at a position >= num_docs is 0.
  //     pass_counts: int64 tensor of shape (M,). Number of set bits among the
  //       first num_docs documents of each mask. For a Bloom mask this counts
  //       candidates, false positives included.
  //   M == 0 returns empty tensors of these shapes.
  //
  // Example:
  //   # 2 masks over 70 documents: 2 int64 words per mask
  //   mask = zeros(2, 2, dtype=int64)
  //   mask[0, 0] = 1 << 62                        # document 1
  //   mask[1, 1] = 1 << 58                        # document 64 + 5 = 69
  //
  //   bitset, pass_counts = st.filtering_bit_mask_to_bitset(mask, 70)
  //   # bitset.shape == (2, 4)
  //   # bitset[0] == [2, 0, 0, 0]                 -- bit 1 of word 0
  //   # bitset[1] == [0, 0, 32, 0]                -- bit 5 of word 2
  //   # pass_counts == [1, 1]
  m.def(
      "filtering_bit_mask_to_bitset("
      "Tensor filtering_bit_mask, "
      "int num_docs"
      ") -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(st, CPU, m) {
  m.impl(
      "filtering_bit_mask_to_bitset",
      torch::dispatch(
          c10::DispatchKey::CPU, TORCH_FN(filtering_bit_mask_to_bitset_cpu)));
}

} // namespace st::ops::filtering_bit_mask_to_bitset
