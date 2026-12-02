// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/macros/Macros.h>
#include <cuda.h> // @manual
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <tuple>

// The kernel stores 64-bit words that the consumer reads as pairs of 32-bit
// words; that is only the same layout on a little-endian host.
static_assert(
    __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
    "filtering_bit_mask_to_bitset needs a little-endian host");

namespace st::ops::filtering_bit_mask_to_bitset {

using at::Tensor;

namespace {

constexpr int kWarpThreadCount = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * kWarpThreadCount;
// Words of one mask row that each thread converts. A block covers
// kWordsPerBlock consecutive words of one row (65,536 documents) and adds
// their set bits to the row's counter with a single atomicAdd: the counter of
// a row is one address shared by every block of that row, and one atomicAdd
// per warp on it took several times longer than the conversion itself.
constexpr int kWordsPerThread = 8;
constexpr int64_t kWordsPerBlock =
    static_cast<int64_t>(kThreadsPerBlock) * kWordsPerThread;
// CUDA limit of gridDim.y; more mask rows than this take several launches.
constexpr int64_t kMaxRowsPerLaunch = 65535;

// Launched with kThreadsPerBlock threads per block. Grid: x covers the used
// words of one mask row in blocks of kWordsPerBlock consecutive words, y is
// the mask row (plus row_offset).
//
// mask:        [*, mask_words] int64 words read as uint64, MSB-first.
// bitset:      storage of [*, 2 * used_words] int32 words, written as one
//              aligned 64-bit word per input word.
// pass_counts: [*] int64, zero-initialised by the caller.
// tail_mask:   the bits of the last used word that are documents (all 64
//              when num_docs is a multiple of 64).
__global__ void filtering_bit_mask_to_bitset_kernel(
    const uint64_t* mask,
    uint64_t* bitset,
    int64_t* pass_counts,
    int64_t mask_words,
    int64_t used_words,
    uint64_t tail_mask,
    int64_t row_offset,
    TORCH_DSA_KERNEL_ARGS) {
  __shared__ int warp_counts[kWarpsPerBlock];

  const int64_t row = row_offset + static_cast<int64_t>(blockIdx.y);
  const uint64_t* in = mask + row * mask_words;
  uint64_t* out = bitset + row * used_words;

  // Thread t takes the words t, t + kThreadsPerBlock, ... of its block, so
  // the threads of a warp read and write consecutive words in every
  // iteration. The words of a thread ascend: the first one past the end of
  // the row ends its loop.
  int64_t word =
      static_cast<int64_t>(blockIdx.x) * kWordsPerBlock + threadIdx.x;
  // At most 64 * kWordsPerThread per thread and 64 * kWordsPerBlock per
  // block: far below the range of int.
  int count = 0;
  for (int i = 0; i < kWordsPerThread && word < used_words;
       ++i, word += kThreadsPerBlock) {
    uint64_t x = __brevll(in[word]);
    if (word == used_words - 1) {
      x &= tail_mask;
    }
    out[word] = x;
    count += __popcll(x);
  }

  // Threads without a word must not return above: the shuffles read all 32
  // lanes of the warp and the barrier waits for every thread of the block.
  for (int offset = kWarpThreadCount / 2; offset > 0; offset /= 2) {
    count += __shfl_down_sync(0xffffffff, count, offset);
  }
  if (threadIdx.x % kWarpThreadCount == 0) {
    warp_counts[threadIdx.x / kWarpThreadCount] = count;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int block_count = 0;
    for (int warp = 0; warp < kWarpsPerBlock; ++warp) {
      block_count += warp_counts[warp];
    }
    if (block_count != 0) {
      // The stored values are non-negative, so the signed and the unsigned
      // 64-bit additions are the same operation.
      atomicAdd(
          reinterpret_cast<unsigned long long*>(&pass_counts[row]),
          static_cast<unsigned long long>(block_count));
    }
  }
}

} // namespace

std::tuple<Tensor, Tensor> filtering_bit_mask_to_bitset_cuda(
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

  at::cuda::OptionalCUDAGuard device_guard;
  device_guard.set_index(filtering_bit_mask.get_device());

  const auto options =
      at::TensorOptions().device(filtering_bit_mask.device());
  Tensor bitset = at::empty({row_count, used_words * 2}, options.dtype(at::kInt));
  Tensor pass_counts = at::zeros({row_count}, options.dtype(at::kLong));
  if (row_count == 0) {
    // A grid with a zero dimension is an invalid launch.
    return std::make_tuple(std::move(bitset), std::move(pass_counts));
  }

  const uint64_t* mask_ptr = reinterpret_cast<const uint64_t*>(
      filtering_bit_mask.data_ptr<int64_t>());
  uint64_t* bitset_ptr =
      reinterpret_cast<uint64_t*>(bitset.data_ptr<int32_t>());
  int64_t* pass_counts_ptr = pass_counts.data_ptr<int64_t>();

  const int64_t tail_docs = num_docs % 64;
  const uint64_t tail_mask =
      tail_docs != 0 ? (1ULL << tail_docs) - 1ULL : ~0ULL;
  const unsigned int blocks_per_row = static_cast<unsigned int>(
      (used_words + kWordsPerBlock - 1) / kWordsPerBlock);
  auto stream = at::cuda::getCurrentCUDAStream();
  for (int64_t row_offset = 0; row_offset < row_count;
       row_offset += kMaxRowsPerLaunch) {
    const int64_t rows = std::min(kMaxRowsPerLaunch, row_count - row_offset);
    const dim3 grid(blocks_per_row, static_cast<unsigned int>(rows));
    TORCH_DSA_KERNEL_LAUNCH(
        filtering_bit_mask_to_bitset_kernel,
        grid,
        kThreadsPerBlock,
        0,
        stream,
        mask_ptr,
        bitset_ptr,
        pass_counts_ptr,
        mask_words,
        used_words,
        tail_mask,
        row_offset);
  }
  return std::make_tuple(std::move(bitset), std::move(pass_counts));
}

TORCH_LIBRARY_IMPL(st, CUDA, m) {
  m.impl(
      "filtering_bit_mask_to_bitset",
      torch::dispatch(
          c10::DispatchKey::CUDA, TORCH_FN(filtering_bit_mask_to_bitset_cuda)));
}

} // namespace st::ops::filtering_bit_mask_to_bitset
