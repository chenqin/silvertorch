// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>

// Plain C. No cuVS, RAFT, RMM or CCCL header may reach this translation unit:
// it is compiled with torch's flags and the CUDA toolkit's own CCCL.
#include "st_cuvs_bridge.h"

namespace st::ops::cagra_two_hop_search {

using at::Tensor;

namespace {

// The per-query bitset pointers are computed as int64 tensor elements and
// handed to cuVS as an array of device pointers.
static_assert(
    sizeof(void*) == sizeof(int64_t),
    "cagra_two_hop_search stores device pointers in an int64 tensor");

constexpr int64_t kMaxRows = std::numeric_limits<int32_t>::max();
// Upper graph degree of the cuVS MULTI_CTA search.
constexpr int64_t kMaxGraphDegree = 224;
// cuVS keeps the search knobs, and counts derived from them, in 32-bit fields.
constexpr int64_t kMaxSearchKnob = std::numeric_limits<int32_t>::max();
// cuVS searches a batch in launches of at most this many queries (the largest
// grid dimension of a CUDA device) and computes two positions in 32 bits: the
// output offset of a launch, k * (queries before it), and the slot of a thread
// block's results inside a launch, 32 * (thread blocks per query * queries).
constexpr int64_t kMaxQueriesPerLaunch = 65535;
constexpr int64_t kMaxOutputSlots = std::numeric_limits<uint32_t>::max();
constexpr int64_t kMaxThreadBlocksPerLaunch = int64_t{1} << 27;
constexpr size_t kErrorBufferSize = 1024;

const char* dtype_name(at::ScalarType t) {
  switch (t) {
    case at::kFloat:
      return "float32";
    case at::kHalf:
      return "float16";
    case at::kDouble:
      return "float64";
    case at::kBFloat16:
      return "bfloat16";
    case at::kLong:
      return "int64";
    case at::kInt:
      return "int32";
    case at::kShort:
      return "int16";
    case at::kChar:
      return "int8";
    case at::kByte:
      return "uint8";
    case at::kBool:
      return "bool";
    default:
      return c10::toString(t);
  }
}

// Bytes per element of an accepted table, 0 for every other type.
int64_t accepted_itemsize(at::ScalarType t) {
  switch (t) {
    case at::kFloat:
      return 4;
    case at::kHalf:
      return 2;
    case at::kChar:
      return 1;
    default:
      return 0;
  }
}

bool on_device_of(const Tensor& reference, const Tensor& t) {
  return t.is_cuda() && t.get_device() == reference.get_device();
}

// The checks on embeddings, shared by both ops. `op` is the message prefix.
void check_embeddings(const char* op, const Tensor& embeddings, int64_t min_rows) {
  const at::ScalarType dtype = embeddings.scalar_type();
  const int64_t itemsize = accepted_itemsize(dtype);
  TORCH_CHECK(
      itemsize != 0 && embeddings.dim() == 2 && embeddings.is_contiguous(),
      op,
      ": embeddings must be a contiguous 2-D float32, float16 or int8 tensor "
      "(got ",
      dtype_name(dtype),
      ")");

  // cuVS batches queries only over rows whose stride equals their width and is
  // a multiple of 16 bytes; other widths are refused by its dataset view or
  // searched one query per kernel launch.
  const int64_t dim = embeddings.size(1);
  const int64_t row_bytes = dim * itemsize;
  TORCH_CHECK(
      row_bytes > 0 && row_bytes % 16 == 0,
      op,
      ": embeddings.size(1) = ",
      dim,
      " gives ",
      row_bytes,
      "-byte rows; cuVS needs a multiple of 16 bytes (float32: D % 4 == 0, "
      "float16: D % 8 == 0, int8: D % 16 == 0). Zero-pad embeddings and "
      "queries, e.g. with silvertorch.ops.cagra_utils.pad_rows_for_cagra");

  // The distance kernels load rows as 16-byte vectors and cuVS checks only the
  // stride, so a misaligned base would fault on the device.
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(embeddings.data_ptr()) % 16 == 0,
      op,
      ": embeddings data pointer is not 16-byte aligned (a view at an odd "
      "storage offset); pass embeddings.clone()");

  const int64_t n = embeddings.size(0);
  TORCH_CHECK(
      n >= min_rows && n <= kMaxRows,
      op,
      ": embeddings must have between ",
      min_rows,
      " and 2^31 - 1 rows (got ",
      n,
      ")");
}

int32_t parse_metric(const char* op, const std::string& metric) {
  const bool inner_product = metric == "inner_product";
  TORCH_CHECK(
      inner_product || metric == "l2",
      op,
      ": metric must be \"inner_product\" or \"l2\" (got \"",
      metric,
      "\")");
  return inner_product ? ST_CUVS_METRIC_INNER_PRODUCT : ST_CUVS_METRIC_L2;
}

int32_t bridge_dtype(const Tensor& embeddings) {
  // check_embeddings has run: only the three accepted types reach this.
  switch (embeddings.scalar_type()) {
    case at::kHalf:
      return ST_CUVS_DTYPE_FLOAT16;
    case at::kChar:
      return ST_CUVS_DTYPE_INT8;
    default:
      return ST_CUVS_DTYPE_FLOAT32;
  }
}

std::tuple<Tensor, Tensor> cagra_two_hop_search_cuda(
    const Tensor& embeddings,
    const Tensor& graph,
    const Tensor& queries,
    int64_t k,
    std::string metric,
    const Tensor& filtering_bitset,
    const std::optional<Tensor>& filtering_bit_index,
    int64_t itopk_size,
    int64_t search_width,
    int64_t max_iterations,
    int64_t num_random_samplings,
    int64_t invalid_index_value) {
  const char* op = "cagra_two_hop_search";

  // The dispatcher sends a call here as soon as one argument is a CUDA tensor.
  TORCH_CHECK(
      embeddings.is_cuda() && on_device_of(embeddings, graph) &&
          on_device_of(embeddings, queries) &&
          on_device_of(embeddings, filtering_bitset) &&
          (!filtering_bit_index.has_value() ||
           on_device_of(embeddings, *filtering_bit_index)),
      "cagra_two_hop_search: all tensors must be on the same CUDA device");

  check_embeddings(op, embeddings, 1);
  const int64_t n = embeddings.size(0);
  const int64_t dim = embeddings.size(1);

  TORCH_CHECK(
      graph.scalar_type() == at::kInt && graph.dim() == 2 &&
          graph.is_contiguous() && graph.size(0) == n,
      "cagra_two_hop_search: graph must be a contiguous int32 tensor of shape (",
      n,
      ", G) (got ",
      graph.sizes(),
      ", ",
      dtype_name(graph.scalar_type()),
      ")");
  const int64_t graph_degree = graph.size(1);
  TORCH_CHECK(
      graph_degree >= 1 && graph_degree <= kMaxGraphDegree,
      "cagra_two_hop_search: graph degree ",
      graph_degree,
      " is outside [1, 224], the range of the MULTI_CTA search");

  // Queries need no pointer alignment (the kernel reads them element by
  // element) but must have the table's width and element type: cuVS has no
  // search of an int8 table with float queries.
  TORCH_CHECK(
      queries.scalar_type() == embeddings.scalar_type() && queries.dim() == 2 &&
          queries.size(1) == dim && queries.is_contiguous(),
      "cagra_two_hop_search: queries must be contiguous (B, ",
      dim,
      ") ",
      dtype_name(embeddings.scalar_type()),
      " (got ",
      queries.sizes(),
      ", ",
      dtype_name(queries.scalar_type()),
      ")");
  const int64_t b = queries.size(0);

  const int32_t metric_code = parse_metric(op, metric);

  TORCH_CHECK(
      itopk_size >= 1 && search_width >= 1 && num_random_samplings >= 1 &&
          max_iterations >= 0,
      "cagra_two_hop_search: itopk_size, search_width and num_random_samplings "
      "must be >= 1 and max_iterations >= 0");
  // A larger value would be narrowed to 32 bits inside cuVS and searched with
  // other parameters than the ones given (2^32 random samplings become 0).
  TORCH_CHECK(
      itopk_size <= kMaxSearchKnob && search_width <= kMaxSearchKnob &&
          max_iterations <= kMaxSearchKnob &&
          num_random_samplings <= kMaxSearchKnob,
      "cagra_two_hop_search: itopk_size, search_width, max_iterations and "
      "num_random_samplings must not exceed 2^31 - 1");

  // MULTI_CTA runs max(search_width, ceil(itopk_size / 32)) thread blocks per
  // query and each contributes at most 32 results.
  const int64_t num_cta =
      std::max(search_width, itopk_size / 32 + (itopk_size % 32 != 0 ? 1 : 0));
  const int64_t k_bound = num_cta > std::numeric_limits<int64_t>::max() / 32
      ? std::numeric_limits<int64_t>::max()
      : 32 * num_cta;
  TORCH_CHECK(
      k >= 1 && k <= k_bound,
      "cagra_two_hop_search: k = ",
      k,
      " must be in [1, 32 * max(search_width, ceil(itopk_size / 32)) = ",
      k_bound,
      "]; raise itopk_size");

  // Past these two bounds the 32-bit positions inside cuVS wrap and results
  // land in other queries' rows, with no error.
  TORCH_CHECK(
      b <= kMaxOutputSlots / k,
      "cagra_two_hop_search: B * k = ",
      b,
      " * ",
      k,
      " must be below 2^32; split the batch");
  const int64_t per_launch = std::min(b, kMaxQueriesPerLaunch);
  TORCH_CHECK(
      per_launch == 0 || num_cta <= kMaxThreadBlocksPerLaunch / per_launch,
      "cagra_two_hop_search: max(search_width, ceil(itopk_size / 32)) * "
      "min(B, 65535) = ",
      num_cta,
      " * ",
      per_launch,
      " must not exceed 2^27; lower itopk_size or split the batch");

  TORCH_CHECK(
      filtering_bitset.scalar_type() == at::kInt,
      "cagra_two_hop_search: filtering_bitset must be int32 (LSB-first 32-bit "
      "words). An int64 tensor is a SilverTorch filtering_bit_mask: convert it "
      "with torch.ops.st.filtering_bit_mask_to_bitset");
  const int64_t min_words = (n + 31) / 32;
  TORCH_CHECK(
      filtering_bitset.dim() == 2 && filtering_bitset.is_contiguous() &&
          filtering_bitset.size(1) >= min_words,
      "cagra_two_hop_search: filtering_bitset must be contiguous 2-D with at "
      "least ",
      min_words,
      " words per row (got ",
      filtering_bitset.sizes(),
      ")");
  const int64_t m = filtering_bitset.size(0);
  const int64_t words_per_row = filtering_bitset.size(1);

  TORCH_CHECK(
      filtering_bit_index.has_value() || m == b,
      "cagra_two_hop_search: filtering_bitset has ",
      m,
      " rows for ",
      b,
      " queries; pass filtering_bit_index to share rows");

  if (filtering_bit_index.has_value()) {
    const Tensor& index = *filtering_bit_index;
    bool index_ok =
        index.scalar_type() == at::kLong && index.dim() == 1 && index.size(0) == b;
    if (index_ok && b > 0) {
      // One O(B) reduction with a host read. An out-of-range row would become
      // a wild device pointer that cuVS dereferences.
      index_ok = index.min().item<int64_t>() >= 0 &&
          index.max().item<int64_t>() < m;
    }
    TORCH_CHECK(
        index_ok,
        "cagra_two_hop_search: filtering_bit_index must be int64 of shape (",
        b,
        ",) with values in [0, ",
        m,
        ")");
  }

  TORCH_CHECK(
      invalid_index_value >= std::numeric_limits<int32_t>::min() &&
          invalid_index_value <= std::numeric_limits<int32_t>::max(),
      "cagra_two_hop_search: invalid_index_value must fit in int32");

  // The bridge requires the device to be current on this thread.
  at::cuda::OptionalCUDAGuard device_guard;
  device_guard.set_index(embeddings.get_device());

  const at::TensorOptions index_options = embeddings.options().dtype(at::kInt);
  const at::TensorOptions score_options = embeddings.options().dtype(at::kFloat);
  if (b == 0) {
    return std::make_tuple(
        at::empty({b, k}, score_options), at::empty({b, k}, index_options));
  }

  // query_bitsets of cuVS: a DEVICE array with one device pointer per query,
  // here the address of that query's bitset row.
  const int64_t row_stride_bytes =
      words_per_row * static_cast<int64_t>(sizeof(int32_t));
  const int64_t bitset_base = static_cast<int64_t>(
      reinterpret_cast<intptr_t>(filtering_bitset.data_ptr<int32_t>()));
  const Tensor rows = filtering_bit_index.has_value()
      ? *filtering_bit_index
      : at::arange(at::Scalar(b), embeddings.options().dtype(at::kLong));
  const Tensor bitset_ptrs = rows.mul(at::Scalar(row_stride_bytes))
                                 .add_(at::Scalar(bitset_base))
                                 .contiguous();

  // cuVS writes uint32 ids straight into the int32 storage.
  Tensor indices = at::empty({b, k}, index_options);
  Tensor scores = at::empty({b, k}, score_options);

  // cuVS runs on its own stream. Everything torch queued on the current stream
  // (the caller's mask and conversion, the pointer array above) must have
  // completed before cuVS reads it, so this wait comes after those ops.
  AT_CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream()));

  st_cuvs_search_args args{};
  args.device = static_cast<int32_t>(embeddings.get_device());
  args.dtype = bridge_dtype(embeddings);
  args.metric = metric_code;
  args.reserved = 0;
  args.dataset = embeddings.data_ptr();
  args.n_rows = n;
  args.dim = dim;
  args.graph = reinterpret_cast<const uint32_t*>(graph.data_ptr<int32_t>());
  args.graph_degree = graph_degree;
  args.queries = queries.data_ptr();
  args.n_queries = b;
  args.k = k;
  args.query_bitsets =
      reinterpret_cast<const uint32_t* const*>(bitset_ptrs.data_ptr<int64_t>());
  args.neighbors = reinterpret_cast<uint32_t*>(indices.data_ptr<int32_t>());
  args.distances = scores.data_ptr<float>();
  args.itopk_size = itopk_size;
  args.search_width = search_width;
  args.max_iterations = max_iterations;
  args.num_random_samplings = num_random_samplings;

  // The bridge returns only after its GPU work has completed, on success and
  // on failure, so the tensors above may be released when the check throws.
  char err[kErrorBufferSize] = {0};
  const int rc = st_cuvs_cagra_two_hop_search(&args, err, sizeof(err));
  const char* err_message = err;
  TORCH_CHECK(
      rc == ST_CUVS_OK, "cagra_two_hop_search: cuVS error (", rc, "): ", err_message);

  // Keyed on the id, not on cuVS's sentinel distances: its 0xFFFFFFFF reads as
  // -1 in int32.
  const Tensor invalid = indices.lt(at::Scalar(static_cast<int64_t>(0)))
                             .bitwise_or_(indices.ge(at::Scalar(n)));
  scores.masked_fill_(
      invalid, at::Scalar(metric_code == ST_CUVS_METRIC_L2 ? FLT_MAX : -FLT_MAX));
  indices.masked_fill_(invalid, at::Scalar(invalid_index_value));

  return std::make_tuple(std::move(scores), std::move(indices));
}

Tensor cagra_build_cuda(
    const Tensor& embeddings,
    std::string metric,
    int64_t graph_degree,
    int64_t intermediate_graph_degree) {
  const char* op = "cagra_build";

  TORCH_CHECK(
      embeddings.is_cuda(),
      "cagra_build: all tensors must be on the same CUDA device");
  check_embeddings(op, embeddings, 2);
  const int64_t n = embeddings.size(0);
  const int32_t metric_code = parse_metric(op, metric);

  TORCH_CHECK(
      graph_degree >= 1 && graph_degree <= kMaxGraphDegree,
      "cagra_build: graph_degree must be in [1, 224] (got ",
      graph_degree,
      ")");
  // Inside these bounds cuVS does not lower either degree, so the result has
  // exactly the shape allocated below.
  TORCH_CHECK(
      graph_degree <= intermediate_graph_degree &&
          intermediate_graph_degree <= n - 1,
      "cagra_build: need graph_degree <= intermediate_graph_degree <= N - 1 "
      "(got ",
      graph_degree,
      ", ",
      intermediate_graph_degree,
      ", N = ",
      n,
      ")");

  at::cuda::OptionalCUDAGuard device_guard;
  device_guard.set_index(embeddings.get_device());

  Tensor graph =
      at::empty({n, graph_degree}, embeddings.options().dtype(at::kInt));

  // As in the search: the caller's pending writes to the table must have
  // completed before cuVS reads it on its own stream.
  AT_CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream()));

  st_cuvs_build_args args{};
  args.device = static_cast<int32_t>(embeddings.get_device());
  args.dtype = bridge_dtype(embeddings);
  args.metric = metric_code;
  args.reserved = 0;
  args.dataset = embeddings.data_ptr();
  args.n_rows = n;
  args.dim = embeddings.size(1);
  args.graph_degree = graph_degree;
  args.intermediate_graph_degree = intermediate_graph_degree;
  args.graph_out = reinterpret_cast<uint32_t*>(graph.data_ptr<int32_t>());

  char err[kErrorBufferSize] = {0};
  const int rc = st_cuvs_cagra_build(&args, err, sizeof(err));
  const char* err_message = err;
  TORCH_CHECK(rc == ST_CUVS_OK, "cagra_build: cuVS error (", rc, "): ", err_message);

  return graph;
}

} // namespace

TORCH_LIBRARY_IMPL(st, CUDA, m) {
  m.impl(
      "cagra_two_hop_search",
      torch::dispatch(
          c10::DispatchKey::CUDA, TORCH_FN(cagra_two_hop_search_cuda)));
}

TORCH_LIBRARY_IMPL(st, CUDA, m) {
  m.impl(
      "cagra_build",
      torch::dispatch(c10::DispatchKey::CUDA, TORCH_FN(cagra_build_cuda)));
}

} // namespace st::ops::cagra_two_hop_search
