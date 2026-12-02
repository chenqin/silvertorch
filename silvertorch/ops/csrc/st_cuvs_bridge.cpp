// SPDX-License-Identifier: Apache-2.0
//
// st_cuvs_bridge.cpp: implementation of st_cuvs_bridge.h on the cuVS C++ API
// (cuvs::neighbors::cagra).
//
// This is the only translation unit that includes cuVS, RAFT, RMM or CCCL headers, and it
// includes no torch header. It is host code (g++ -std=c++20, not nvcc). setup.py compiles it
// with the include directories of its cuVS build ahead of the CUDA toolkit's, because the toolkit
// bundles an older CCCL than the one libcuvs was built with.
#include "st_cuvs_bridge.h"

// Must precede every other CUDA or cuVS header, and <cuda_fp16.h> must not be included
// directly: this file is built with -fvisibility=hidden, and cuVS's wrapper makes __half first
// seen under default visibility, so that index<half, ...> symbols match the ones libcuvs exports.
#include <cuvs/core/cuda_fp16.hpp>

#include <cuda_runtime.h>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/version_config.h>
#include <raft/core/bitset.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#if __has_include(<cuda/version>)
#include <cuda/version>
#endif

#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>

namespace {

namespace cagra = cuvs::neighbors::cagra;
using bitset_filter_t = cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>;
using bitset_view_t   = bitset_filter_t::view_t;

static_assert(sizeof(half) == 2, "float16 rows are read as CUDA half");
static_assert(sizeof(void*) == 8, "query_bitsets is an array of 64-bit device pointers");

int fail(int code, char* err, size_t err_len, const char* what)
{
  if (err != nullptr && err_len > 0) {
    std::snprintf(err, err_len, "%s", what != nullptr ? what : "unknown error");
  }
  return code;
}

// Runs f and turns every exception into an error code and message: nothing may unwind through
// the C boundary. This file's own argument checks throw std::invalid_argument.
template <typename F>
int guarded(char* err, size_t err_len, F&& f) noexcept
{
  if (err != nullptr && err_len > 0) { err[0] = '\0'; }
  try {
    return f();
  } catch (const std::invalid_argument& e) {
    return fail(ST_CUVS_ERR_ARGUMENT, err, err_len, e.what());
  } catch (const std::bad_alloc& e) {  // includes rmm::bad_alloc and rmm::out_of_memory
    return fail(ST_CUVS_ERR_MEMORY, err, err_len, e.what());
  } catch (const std::exception& e) {  // raft::exception, raft::cuda_error, rmm::logic_error, ...
    return fail(ST_CUVS_ERR_CUVS, err, err_len, e.what());
  } catch (...) {
    return fail(ST_CUVS_ERR_UNKNOWN, err, err_len, "exception of unknown type");
  }
}

// Per-device state. `res` outlives every call so that cuVS's dataset descriptor cache, which
// lives inside the raft::resources, persists across calls. That cache records its ready state
// per stream handle, which is safe only while calls on a device are serialised (`mu`, held for
// the whole call) and synchronised before returning. `res` keeps RAFT's default stream and the
// current RMM device resource: no pool is installed.
struct entry {
  std::mutex mu;
  raft::device_resources res;
};

// One entry per CUDA device, created on first use and never destroyed: the map, its mutex and
// the entries are leaked on purpose, so no destructor of this file makes a CUDA call during
// process exit. The device must be current on the calling thread, because raft::device_resources
// binds to the device that is current when it is constructed.
entry& entry_for_current_device(int device)
{
  static std::mutex* const registry_mu         = new std::mutex;
  static std::map<int, entry*>* const registry = new std::map<int, entry*>;
  std::lock_guard<std::mutex> lock(*registry_mu);
  auto it = registry->find(device);
  if (it == registry->end()) { it = registry->emplace(device, new entry).first; }
  return *it->second;
}

// Runs f(res) on the entry of `device` with the entry mutex held. On an exception the stream is
// synchronised (best effort) before the exception leaves, so that no kernel still reads or
// writes caller memory when the C function returns its error code.
template <typename F>
int run_on_device(int32_t device, F&& f)
{
  int current          = -1;
  const cudaError_t rc = cudaGetDevice(&current);
  if (rc != cudaSuccess) {
    throw std::runtime_error(std::string("cudaGetDevice failed: ") + cudaGetErrorString(rc));
  }
  if (current != device) {
    throw std::invalid_argument("args->device is " + std::to_string(device) +
                                " but the current CUDA device of this thread is " +
                                std::to_string(current));
  }
  entry& e = entry_for_current_device(current);
  std::lock_guard<std::mutex> lock(e.mu);
  try {
    f(e.res);
  } catch (...) {
    try {
      e.res.sync_stream();
    } catch (...) {
    }
    throw;
  }
  return ST_CUVS_OK;
}

void check_common(int32_t dtype, int32_t metric, int32_t reserved)
{
  if (reserved != 0) { throw std::invalid_argument("args->reserved must be 0"); }
  if (dtype != ST_CUVS_DTYPE_FLOAT32 && dtype != ST_CUVS_DTYPE_FLOAT16 &&
      dtype != ST_CUVS_DTYPE_INT8) {
    throw std::invalid_argument("args->dtype is not an ST_CUVS_DTYPE_* value");
  }
  if (metric != ST_CUVS_METRIC_INNER_PRODUCT && metric != ST_CUVS_METRIC_L2) {
    throw std::invalid_argument("args->metric is not an ST_CUVS_METRIC_* value");
  }
}

cuvs::distance::DistanceType to_distance_type(int32_t metric)
{
  return metric == ST_CUVS_METRIC_INNER_PRODUCT ? cuvs::distance::DistanceType::InnerProduct
                                                : cuvs::distance::DistanceType::L2Expanded;
}

// Non-owning view of the caller's rows. cuVS throws unless the row width in bytes is a multiple
// of 16 (float32: dim % 4 == 0, float16: dim % 8 == 0, int8: dim % 16 == 0). Nothing is copied.
template <typename T>
auto padded_view(raft::device_resources& res, const void* dataset, int64_t n_rows, int64_t dim)
{
  auto rows =
    raft::make_device_matrix_view<const T, int64_t>(static_cast<const T*>(dataset), n_rows, dim);
  return cuvs::neighbors::make_device_padded_dataset_view(res, rows);
}

template <typename T>
void search_impl(raft::device_resources& res, const st_cuvs_search_args& a)
{
  auto view  = padded_view<T>(res, a.dataset, a.n_rows, a.dim);
  auto graph =
    raft::make_device_matrix_view<const uint32_t, int64_t>(a.graph, a.n_rows, a.graph_degree);
  // The index borrows both views and owns nothing: constructing it per call copies no rows and
  // does no work proportional to n_rows for these two metrics.
  cagra::device_padded_index<T, uint32_t> index(res, to_distance_type(a.metric), view, graph);

  cagra::search_params sp;
  // Only MULTI_CTA implements PASSING_TWO_HOP, and query_bitsets fails with any other algorithm.
  sp.algo                 = cagra::search_algo::MULTI_CTA;
  sp.filter_expansion     = cagra::filter_expansion_mode::PASSING_TWO_HOP;
  sp.itopk_size           = static_cast<size_t>(a.itopk_size);
  sp.search_width         = static_cast<size_t>(a.search_width);
  sp.max_iterations       = static_cast<size_t>(a.max_iterations);
  sp.num_random_samplings = static_cast<uint32_t>(a.num_random_samplings);
  sp.query_bitsets        = a.query_bitsets;

  auto queries = raft::make_device_matrix_view<const T, int64_t>(
    static_cast<const T*>(a.queries), a.n_queries, a.dim);
  auto neighbors = raft::make_device_matrix_view<uint32_t, int64_t>(a.neighbors, a.n_queries, a.k);
  auto distances = raft::make_device_matrix_view<float, int64_t>(a.distances, a.n_queries, a.k);

  // cuVS requires a bitset_filter object even though, with query_bitsets set, the kernel takes
  // every word from the per-query pointers and never reads this view. The view's pointer keys a
  // process-lifetime cache inside cuVS that is never evicted, so it must be an address that is
  // stable per index rather than a per-call bitset: the graph pointer serves as that anchor. It
  // is never read as a bitset.
  bitset_filter_t filter(bitset_view_t(const_cast<uint32_t*>(a.graph), a.n_rows));

  cagra::search(res, sp, index, queries, neighbors, distances, filter);
  res.sync_stream();
}

template <typename T>
void build_impl(raft::device_resources& res, const st_cuvs_build_args& a)
{
  auto view = padded_view<T>(res, a.dataset, a.n_rows, a.dim);

  cagra::index_params ip;
  ip.metric                    = to_distance_type(a.metric);
  ip.graph_degree              = static_cast<size_t>(a.graph_degree);
  ip.intermediate_graph_degree = static_cast<size_t>(a.intermediate_graph_degree);
  // Only the graph is wanted; the returned index owns it and holds no dataset.
  ip.attach_dataset_on_build = false;

  auto index       = cagra::build(res, ip, view);
  const auto graph = index.graph();
  // cuVS lowers the degrees (with a warning) when they do not fit the row count; graph_out has
  // the requested shape, so a different shape must not be copied into it.
  if (static_cast<int64_t>(graph.extent(0)) != a.n_rows ||
      static_cast<int64_t>(graph.extent(1)) != a.graph_degree) {
    throw std::runtime_error(
      "cuVS built a graph of shape (" + std::to_string(static_cast<long long>(graph.extent(0))) +
      ", " + std::to_string(static_cast<long long>(graph.extent(1))) + "), expected (" +
      std::to_string(static_cast<long long>(a.n_rows)) + ", " +
      std::to_string(static_cast<long long>(a.graph_degree)) + ")");
  }
  const size_t bytes =
    static_cast<size_t>(a.n_rows) * static_cast<size_t>(a.graph_degree) * sizeof(uint32_t);
  const cudaError_t rc = cudaMemcpyAsync(a.graph_out,
                                         graph.data_handle(),
                                         bytes,
                                         cudaMemcpyDeviceToDevice,
                                         raft::resource::get_cuda_stream(res).get());
  if (rc != cudaSuccess) {
    throw std::runtime_error(std::string("copying the graph failed: ") + cudaGetErrorString(rc));
  }
  // The copy must complete while `index` (the source of the copy) is still alive.
  res.sync_stream();
}

}  // namespace

extern "C" {

const char* st_cuvs_bridge_info(void)
{
  static const std::string info = [] {
    char buf[256];
    std::snprintf(buf,
                  sizeof(buf),
                  "cuvs %02d.%02d.%02d cccl %d cuda-headers %d gcc %s c++ %ld",
                  CUVS_VERSION_MAJOR,
                  CUVS_VERSION_MINOR,
                  CUVS_VERSION_PATCH,
#ifdef CCCL_VERSION
                  static_cast<int>(CCCL_VERSION),
#else
                  -1,
#endif
                  static_cast<int>(CUDART_VERSION),
                  __VERSION__,
                  static_cast<long>(__cplusplus));
    return std::string(buf);
  }();
  return info.c_str();
}

int st_cuvs_cagra_two_hop_search(const st_cuvs_search_args* args, char* err, size_t err_len)
{
  return guarded(err, err_len, [&]() -> int {
    if (args == nullptr) { throw std::invalid_argument("args is null"); }
    const st_cuvs_search_args& a = *args;
    check_common(a.dtype, a.metric, a.reserved);
    if (a.dataset == nullptr || a.graph == nullptr || a.queries == nullptr ||
        a.query_bitsets == nullptr || a.neighbors == nullptr || a.distances == nullptr) {
      throw std::invalid_argument(
        "dataset, graph, queries, query_bitsets, neighbors and distances must not be null");
    }
    if (a.n_rows <= 0 || a.dim <= 0 || a.graph_degree <= 0 || a.n_queries <= 0 || a.k <= 0) {
      throw std::invalid_argument("n_rows, dim, graph_degree, n_queries and k must be positive");
    }
    if (a.itopk_size <= 0 || a.search_width <= 0 || a.num_random_samplings <= 0 ||
        a.max_iterations < 0) {
      throw std::invalid_argument(
        "itopk_size, search_width and num_random_samplings must be positive and max_iterations "
        "must not be negative");
    }
    // cuVS keeps these in 32-bit fields: a larger value would be narrowed and searched as another.
    constexpr int64_t knob_max = std::numeric_limits<int32_t>::max();
    if (a.itopk_size > knob_max || a.search_width > knob_max || a.max_iterations > knob_max ||
        a.num_random_samplings > knob_max) {
      throw std::invalid_argument(
        "itopk_size, search_width, max_iterations and num_random_samplings must not exceed "
        "2^31 - 1");
    }
    // Row ids are 32-bit inside cuVS, and so is the output offset k * (queries before a launch).
    if (a.n_rows > std::numeric_limits<int32_t>::max()) {
      throw std::invalid_argument("n_rows must not exceed 2^31 - 1");
    }
    if (a.n_queries > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) / a.k) {
      throw std::invalid_argument("n_queries * k must be below 2^32");
    }
    return run_on_device(a.device, [&](raft::device_resources& res) {
      switch (a.dtype) {
        case ST_CUVS_DTYPE_FLOAT16: search_impl<half>(res, a); break;
        case ST_CUVS_DTYPE_INT8: search_impl<int8_t>(res, a); break;
        default: search_impl<float>(res, a); break;
      }
    });
  });
}

int st_cuvs_cagra_build(const st_cuvs_build_args* args, char* err, size_t err_len)
{
  return guarded(err, err_len, [&]() -> int {
    if (args == nullptr) { throw std::invalid_argument("args is null"); }
    const st_cuvs_build_args& a = *args;
    check_common(a.dtype, a.metric, a.reserved);
    if (a.dataset == nullptr || a.graph_out == nullptr) {
      throw std::invalid_argument("dataset and graph_out must not be null");
    }
    if (a.n_rows <= 0 || a.dim <= 0 || a.graph_degree <= 0 || a.intermediate_graph_degree <= 0) {
      throw std::invalid_argument(
        "n_rows, dim, graph_degree and intermediate_graph_degree must be positive");
    }
    if (a.n_rows > std::numeric_limits<int32_t>::max()) {
      throw std::invalid_argument("n_rows must not exceed 2^31 - 1");
    }
    return run_on_device(a.device, [&](raft::device_resources& res) {
      switch (a.dtype) {
        case ST_CUVS_DTYPE_FLOAT16: build_impl<half>(res, a); break;
        case ST_CUVS_DTYPE_INT8: build_impl<int8_t>(res, a); break;
        default: build_impl<float>(res, a); break;
      }
    });
  });
}

}  // extern "C"
