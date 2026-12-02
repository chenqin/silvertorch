// SPDX-License-Identifier: Apache-2.0
//
// st_cuvs_bridge_selftest.cpp: torch-free check of the cuVS bridge (st_cuvs_bridge.h). It uses
// the plain C interface and the CUDA runtime only: cudaMalloc memory, host-generated data and a
// host brute-force reference. It tells a problem of the cuVS build, or of the bridge, apart from
// a problem of loading them next to torch. It is not built by setup.py and not collected by
// pytest.
//
// Build and run from silvertorch/ops/csrc after a build with SILVERTORCH_WITH_CUVS=1, with
// P = build/cuvs/prefix of the repository (the cuVS that setup.py built and installed there, as
// an absolute path), CU = CUDA toolkit root and OUT = a scratch directory:
//
//   g++ -x c++ -O2 -std=c++20 -fPIC -shared -fvisibility=hidden -fvisibility-inlines-hidden -Wall \
//     -DRAFT_SYSTEM_LITTLE_ENDIAN=1 -DRAFT_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_INFO \
//     -DCCCL_DISABLE_PDL -DCUB_DISABLE_NAMESPACE_MAGIC -DCUB_IGNORE_NAMESPACE_MAGIC_ERROR \
//     -DTHRUST_DISABLE_ABI_NAMESPACE -DTHRUST_IGNORE_ABI_NAMESPACE_ERROR \
//     -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CUDA \
//     -DTHRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_CPP -DCUVS_BUILD_CAGRA_HNSWLIB \
//     -I. -I"$P/include" -I"$P/include/rapids" -I"$P/include/rapids/libcudacxx" \
//     -isystem "$CU/include" st_cuvs_bridge.cpp -o "$OUT/libst_cuvs_bridge.so" \
//     -L"$P/lib" -L"$CU/lib64" -Wl,-rpath,"$P/lib" -Wl,--enable-new-dtags -Wl,--no-undefined \
//     -lcuvs -lrmm -lrapids_logger -lcudart -lpthread
//
//   g++ -O2 -std=c++17 -Wall -I. -isystem "$CU/include" tests/st_cuvs_bridge_selftest.cpp \
//     -o "$OUT/st_cuvs_bridge_selftest" -L"$OUT" -L"$CU/lib64" -Wl,-rpath,"$OUT" \
//     -Wl,--enable-new-dtags -lst_cuvs_bridge -lcudart
//
//   "$OUT/st_cuvs_bridge_selftest" [n_rows = 50000] [dim = 64] [device = 0]
//
// n_rows must be at least 10000, so that each random filter (2 % of the rows) passes far more
// than k rows. The host reference is a plain loop: large tables take minutes.
//
// The first command uses the flags, defines and include order of setup.py's bridge compile, with
// -shared in place of -c; -Wl,--no-undefined makes it the link check of every cuVS symbol the
// bridge needs (including the float16 and int8 build and search overloads). The program prints
// ST_CUVS_BRIDGE_SELFTEST_PASS and returns 0 when every check holds.
//
// dim must be a multiple of 8. The int8 cases need 16-byte rows, dim % 16 == 0: at any other
// dim they are skipped and the program says so.
#include "st_cuvs_bridge.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace {

double now_ms()
{
  return std::chrono::duration<double, std::milli>(
           std::chrono::steady_clock::now().time_since_epoch())
    .count();
}

#define CU(x)                                                                  \
  do {                                                                         \
    cudaError_t e_ = (x);                                                      \
    if (e_ != cudaSuccess) {                                                   \
      std::fprintf(stderr, "CUDA error %s: %s\n", #x, cudaGetErrorString(e_)); \
      return false;                                                            \
    }                                                                          \
  } while (0)

struct device_buffer {
  void* p = nullptr;
  device_buffer() = default;
  device_buffer(const device_buffer&) = delete;
  device_buffer& operator=(const device_buffer&) = delete;
  ~device_buffer()
  {
    if (p != nullptr) { cudaFree(p); }
  }
};

// IEEE binary16 conversions on the host (round to nearest even), so that the float16 cases need
// no CUDA header beyond the runtime and the reference sees exactly the values on the device.
uint16_t float_to_half_bits(float f)
{
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  x &= 0x7fffffffu;
  if (x >= 0x7f800000u) { return uint16_t(sign | 0x7c00u | (x > 0x7f800000u ? 0x200u : 0u)); }
  if (x >= 0x477ff000u) { return uint16_t(sign | 0x7c00u); }  // rounds to infinity
  if (x < 0x33000001u) { return uint16_t(sign); }             // rounds to zero
  if (x < 0x38800000u) {                                      // subnormal half
    const uint32_t shift   = 126u - (x >> 23);
    const uint32_t m       = (x & 0x7fffffu) | 0x800000u;
    uint32_t h             = m >> shift;
    const uint32_t rem     = m & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1u);
    if (rem > halfway || (rem == halfway && (h & 1u))) { h++; }
    return uint16_t(sign | h);
  }
  const uint32_t m   = x & 0x7fffffu;
  uint32_t h         = (((x >> 23) - 112u) << 10) | (m >> 13);
  const uint32_t rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) { h++; }
  return uint16_t(sign | h);
}

float half_bits_to_float(uint16_t h)
{
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t e    = (h >> 10) & 0x1fu;
  uint32_t m          = h & 0x3ffu;
  uint32_t x;
  if (e == 0) {
    if (m == 0) {
      x = sign;
    } else {
      uint32_t s = 0;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        s++;
      }
      x = sign | ((113u - s) << 23) | ((m & 0x3ffu) << 13);
    }
  } else if (e == 31) {
    x = sign | 0x7f800000u | (m << 13);
  } else {
    x = sign | ((e + 112u) << 23) | (m << 13);
  }
  float f;
  std::memcpy(&f, &x, sizeof(f));
  return f;
}

struct config {
  int device        = 0;
  int64_t n         = 50000;
  int64_t dim       = 64;
  int64_t nq        = 32;
  int64_t k         = 10;
  int64_t degree    = 64;
  int64_t inter     = 128;
  int64_t itopk     = 256;
  double pass_rate  = 0.02;
  int64_t n_random  = 4;  // filters 0..3: random at pass_rate
  int64_t f_empty   = 4;  // filter 4: no row passes
  int64_t f_three   = 5;  // filter 5: exactly three rows pass
  int64_t n_filters = 6;
};

const char* metric_name(int metric) { return metric == ST_CUVS_METRIC_L2 ? "l2" : "inner_product"; }
const char* dtype_name(int dtype)
{
  if (dtype == ST_CUVS_DTYPE_INT8) { return "int8"; }
  return dtype == ST_CUVS_DTYPE_FLOAT16 ? "float16" : "float32";
}

// The int8 cases quantize the float data with one fixed scale for rows and queries (round to
// nearest, clamped to [-127, 127]). It only has to give the search integer rows that keep the
// clusters apart; it is not a statement about how a table should be quantized.
constexpr float kInt8Scale = 40.0f;

int8_t quantize_int8(float f)
{
  const float v = std::nearbyint(f * kInt8Scale);
  return int8_t(std::max(-127.0f, std::min(127.0f, v)));
}

// Argument errors must be reported as a code and a message, never by a crash or an exception.
bool check_argument_errors(const config& c)
{
  bool ok = true;
  char err[1024];
  auto expect = [&](const char* what, int rc, bool need_message) {
    const bool good = rc == ST_CUVS_ERR_ARGUMENT && (!need_message || err[0] != '\0');
    std::printf("selftest: %s -> rc %d \"%.200s\" %s\n", what, rc, need_message ? err : "",
                good ? "ok" : "UNEXPECTED");
    if (!good) { ok = false; }
  };

  err[0] = '\0';
  expect("search, args null", st_cuvs_cagra_two_hop_search(nullptr, err, sizeof(err)), true);
  err[0] = '\0';
  expect("build, args null", st_cuvs_cagra_build(nullptr, err, sizeof(err)), true);
  expect("build, args null, err null", st_cuvs_cagra_build(nullptr, nullptr, 0), false);

  // Pointers that are never dereferenced: every case below fails validation first.
  static uint32_t dummy_words[4];
  static const uint32_t* dummy_ptrs[1] = {dummy_words};
  st_cuvs_search_args s{};
  s.device               = c.device;
  s.dtype                = ST_CUVS_DTYPE_FLOAT32;
  s.metric               = ST_CUVS_METRIC_L2;
  s.dataset              = dummy_words;
  s.n_rows               = 1;
  s.dim                  = 4;
  s.graph                = dummy_words;
  s.graph_degree         = 1;
  s.queries              = dummy_words;
  s.n_queries            = 1;
  s.k                    = 1;
  s.query_bitsets        = dummy_ptrs;
  s.neighbors            = dummy_words;
  s.distances            = reinterpret_cast<float*>(dummy_words);
  s.itopk_size           = 64;
  s.search_width         = 1;
  s.max_iterations       = 0;
  s.num_random_samplings = 1;

  st_cuvs_search_args t = s;
  t.reserved            = 1;
  err[0]                = '\0';
  expect("search, reserved = 1", st_cuvs_cagra_two_hop_search(&t, err, sizeof(err)), true);
  t        = s;
  t.dtype  = 7;
  err[0]   = '\0';
  expect("search, unknown dtype", st_cuvs_cagra_two_hop_search(&t, err, sizeof(err)), true);
  t        = s;
  t.metric = 7;
  err[0]   = '\0';
  expect("search, unknown metric", st_cuvs_cagra_two_hop_search(&t, err, sizeof(err)), true);
  t               = s;
  t.query_bitsets = nullptr;
  err[0]          = '\0';
  expect("search, query_bitsets null", st_cuvs_cagra_two_hop_search(&t, err, sizeof(err)), true);
  t        = s;
  t.device = c.device + 1;
  err[0]   = '\0';
  expect("search, device not current", st_cuvs_cagra_two_hop_search(&t, err, sizeof(err)), true);
  // Values that cuVS would narrow to 32 bits.
  t            = s;
  t.itopk_size = int64_t(1) << 31;
  err[0]       = '\0';
  expect("search, itopk_size 2^31", st_cuvs_cagra_two_hop_search(&t, err, sizeof(err)), true);
  t        = s;
  t.n_rows = int64_t(1) << 31;
  err[0]   = '\0';
  expect("search, n_rows 2^31", st_cuvs_cagra_two_hop_search(&t, err, sizeof(err)), true);
  t           = s;
  t.n_queries = int64_t(1) << 16;
  t.k         = int64_t(1) << 16;
  err[0]      = '\0';
  expect("search, n_queries * k 2^32", st_cuvs_cagra_two_hop_search(&t, err, sizeof(err)), true);

  st_cuvs_build_args b{};
  b.device                    = c.device;
  b.dtype                     = ST_CUVS_DTYPE_FLOAT32;
  b.metric                    = ST_CUVS_METRIC_L2;
  b.reserved                  = 1;
  b.dataset                   = dummy_words;
  b.n_rows                    = 2;
  b.dim                       = 4;
  b.graph_degree              = 1;
  b.intermediate_graph_degree = 1;
  b.graph_out                 = dummy_words;
  err[0]                      = '\0';
  expect("build, reserved = 1", st_cuvs_cagra_build(&b, err, sizeof(err)), true);
  b.reserved  = 0;
  b.graph_out = nullptr;
  err[0]      = '\0';
  expect("build, graph_out null", st_cuvs_cagra_build(&b, err, sizeof(err)), true);
  b.graph_out = dummy_words;
  b.n_rows    = int64_t(1) << 31;
  err[0]      = '\0';
  expect("build, n_rows 2^31", st_cuvs_cagra_build(&b, err, sizeof(err)), true);
  return ok;
}

// One element type and one metric: build a graph, then search it with a shared filter, with one
// filter per query, and with the two edge filters (empty, three rows).
bool run_case(const config& c,
              int dtype,
              int metric,
              const std::vector<float>& base_rows,
              const std::vector<float>& base_queries,
              const std::vector<uint32_t>& filters)
{
  const int64_t n = c.n, dim = c.dim, nq = c.nq, k = c.k;
  const int64_t words = (n + 31) / 32;
  const bool is_half  = dtype == ST_CUVS_DTYPE_FLOAT16;
  const bool is_int8  = dtype == ST_CUVS_DTYPE_INT8;
  const bool is_l2    = metric == ST_CUVS_METRIC_L2;
  std::printf("selftest: ---- %s %s\n", dtype_name(dtype), metric_name(metric));

  // `rows` and `queries` hold the values as the device sees them (rounded for float16, the
  // quantized integers for int8), so the host reference is exact for every element type.
  std::vector<float> rows = base_rows, queries = base_queries;
  std::vector<uint16_t> rows_h, queries_h;
  std::vector<int8_t> rows_b, queries_b;
  if (is_int8) {
    rows_b.resize(rows.size());
    queries_b.resize(queries.size());
    int64_t clamped = 0;
    for (size_t i = 0; i < rows.size(); i++) {
      rows_b[i] = quantize_int8(rows[i]);
      rows[i]   = float(rows_b[i]);
      if (rows_b[i] == 127 || rows_b[i] == -127) { clamped++; }
    }
    for (size_t i = 0; i < queries.size(); i++) {
      queries_b[i] = quantize_int8(queries[i]);
      queries[i]   = float(queries_b[i]);
    }
    std::printf("selftest: int8 rows = round(%g * x), %lld of %lld values at +-127\n",
                double(kInt8Scale), (long long)clamped, (long long)rows.size());
  }
  if (is_half) {
    rows_h.resize(rows.size());
    queries_h.resize(queries.size());
    for (size_t i = 0; i < rows.size(); i++) {
      rows_h[i] = float_to_half_bits(rows[i]);
      rows[i]   = half_bits_to_float(rows_h[i]);
    }
    for (size_t i = 0; i < queries.size(); i++) {
      queries_h[i] = float_to_half_bits(queries[i]);
      queries[i]   = half_bits_to_float(queries_h[i]);
    }
  }
  const size_t item        = is_int8 ? sizeof(int8_t) : is_half ? sizeof(uint16_t) : sizeof(float);
  const void* host_rows    = rows.data();
  const void* host_queries = queries.data();
  if (is_half) {
    host_rows    = rows_h.data();
    host_queries = queries_h.data();
  } else if (is_int8) {
    host_rows    = rows_b.data();
    host_queries = queries_b.data();
  }
  const size_t graph_bytes  = size_t(n) * size_t(c.degree) * sizeof(uint32_t);
  const size_t filter_bytes = filters.size() * sizeof(uint32_t);

  device_buffer d_rows, d_q, d_filters, d_ptrs, d_graph, d_ids, d_dist;
  CU(cudaMalloc(&d_rows.p, rows.size() * item));
  CU(cudaMalloc(&d_q.p, queries.size() * item));
  CU(cudaMalloc(&d_filters.p, filter_bytes));
  CU(cudaMalloc(&d_ptrs.p, size_t(nq) * sizeof(void*)));
  CU(cudaMalloc(&d_graph.p, graph_bytes));
  CU(cudaMalloc(&d_ids.p, size_t(nq * k) * sizeof(uint32_t)));
  CU(cudaMalloc(&d_dist.p, size_t(nq * k) * sizeof(float)));
  CU(cudaMemcpy(d_rows.p, host_rows, rows.size() * item, cudaMemcpyHostToDevice));
  CU(cudaMemcpy(d_q.p, host_queries, queries.size() * item, cudaMemcpyHostToDevice));
  CU(cudaMemcpy(d_filters.p, filters.data(), filter_bytes, cudaMemcpyHostToDevice));
  const uint32_t* dev_filters = static_cast<const uint32_t*>(d_filters.p);

  char err[1024];
  bool ok = true;

  st_cuvs_build_args b{};
  b.device                    = c.device;
  b.dtype                     = dtype;
  b.metric                    = metric;
  b.dataset                   = d_rows.p;
  b.n_rows                    = n;
  b.dim                       = dim;
  b.graph_degree              = c.degree;
  b.intermediate_graph_degree = c.inter;
  b.graph_out                 = static_cast<uint32_t*>(d_graph.p);
  double t0                   = now_ms();
  int rc                      = st_cuvs_cagra_build(&b, err, sizeof(err));
  if (rc != ST_CUVS_OK) {
    std::printf("selftest: build failed rc %d: %.900s\n", rc, err);
    return false;
  }
  const double build_ms = now_ms() - t0;
  {
    std::vector<uint32_t> graph(size_t(n) * size_t(c.degree));
    CU(cudaMemcpy(graph.data(), d_graph.p, graph_bytes, cudaMemcpyDeviceToHost));
    int64_t out_of_range = 0, self = 0;
    for (int64_t i = 0; i < n; i++) {
      for (int64_t j = 0; j < c.degree; j++) {
        const uint32_t v = graph[size_t(i * c.degree + j)];
        if (v >= uint64_t(n)) { out_of_range++; }
        if (v == uint64_t(i)) { self++; }
      }
    }
    std::printf(
      "selftest: built in %.1f ms: graph (%lld, %lld), out-of-range %lld, self edges %lld\n",
      build_ms, (long long)n, (long long)c.degree, (long long)out_of_range, (long long)self);
    if (out_of_range != 0) { ok = false; }
  }

  auto passes = [&](int64_t f, int64_t i) {
    return ((filters[size_t(f * words + (i >> 5))] >> (i & 31)) & 1u) != 0;
  };
  // What the bridge returns for a row: squared L2 distance, or the dot product.
  auto score = [&](int64_t q, int64_t i) {
    double s = 0;
    for (int64_t j = 0; j < dim; j++) {
      const double a = queries[size_t(q * dim + j)], r = rows[size_t(i * dim + j)];
      s += is_l2 ? (a - r) * (a - r) : a * r;
    }
    return s;
  };
  // Exact filtered top-k of query q under filter f, as (key, id) with smaller key = better.
  auto exact = [&](int64_t q, int64_t f) {
    std::vector<std::pair<double, uint32_t>> cand;
    for (int64_t i = 0; i < n; i++) {
      if (passes(f, i)) { cand.emplace_back(is_l2 ? score(q, i) : -score(q, i), uint32_t(i)); }
    }
    const size_t kk = std::min<size_t>(size_t(k), cand.size());
    std::partial_sort(cand.begin(), cand.begin() + kk, cand.end());
    cand.resize(kk);
    return cand;
  };

  st_cuvs_search_args s{};
  s.device               = c.device;
  s.dtype                = dtype;
  s.metric               = metric;
  s.dataset              = d_rows.p;
  s.n_rows               = n;
  s.dim                  = dim;
  s.graph                = static_cast<const uint32_t*>(d_graph.p);
  s.graph_degree         = c.degree;
  s.queries              = d_q.p;
  s.n_queries            = nq;
  s.k                    = k;
  s.query_bitsets        = static_cast<const uint32_t* const*>(d_ptrs.p);
  s.neighbors            = static_cast<uint32_t*>(d_ids.p);
  s.distances            = static_cast<float*>(d_dist.p);
  s.itopk_size           = c.itopk;
  s.search_width         = 1;
  s.max_iterations       = 0;
  s.num_random_samplings = 1;

  // int8: the bridge returns the integer sum as float32. Every sum of this program is an
  // integer below 2^24 in magnitude when dim <= 256, which float32 holds exactly, so the
  // tolerance is zero: the returned value must be the exact integer.
  const double dist_tol = is_int8 ? 0.0 : is_half ? 2e-2 : 1e-3;
  std::vector<uint32_t> ids(size_t(nq * k));
  std::vector<float> dist(size_t(nq * k));
  std::vector<int64_t> filter_of(size_t(nq), 0);
  std::vector<const uint32_t*> ptrs(size_t(nq), nullptr);
  const char* mode_names[3] = {"shared", "per-query", "edge"};
  for (int mode = 0; mode < 3; mode++) {
    // shared: every query points at filter 0. per-query: distinct filters by q % n_random.
    // edge: query 0 uses the empty filter and query 1 the three-row filter.
    for (int64_t q = 0; q < nq; q++) {
      int64_t f = mode == 0 ? 0 : q % c.n_random;
      if (mode == 2 && q == 0) { f = c.f_empty; }
      if (mode == 2 && q == 1) { f = c.f_three; }
      filter_of[size_t(q)] = f;
      ptrs[size_t(q)]      = dev_filters + f * words;
    }
    CU(cudaMemcpy(d_ptrs.p, ptrs.data(), size_t(nq) * sizeof(void*), cudaMemcpyHostToDevice));
    for (int rep = 0; rep < 2; rep++) {
      t0 = now_ms();
      rc = st_cuvs_cagra_two_hop_search(&s, err, sizeof(err));
      const double ms = now_ms() - t0;
      if (rc != ST_CUVS_OK) {
        std::printf("selftest: search mode %s failed rc %d: %.900s\n", mode_names[mode], rc, err);
        return false;
      }
      CU(cudaMemcpy(ids.data(), d_ids.p, ids.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CU(cudaMemcpy(dist.data(), d_dist.p, dist.size() * sizeof(float), cudaMemcpyDeviceToHost));

      int64_t bad_filter = 0, dup = 0, unfilled = 0, non_prefix = 0, unordered = 0, bad_dist = 0;
      int64_t hits = 0, truth = 0, edge_errors = 0;
      double max_dist_err = 0;
      for (int64_t q = 0; q < nq; q++) {
        const int64_t f = filter_of[size_t(q)];
        const auto ex   = exact(q, f);
        std::set<uint32_t> want, seen;
        for (const auto& e : ex) { want.insert(e.second); }
        truth += int64_t(want.size());
        bool ended   = false;
        bool have    = false;
        float prev   = 0;
        int64_t fill = 0;
        for (int64_t j = 0; j < k; j++) {
          const uint32_t id = ids[size_t(q * k + j)];
          const float d     = dist[size_t(q * k + j)];
          if (id >= uint64_t(n)) {  // unfilled slot (cuVS writes 0xFFFFFFFF)
            unfilled++;
            ended = true;
            continue;
          }
          fill++;
          if (ended) { non_prefix++; }
          if (!passes(f, id)) { bad_filter++; }
          if (!seen.insert(id).second) { dup++; }
          if (want.count(id) != 0) { hits++; }
          // Best first: squared L2 ascending, dot product descending.
          if (have && (is_l2 ? d < prev : d > prev)) { unordered++; }
          prev = d;
          have = true;
          const double ref = score(q, id);
          const double e   = std::fabs(double(d) - ref) / std::max(1.0, std::fabs(ref));
          max_dist_err     = std::max(max_dist_err, e);
          if (!(e <= dist_tol)) { bad_dist++; }
        }
        if (f == c.f_empty && fill != 0) { edge_errors++; }
        // No lower bound: the search finds its seeds by probing random bitset words, so on a
        // large table a query may find none of three rows. What it returns must pass the filter.
        if (f == c.f_three && fill > 3) { edge_errors++; }
      }
      const double recall = truth != 0 ? double(hits) / double(truth) : 0.0;
      std::printf(
        "selftest: mode %s call %d: %.1f ms, recall@%lld %.4f, failing-filter %lld, "
        "duplicates %lld, unfilled %lld, non-prefix %lld, out-of-order %lld, "
        "distance mismatches %lld (max rel err %.2e), edge errors %lld\n",
        mode_names[mode], rep, ms, (long long)k, recall, (long long)bad_filter, (long long)dup,
        (long long)unfilled, (long long)non_prefix, (long long)unordered, (long long)bad_dist,
        max_dist_err, (long long)edge_errors);
      if (mode == 2) {
        std::printf("selftest:   unfilled slot of the empty filter: id 0x%08x distance %g\n",
                    (unsigned)ids[0], double(dist[0]));
      }
      if (bad_filter != 0 || dup != 0 || non_prefix != 0 || unordered != 0 || bad_dist != 0 ||
          edge_errors != 0 || recall < 0.5) {
        ok = false;
      }
      // Every random filter passes far more than k rows, so nothing may be left unfilled.
      if (mode != 2 && unfilled != 0) { ok = false; }
    }
  }
  std::printf("selftest: %s %s: %s\n", dtype_name(dtype), metric_name(metric),
              ok ? "ok" : "FAILED");
  return ok;
}

}  // namespace

int main(int argc, char** argv)
{
  config c;
  if (argc > 1) { c.n = std::atoll(argv[1]); }
  if (argc > 2) { c.dim = std::atoll(argv[2]); }
  if (argc > 3) { c.device = std::atoi(argv[3]); }
  if (c.n < 10000 || c.n >= (int64_t(1) << 31)) {
    std::fprintf(stderr, "n_rows must be in [10000, 2^31)\n");
    return 2;
  }
  if (c.dim <= 0 || c.dim % 8 != 0) {
    // 16-byte rows for the float types: float32 needs dim % 4 == 0, float16 dim % 8 == 0.
    std::fprintf(stderr, "dim must be a positive multiple of 8\n");
    return 2;
  }
  std::printf("selftest: %s\n", st_cuvs_bridge_info());

  cudaError_t e = cudaSetDevice(c.device);
  if (e == cudaSuccess) { e = cudaFree(nullptr); }  // creates the context
  int current = -1;
  if (e == cudaSuccess) { e = cudaGetDevice(&current); }
  if (e != cudaSuccess || current != c.device) {
    std::fprintf(stderr, "cannot make CUDA device %d current: %s\n", c.device,
                 cudaGetErrorString(e));
    return 2;
  }
  std::printf("selftest: device %d n %lld dim %lld queries %lld k %lld itopk %lld "
              "degrees %lld/%lld pass %.3f\n",
              c.device, (long long)c.n, (long long)c.dim, (long long)c.nq, (long long)c.k,
              (long long)c.itopk, (long long)c.degree, (long long)c.inter, c.pass_rate);

  const int64_t n = c.n, dim = c.dim, nq = c.nq, n_centers = 128;
  std::mt19937_64 rng(20261201);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  std::vector<float> centers(size_t(n_centers * dim)), rows(size_t(n * dim));
  std::vector<float> queries(size_t(nq * dim));
  for (auto& v : centers) { v = 0.5f * gauss(rng); }
  for (int64_t i = 0; i < n; i++) {
    const int64_t ctr = i % n_centers;
    for (int64_t j = 0; j < dim; j++) {
      rows[size_t(i * dim + j)] = centers[size_t(ctr * dim + j)] + 0.5f * gauss(rng);
    }
  }
  for (int64_t i = 0; i < nq; i++) {
    const int64_t ctr = (i * 7) % n_centers;
    for (int64_t j = 0; j < dim; j++) {
      queries[size_t(i * dim + j)] = centers[size_t(ctr * dim + j)] + 0.5f * gauss(rng);
    }
  }
  // Filter f, row i: bit (i & 31) of word f * words + (i >> 5), the layout cuVS reads.
  const int64_t words = (n + 31) / 32;
  std::vector<uint32_t> filters(size_t(c.n_filters * words), 0u);
  for (int64_t f = 0; f < c.n_random; f++) {
    for (int64_t i = 0; i < n; i++) {
      if (uni(rng) < c.pass_rate) { filters[size_t(f * words + (i >> 5))] |= 1u << (i & 31); }
    }
  }
  for (int64_t i : {int64_t(7), n / 2, n - 1}) {
    filters[size_t(c.f_three * words + (i >> 5))] |= 1u << (i & 31);
  }

  bool ok = check_argument_errors(c);
  for (int dtype : {ST_CUVS_DTYPE_FLOAT32, ST_CUVS_DTYPE_FLOAT16, ST_CUVS_DTYPE_INT8}) {
    if (dtype == ST_CUVS_DTYPE_INT8 && c.dim % 16 != 0) {
      std::printf("selftest: ---- int8 SKIPPED: dim %lld is not a multiple of 16\n",
                  (long long)c.dim);
      continue;
    }
    for (int metric : {ST_CUVS_METRIC_L2, ST_CUVS_METRIC_INNER_PRODUCT}) {
      if (!run_case(c, dtype, metric, rows, queries, filters)) { ok = false; }
    }
  }
  std::printf(ok ? "ST_CUVS_BRIDGE_SELFTEST_PASS\n" : "ST_CUVS_BRIDGE_SELFTEST_FAIL\n");
  return ok ? 0 : 1;
}
