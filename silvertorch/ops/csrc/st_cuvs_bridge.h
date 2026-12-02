/* SPDX-License-Identifier: Apache-2.0 */
/* st_cuvs_bridge.h: plain C interface to cuVS CAGRA (PASSING_TWO_HOP search, graph build)
 * for callers that own their device memory. No cuVS, RAFT, RMM, CCCL or torch type appears. */
#ifndef ST_CUVS_BRIDGE_H
#define ST_CUVS_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__)
#define ST_CUVS_API __attribute__((visibility("default")))
#else
#define ST_CUVS_API
#endif

enum { ST_CUVS_OK = 0, ST_CUVS_ERR_ARGUMENT = 1, ST_CUVS_ERR_CUVS = 2,
       ST_CUVS_ERR_MEMORY = 3, ST_CUVS_ERR_UNKNOWN = 4 };
enum { ST_CUVS_METRIC_INNER_PRODUCT = 0, ST_CUVS_METRIC_L2 = 1 };
/* INT8: signed 8-bit rows and queries. Distances are computed on the raw integer values and
 * returned as float32: the squared L2 distance or the dot product, with no scale applied. */
enum { ST_CUVS_DTYPE_FLOAT32 = 0, ST_CUVS_DTYPE_FLOAT16 = 1, ST_CUVS_DTYPE_INT8 = 2 };

typedef struct st_cuvs_search_args {
  int32_t device;        /* CUDA ordinal; the caller has made it current on this thread */
  int32_t dtype;         /* ST_CUVS_DTYPE_*: element type of dataset and queries */
  int32_t metric;        /* ST_CUVS_METRIC_* */
  int32_t reserved;      /* must be 0 (future: bitset layout tag) */
  const void* dataset;   /* device [n_rows, dim], contiguous, dim * itemsize % 16 == 0
                            (float32: dim % 4, float16: dim % 8, int8: dim % 16),
                            pointer 16-byte aligned */
  int64_t n_rows;
  int64_t dim;
  const uint32_t* graph; /* device [n_rows, graph_degree] */
  int64_t graph_degree;
  const void* queries;   /* device [n_queries, dim], element type of the dataset */
  int64_t n_queries;
  int64_t k;
  const uint32_t* const* query_bitsets; /* DEVICE array [n_queries] of device pointers, each to
                                           >= ceil(n_rows / 32) uint32 words, LSB-first */
  uint32_t* neighbors;   /* device [n_queries, k], out */
  float* distances;      /* device [n_queries, k], out */
  int64_t itopk_size;
  int64_t search_width;
  int64_t max_iterations;        /* 0 = chosen by cuVS */
  int64_t num_random_samplings;
} st_cuvs_search_args;

typedef struct st_cuvs_build_args {
  int32_t device;
  int32_t dtype;
  int32_t metric;
  int32_t reserved;      /* must be 0 */
  const void* dataset;   /* device [n_rows, dim], same rules as above */
  int64_t n_rows;
  int64_t dim;
  int64_t graph_degree;
  int64_t intermediate_graph_degree;
  uint32_t* graph_out;   /* device [n_rows, graph_degree], caller-allocated, out */
} st_cuvs_build_args;

/* "cuvs 27.02.00 cccl 3007000 cuda-headers 12080 gcc 13.3.0 c++ 202002". No CUDA call. */
ST_CUVS_API const char* st_cuvs_bridge_info(void);

/* Both functions return ST_CUVS_OK or an error code and never throw. On error a NUL-terminated
 * message is written to err (when err != NULL and err_len > 0). When they return, on success
 * and on failure, all work they queued on the GPU has completed. The caller must have
 * completed all pending writes to the input buffers before the call.
 * Limits, checked before any GPU work (ST_CUVS_ERR_ARGUMENT): n_rows <= 2^31 - 1;
 * n_queries * k < 2^32; itopk_size, search_width, max_iterations and num_random_samplings
 * <= 2^31 - 1. */
ST_CUVS_API int st_cuvs_cagra_two_hop_search(const st_cuvs_search_args* args, char* err, size_t err_len);
ST_CUVS_API int st_cuvs_cagra_build(const st_cuvs_build_args* args, char* err, size_t err_len);

#ifdef __cplusplus
}
#endif
#endif /* ST_CUVS_BRIDGE_H */
