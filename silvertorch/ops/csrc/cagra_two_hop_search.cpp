// SPDX-License-Identifier: Apache-2.0

#include <torch/library.h> // @manual

// Schemas of the optional cuVS extension (silvertorch._C_cuvs). The kernels
// live in cagra_two_hop_search_cuda.cu and exist for CUDA only: a call with
// CPU tensors gets the dispatcher's "Could not run ... 'CPU' backend" error.

namespace st::ops::cagra_two_hop_search {

TORCH_LIBRARY_FRAGMENT(st, m) {
  // cagra_two_hop_search: filtered approximate nearest neighbour search on a
  // CAGRA graph with the cuVS "PASSING_TWO_HOP" walk.
  //
  // The walk only keeps rows that pass the query's filter and reaches them
  // through up to two graph hops, so a narrow filter does not starve the
  // search the way post-filtering does. The algorithm is cuVS MULTI_CTA with
  // one filter bitset per query; both are fixed inside the op.
  //
  // The index is two plain tensors passed on every call: the embedding table
  // and the graph built over it. There is no handle and nothing is copied;
  // cuVS reads the tensors in place for the duration of the call. Mask bit i,
  // graph values and returned indices are all row positions of `embeddings`,
  // so the table, the graph and the masks must share one row order.
  //
  // Args:
  //   embeddings: 2-D float32, float16 or int8 tensor of shape (N, D),
  //     contiguous, on a CUDA device, 1 <= N < 2^31. A row must be a multiple
  //     of 16 bytes (float32: D % 4 == 0, float16: D % 8 == 0, int8:
  //     D % 16 == 0) and the data pointer must be 16-byte aligned; cuVS reads
  //     rows with 16-byte vector loads. Zero-pad with
  //     silvertorch.ops.cagra_utils.pad_rows_for_cagra (zero columns change
  //     neither metric). int8 rows are searched as the integers they hold:
  //     the op knows no scale, divisor or offset (fused_kmean_ann's
  //     divisor_for_int8 and per_embedding_scale have no counterpart here).
  //   graph: 2-D int32 tensor of shape (N, G), contiguous, 1 <= G <= 224.
  //     Row i lists the neighbours of row i as row positions in [0, N). From
  //     cagra_build or any other source. Values are not range-checked here.
  //   queries: 2-D tensor of shape (B, D), contiguous, same dtype as
  //     embeddings: an int8 table takes int8 queries, quantized by the caller
  //     the way the rows were (float queries are rejected, not cast).
  //     B == 0 returns empty (0, k) outputs. Two limits come from
  //     32-bit positions inside cuVS: B * k < 2^32, and
  //     max(search_width, ceil(itopk_size / 32)) * min(B, 65535) <= 2^27.
  //   k: int. Results per query,
  //     1 <= k <= 32 * max(search_width, ceil(itopk_size / 32)).
  //   metric: "inner_product" or "l2". Must be the metric the graph was built
  //     for.
  //   filtering_bitset: 2-D int32 tensor of shape (M, W32), contiguous,
  //     W32 >= ceil(N / 32), in the cuVS layout: row i passes when bit
  //     (i & 31) of word (i >> 5) is set, words read as uint32. This is NOT
  //     the int64 MSB-first filtering_bit_mask of the Bloom ops and of
  //     fused_kmean_ann; convert one with filtering_bit_mask_to_bitset. An
  //     all-ones row means "no filter".
  //   filtering_bit_index: optional 1-D int64 tensor of shape (B) with values
  //     in [0, M). Query b uses bitset row filtering_bit_index[b]. Without it
  //     M must equal B. A mask shared by the batch is M = 1 with zeros here.
  //   itopk_size: int (default 64, the cuVS default; not a recall claim).
  //     Number of intermediate results kept during the search; the main
  //     accuracy/speed knob.
  //   search_width: int (default 1). With this algorithm it is only a lower
  //     bound on the number of search thread blocks per query,
  //     max(search_width, ceil(itopk_size / 32)); it has no effect below
  //     ceil(itopk_size / 32).
  //   max_iterations: int (default 0 = chosen by cuVS).
  //   num_random_samplings: int (default 1). Rounds of random seed selection.
  //   invalid_index_value: int (default -1). Fill for unfilled index slots;
  //     must fit in int32.
  //
  // Returns:
  //   A tuple of two tensors of shape (B, k), in the order of fused_kmean_ann:
  //     scores: float32 for every embedding dtype. "inner_product": dot
  //       products, descending. "l2": squared L2 distances, ascending.
  //       Unfilled slots hold -FLT_MAX (inner product) or +FLT_MAX (l2).
  //       For int8 rows the scores are in raw integer units (the dot product
  //       or squared distance of the int8 values, as float32): to get scores
  //       of the unquantized vectors, re-rank the returned rows on a
  //       full-precision table (silvertorch.ops.cagra_utils.rerank_candidates)
  //       or divide by the caller's scales.
  //     indices: int32 row positions, best first, no duplicates. When fewer
  //       than k rows are found the filled slots form a prefix and the rest
  //       hold invalid_index_value.
  //   The search is approximate and its results vary slightly from run to
  //   run. The cuVS work has completed when the op returns; the fill of
  //   unfilled slots is ordinary torch work on the current stream.
  //
  // Example:
  //   graph = st.cagra_build(embeddings, "inner_product")     # (N, 64) int32
  //   bitset, pass_counts = st.filtering_bit_mask_to_bitset(mask, N)
  //   # one mask row shared by every query of the batch
  //   index = zeros(B, dtype=int64)
  //   scores, indices = st.cagra_two_hop_search(
  //       embeddings, graph, queries, 10, "inner_product", bitset, index,
  //       itopk_size=256)
  //   # scores.shape == indices.shape == (B, 10)
  m.def(
      "cagra_two_hop_search("
      "Tensor embeddings, "
      "Tensor graph, "
      "Tensor queries, "
      "int k, "
      "str metric, "
      "Tensor filtering_bitset, "
      "Tensor? filtering_bit_index=None, "
      "int itopk_size=64, "
      "int search_width=1, "
      "int max_iterations=0, "
      "int num_random_samplings=1, "
      "int invalid_index_value=-1"
      ") -> (Tensor, Tensor)");

  // cagra_build: build the CAGRA graph that cagra_two_hop_search walks.
  //
  // Only the graph is returned; the table stays the caller's tensor. cuVS
  // holds its own copy of the graph during the build, outside torch's
  // allocator, so call torch.cuda.empty_cache() first when memory is tight.
  // Construction parameters beyond the two degrees are cuVS defaults.
  //
  // Args:
  //   embeddings: as for cagra_two_hop_search (float32, float16 or int8,
  //     (N, D), contiguous, CUDA, 16-byte rows, 16-byte aligned pointer),
  //     N >= 2. For int8 rows the graph is built on the integer values.
  //     Rows must be in the order of the masks that will filter the search.
  //   metric: "inner_product" or "l2".
  //   graph_degree: int (default 64), in [1, 224]. Width of the result.
  //   intermediate_graph_degree: int (default 128). Degree of the kNN graph
  //     that is pruned to graph_degree;
  //     graph_degree <= intermediate_graph_degree <= N - 1.
  //
  // Returns:
  //   graph: int32 tensor of shape (N, graph_degree) on the device of
  //     embeddings, values in [0, N).
  m.def(
      "cagra_build("
      "Tensor embeddings, "
      "str metric, "
      "int graph_degree=64, "
      "int intermediate_graph_degree=128"
      ") -> Tensor");
}

} // namespace st::ops::cagra_two_hop_search

// Python entry point of the optional extension, so `import silvertorch._C_cuvs`
// works after a build with SILVERTORCH_WITH_CUVS=1. The ops register through
// the static initializers above and in cagra_two_hop_search_cuda.cu; the
// module body is intentionally empty.
#ifdef TORCH_EXTENSION_NAME
#include <torch/extension.h> // @manual
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  (void)m;
}
#endif
