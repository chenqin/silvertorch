# SPDX-License-Identifier: Apache-2.0

# pyre-unsafe

"""Benchmark: Bloom filter masks into the cuVS CAGRA two-hop search and into the IVF scan.

One process, both engines as torch ops, one JSON line per record. Run it as a script; pytest does
not collect it.

    python silvertorch/ops/csrc/tests/cagra_two_hop_bench.py            # synthetic default
    python silvertorch/ops/csrc/tests/cagra_two_hop_bench.py --data DIR --filter-set NAME
        --graph-raw FILE --graph-offset BYTES --graph-degree G --bloom-period P
        --nlist 8192 --nprobe 512 --rescore-slack 1.0 --ids-to-host --reps 3

FILE holds the graph as a little-endian uint32 (N, G) array in dataset row order, and BYTES is
where that array starts in FILE: 0 for a file that holds nothing else, the position of the array
for a file with a header (a serialized cuVS index, for example). A wrong offset or degree is
caught only when it gives a value outside [0, N). P must be the period of the filters (see
"Masks" below).

Dataset directory (--data DIR --filter-set NAME). All files are little-endian and headerless:
  DIR/manifest                 text, one "key value" pair per line, "#" starts a comment line:
                               "rows N", "dimensions D" and optionally "metric l2" (also
                               "sqeuclidean") or "metric inner_product" (also "ip"); l2 when absent
  DIR/vectors.f32              float32 (N, D), the rows
  DIR/filters/NAME/queries.f32       float32 (Q, D)
  DIR/filters/NAME/filters.u32       uint32 (F, ceil(N / 32)): F filters in the cuVS bitset layout,
                                     row i passes when bit i % 32 of word i // 32 is set
                                     (LSB-first; not SilverTorch's int64 MSB-first layout)
  DIR/filters/NAME/query_filter.u32  uint32 (Q,): the filter of each query, an index in [0, F)
  DIR/filters/NAME/truth-k<K>.i64    optional. int64 (Q, K): the exact top K of each query under
                                     its own filter by the manifest metric, as dataset row ids,
                                     best first, padded with -1
  DIR/filters/NAME/truth-k<K>-b<B>.i64  optional. The same with every query of a batch of B
                                     consecutive queries under the filter of the batch's first query

Row orders. The scan needs the rows sorted by IVF list ("cluster" order). --cagra-order says which
order the CAGRA table, its graph and its masks use, and that order is also the id space every
result is judged in:
  cluster   (default for synthetic data) both engines read one mask tensor and return one id
            space. A --graph-raw graph is relabelled into cluster order.
  original  (default with --data) the dataset's own row order, which is the order a --graph-raw
            graph was built in. Each engine then gets masks in its own order (with Bloom masks:
            one Bloom index per order, the same parsed plans for both), and the scan maps its
            positions back to dataset rows inside its timed call. With --engines cagra no IVF is
            built at all.
The order can matter for the graph search: the synthetic default (cluster order, filters that
select whole lists) is the slow layout described in the README, with far longer calls at
itopk_size >= 512.

Setup.
  1. Rows and queries: cagra_utils.make_clustered_data (generated on the CPU, so the data does not
     depend on the GPU and the generation leaves cuBLAS untouched), or vectors.f32 and queries.f32
     of a dataset directory (manifest, vectors.f32, filters/<NAME>/{queries.f32, filters.u32,
     query_filter.u32}).
  2. IVF: k-means in torch (--nlist lists, 12 iterations on at most 2,000,000 sampled rows), rows
     sorted by list. --ivf-cache PATH loads centroids and permutation from PATH when it exists
     and writes them there otherwise, so that several processes scan the very same lists. The
     file records the seed, the sizes and a checksum of sampled rows; a file that was written
     for other rows, another seed or another --nlist stops the run. Load only files you trust.
  3. Tables. inner_product: one table, shared by both engines when they use the same row order,
     zero-padded to the next width fused_kmean_ann supports. l2: the scan gets [x, -|x|^2] rows
     against [2q, 1] queries; CAGRA gets pad_rows_for_cagra(x).
     --dtype int8: the rows are quantized by cagra_utils.quantize_to_int8 with one global scale
     (127 / max|x|, or --int8-scale): a stated choice of this script, not the quantizer of any
     system. CAGRA gets them zero-padded to a multiple of 16 columns, the scan to its next
     width. The queries are int8 as well (both engines take queries in the table's type): with
     their own scale under inner_product, with the scale of the rows under l2. The scan scores
     int8 rows by dot product only, also when the metric of the run is
     l2: then CAGRA walks by squared L2 of the int8 rows, the scan ranks by their dot product,
     and probe, re-rank and truth are by L2. On rows of one norm the two rankings agree up to
     the quantization. The scan's scores are exact int32 sums; with --scan-divisor D they are
     float16 (sum / D): 11 significant bits, so near-equal rows tie, and torch.topk over them
     takes a different time than over int32.
  4. Graph: cagra_build over the CAGRA table (degree --graph-degree, intermediate degree twice
     that), or over the float rows (--graph-rows float16 / float32) and by --graph-metric, or
     --graph-raw (relabelled when --cagra-order is cluster). A graph is only neighbour ids, so
     one built on float rows can be searched with an int8 table of the same rows.
  5. Masks.
     synthetic: feature 1 is the row's IVF list modulo --labels (a cluster-correlated label),
       feature 2 a uniform bucket in 0..99. Query i uses, by i % 4:
         0  1:<label of the query's list>                      about 1 / labels of the rows
         1  2:<bucket>                                         about 1e-2
         2  1:<label> AND (2:<b> OR ... ten buckets)           about 0.1 / labels
         3  1:<label> AND 2:<bucket>                           about 0.01 / labels
       With the defaults no filter falls below 1e-4; --labels 256 moves pattern 3 there.
     real: the filter of each query from filters.u32. With --bloom-period P the Bloom feature is
       (original row id) % P and a query is the OR list of the residues set in the first P bits
       of its filter (exact when the filters have period P; the "masks" record reports the
       difference to the shipped bitsets).
     --mask-source bloom builds a Bloom index (k 4, hash_k 7, b_multiplier 32) and searches it in
     the timed region; --mask-source bitset packs the exact filters MSB-first once and reports
     the Bloom stage as not measured.
     Mask rows per call: one per query (--mask-sharing per-query), one for the whole batch
     (shared: the mask of the batch's first query), or --mask-rows-per-call M: every batch / M
     consecutive queries share the mask of the first of them.
  6. Truth: exact filtered top-k (cagra_utils.exact_filtered_topk on the float32 rows) under the
     very mask the engines received, once, untimed.
     Reference truth (dataset directories only): the exact answers under the exact filters,
     from the filter set's truth-k<K'>.i64 (one mask per query) or truth-k<K'>-b<batch>.i64
     (shared) when such a file exists and results are judged in dataset row ids; otherwise
     computed here when the masks come from a Bloom index. When the run uses the other metric
     than the manifest, the file is still read: recall_exact_filter is then the recall against
     the answers by the manifest metric, and no warning is given for an overlap below 1.
     Results get a second recall against it (recall_exact_filter: a result that passes a Bloom
     mask but fails the exact filter is a miss), and the "truth" record says how far the two
     truths agree. For exact masks that overlap should be 1; a lower value is logged as a
     warning, because the truth file then does not belong to these rows, filters or metric.
     Masks are unpacked for judging in pieces of at most EVAL_MASK_BYTES, so the memory of the
     evaluation does not grow with --batch.

Timed stages, each bracketed by torch.cuda.synchronize():
  bloom_ms    bloom_index_search_batch(..., return_bool_mask=False)
  convert_ms  filtering_bit_mask_to_bitset
  cagra_ms    cagra_two_hop_search
  scan_ms     centroid probe, fused_kmean_ann on int64 masks, top-k; with --rescore-slack S the
              top k * (1 + S) candidates are re-ranked by exact float32 scores; with
              --cagra-order original the positions are mapped to dataset rows
  rerank_ms   only with --rerank-candidates C > k: cagra_utils.rerank_candidates on the float
              rows (--rerank-dtype) in the judged row order, the same call and the same table
              for both engines
With --ids-to-host the search stage of both engines also copies the result ids to the host, as
callers that consume ids on the CPU do.

Two-stage runs (--rerank-candidates C1 C2 ...): every itopk / nprobe variant runs once per C.
CAGRA is called with k = C; the scan keeps its top C by scan score and maps them to judged ids
inside scan_ms. For C > k the candidates stay on the device, the re-rank stage follows as its
own timed stage and the host copy of --ids-to-host moves to its end; C = k runs without it.
The result records then carry "candidates", recall_before_rerank (the first k candidates in the
engine's own order), candidate_recall (share of the exact answers among the C candidates),
recall (after the re-rank), qps_search, qps_rerank and qps_search_and_rerank. The per-bucket
latency stays the search stage alone. --rescore-slack is the older, scan-only inline re-score
and cannot be combined with it. The candidate count is a parameter of the run, not a
recommendation.

Protocol, per engine and per variant (itopk for cagra, nprobe for the scan): the first call is
reported as first_call_ms and excluded; then one quality pass and --reps timed passes over every
call (a call is one batch of --batch queries; queries after the last full batch are not used).
Unless --no-warm, one 1024 x 1024 torch.matmul runs before the first timed pass. The cuVS search
makes a small device allocation per call whose cost depends on whether some other small CUDA block
is alive in the process, which cuBLAS provides. Under --no-warm this script keeps cuBLAS untouched
until the CAGRA variants have been timed (k-means without matmul, CAGRA before truth and before
the scan), and every result records what it knows:
  warmup_matmul   the explicit warm-up ran
  cublas_warm     a torch matmul ran on the device before the timed passes of this line
  small_alloc_us  measured round trip of a 64 KiB cudaMalloc + cudaFree right before them
                  (null when libcudart cannot be reached); cagra_build may initialise cuBLAS
                  inside cuVS, which only this number shows

Records (field "record"):
  setup    sizes and build times
  masks    pass rates, the conversion op's pass counts against unpacked masks, and for Bloom
           masks the false-positive and false-negative rows against the exact filters; with two
           row orders also the rows on which the two orders' masks disagree (must be 0)
  truth    how the exact answers were obtained and, with a reference truth, their overlap
  result   one per engine variant: configuration, <stage>_ms (median), <stage>_ms_p99,
           <stage>_ms_mean and <stage>_ms_per_call (median of each call over the passes),
           qps_search (queries over the search stage) and qps_end_to_end (queries over all timed
           stages of the engine), recall (mean) and recall_min over queries with a non-empty
           exact top k, failing_results (ids whose mask bit is 0; must be 0), duplicate_ids,
           short_results, empty_truth, convert_share = convert_ms / (bloom_ms + cagra_ms),
           torch_peak_allocated_mib, device_free_drop_mib, rmm_pool ("none": this script
           installs no RMM pool; not observed), and "buckets": the same
           recall and the search latency per pass-rate bucket (< 1e-4, < 1e-3, < 1e-2, rest).
           A bucket's latency comes from batches that hold only queries of that bucket (repeated
           to a full batch), timed with the same number of repetitions.
  skipped  a variant that cannot run (k above the itopk bound)
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import silvertorch.ops._load_ops  # noqa: F401  registers torch.ops.st.*
import torch
from silvertorch.ops import cagra_utils
from silvertorch.ops._load_cuvs_ops import HAS_CUVS, LOAD_ERROR

SCAN_WIDTHS = (64, 96, 128, 192, 256, 384, 512, 768, 1024, 1280)
BLOOM_K, BLOOM_HASH_K, BLOOM_B_MULTIPLIER, BLOOM_MAX_SUB_QUERIES = 4, 7, 32.0, 5
BUCKET_EDGES = (1e-4, 1e-3, 1e-2)
BUCKET_NAMES = ("<1e-4", "<1e-3", "<1e-2", ">=1e-2")
KMEANS_ITERS, KMEANS_SAMPLE = 12, 2_000_000
SCAN_OUT_BYTES = (
    12e9  # cap on scores + indices of one fused_kmean_ann call; larger calls are split
)
EVAL_MASK_BYTES = (
    1 << 30
)  # bool (queries, N) masks unpacked at once while results are judged
IVF_CHECK_ROWS = (
    4096  # rows sampled for the checksum that ties an --ivf-cache file to its data
)
DTYPES = {"float32": torch.float32, "float16": torch.float16, "int8": torch.int8}
INVALID = -1
VIOLATION_KEYS = ("failing", "duplicates", "out_of_range", "non_prefix")


def log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


class Emitter:
    def __init__(self, path: Optional[str]) -> None:
        self.file = open(path, "a") if path else None
        self.common: Dict[str, Any] = {}

    def __call__(self, row: Dict[str, Any]) -> None:
        line = json.dumps({**self.common, **row})
        if self.file is not None:
            self.file.write(line + "\n")
            self.file.flush()
        else:
            print(line, flush=True)


def timed_ms(device: torch.device, fn: Callable[[], Any]) -> Tuple[Any, float]:
    torch.cuda.synchronize(device)
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize(device)
    return out, (time.perf_counter() - t) * 1e3


def median_p99(values: List[float]) -> Tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    s = sorted(values)
    return round(statistics.median(s), 4), round(
        s[min(len(s) - 1, int(0.99 * len(s)))], 4
    )


def mib(n_bytes: int) -> int:
    return int(n_bytes) >> 20


# ------------------------------------------------------------------------------- process state
def _loaded_cudart() -> Optional[str]:
    """Path of the libcudart this process has already mapped (never loads another one)."""
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                path = line.rstrip("\n").rsplit(" ", 1)[-1]
                if os.path.basename(path).startswith("libcudart.so"):
                    return path
    except OSError:
        pass
    return None


def small_alloc_us(device: torch.device) -> Optional[float]:
    """Median microseconds of a 64 KiB cudaMalloc + cudaFree: what RMM's plain CUDA resource pays
    per small allocation in the current state of the process."""
    try:
        path = _loaded_cudart()
        if path is None:
            return None
        rt = ctypes.CDLL(path)
        rt.cudaMalloc.restype = ctypes.c_int
        rt.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        rt.cudaFree.restype = ctypes.c_int
        rt.cudaFree.argtypes = [ctypes.c_void_p]
        torch.cuda.synchronize(device)
        times = []
        with torch.cuda.device(device):
            for _ in range(30):
                p = ctypes.c_void_p()
                t = time.perf_counter()
                if rt.cudaMalloc(ctypes.byref(p), 1 << 16) != 0:
                    return None
                if rt.cudaFree(p) != 0:
                    return None
                times.append(time.perf_counter() - t)
        return round(statistics.median(times) * 1e6, 1)
    except Exception:  # a diagnostic only: never fail the benchmark over it
        return None


# ----------------------------------------------------------------------------------------- IVF
def nearest_centroid(
    x: torch.Tensor, c: torch.Tensor, use_matmul: bool
) -> torch.Tensor:
    """Index of the L2-nearest row of c for every row of x. use_matmul=False goes through
    torch.cdist's direct kernel, which is slower but does not initialise cuBLAS."""
    out = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    cn = (c * c).sum(1)
    chunk = max(1, min(1 << 18, (1 << 28) // c.shape[0]))
    for s in range(0, x.shape[0], chunk):
        xs = x[s : s + chunk]
        if use_matmul:
            d = cn[None, :] - 2 * (xs @ c.T)
        else:
            d = torch.cdist(xs, c, compute_mode="donot_use_mm_for_euclid_dist")
        out[s : s + chunk] = d.argmin(1)
    return out


def kmeans(x: torch.Tensor, nlist: int, seed: int, use_matmul: bool) -> torch.Tensor:
    g = torch.Generator(device=x.device)
    g.manual_seed(seed)
    n = x.shape[0]
    sample = (
        x
        if n <= KMEANS_SAMPLE
        else x[torch.randperm(n, device=x.device, generator=g)[:KMEANS_SAMPLE]]
    )
    c = sample[
        torch.randperm(sample.shape[0], device=x.device, generator=g)[:nlist]
    ].clone()
    for _ in range(KMEANS_ITERS):
        a = nearest_centroid(sample, c, use_matmul)
        sums = torch.zeros_like(c).index_add_(0, a, sample)
        cnt = torch.bincount(a, minlength=nlist).to(c.dtype)
        c = torch.where((cnt == 0)[:, None], c, sums / cnt.clamp(min=1)[:, None])
    return c


@dataclass
class Ivf:
    centroids: torch.Tensor  # float32 (nlist, d)
    centroid_sq_norms: torch.Tensor  # float32 (nlist,)
    perm: torch.Tensor  # int64 (N,): cluster-order position -> original row
    sizes: torch.Tensor  # int64 (nlist,)
    offsets: torch.Tensor  # int64 (nlist + 1,)
    largest_cumsum: torch.Tensor  # int64 (nlist,): rows in the j + 1 largest lists

    def max_width(self, nprobe: int) -> int:
        """Upper bound on the scan's output width for nprobe probed lists."""
        return int(self.largest_cumsum[min(nprobe, self.sizes.numel()) - 1].item())


def build_ivf(x: torch.Tensor, nlist: int, seed: int, use_matmul: bool) -> Ivf:
    centroids = kmeans(x, nlist, seed, use_matmul)
    a = nearest_centroid(x, centroids, use_matmul)
    perm = torch.argsort(a, stable=True)
    sizes = torch.bincount(a, minlength=nlist).to(torch.int64)
    offsets = torch.cat(
        [torch.zeros(1, dtype=torch.int64, device=x.device), sizes.cumsum(0)]
    )
    return Ivf(
        centroids,
        (centroids * centroids).sum(1),
        perm,
        sizes,
        offsets,
        sizes.sort(descending=True).values.cumsum(0),
    )


def rows_checksum(x: torch.Tensor) -> str:
    """sha256 over IVF_CHECK_ROWS evenly spaced rows of x (their float32 bytes, read on the host)."""
    n = x.shape[0]
    m = min(n, IVF_CHECK_ROWS)
    picks = (torch.arange(m, dtype=torch.int64) * (n - 1) // max(m - 1, 1)).to(x.device)
    sample = x[picks].to(torch.float32).cpu().contiguous()
    return hashlib.sha256(
        bytes(sample.view(torch.uint8).flatten().tolist())
    ).hexdigest()


def load_or_build_ivf(
    x: torch.Tensor, nlist: int, seed: int, use_matmul: bool, cache: Optional[str]
) -> Tuple[Ivf, str]:
    """build_ivf, or the centroids and permutation of a cache file: a dict with "centroids"
    float32 (nlist, d), "perm" int64 (N,) and "sizes" int64 (nlist,), plus what ties the file to
    a run: "seed", "rows", "dim", "nlist" and "rows_sha256" (rows_checksum of the rows).
    """
    n, dim = x.shape
    if cache and os.path.exists(cache):
        bad = SystemExit(
            f"cagra_two_hop_bench: {cache} does not hold an IVF of {nlist} lists over "
            f"{n} x {dim} rows; remove it or pass another --ivf-cache"
        )
        # weights_only: the file holds tensors and plain values, and nothing else is unpickled.
        d = torch.load(cache, map_location="cpu", weights_only=True)
        if not isinstance(d, dict) or any(
            key not in d for key in ("centroids", "perm", "sizes")
        ):
            raise bad
        centroids, perm, sizes = (
            d[key].to(x.device) for key in ("centroids", "perm", "sizes")
        )
        if (
            tuple(centroids.shape) != (nlist, dim)
            or tuple(perm.shape) != (n,)
            or tuple(sizes.shape) != (nlist,)
            or int(sizes.sum().item()) != n
        ):
            raise bad
        if "rows_sha256" in d:
            written = {
                key: d.get(key)
                for key in ("seed", "rows", "dim", "nlist", "rows_sha256")
            }
            wanted = {
                "seed": seed,
                "rows": n,
                "dim": dim,
                "nlist": nlist,
                "rows_sha256": rows_checksum(x),
            }
            if written != wanted:
                differ = ", ".join(key for key in wanted if written[key] != wanted[key])
                raise SystemExit(
                    f"cagra_two_hop_bench: {cache} was written for another run (different: "
                    f"{differ}); remove it or pass another --ivf-cache"
                )
            how = f"loaded from {cache} (seed {seed}, rows checked)"
        else:
            # A file without the record (written by another program): only the shapes are known.
            how = f"loaded from {cache} (no seed or row checksum in the file: not checked against the rows)"
            log(
                f"IVF: {cache} carries no seed or row checksum; its lists are used as they are"
            )
        sizes = sizes.to(torch.int64)
        offsets = torch.cat(
            [torch.zeros(1, dtype=torch.int64, device=x.device), sizes.cumsum(0)]
        )
        centroids = centroids.to(torch.float32)
        return (
            Ivf(
                centroids,
                (centroids * centroids).sum(1),
                perm.to(torch.int64),
                sizes,
                offsets,
                sizes.sort(descending=True).values.cumsum(0),
            ),
            how,
        )
    ivf = build_ivf(x, nlist, seed, use_matmul)
    if cache:
        # Written beside the target and renamed, so that no other process reads half a file.
        partial = f"{cache}.{os.getpid()}.tmp"
        torch.save(
            {
                "centroids": ivf.centroids.cpu(),
                "perm": ivf.perm.cpu(),
                "sizes": ivf.sizes.cpu(),
                "seed": seed,
                "rows": n,
                "dim": dim,
                "nlist": nlist,
                "rows_sha256": rows_checksum(x),
            },
            partial,
        )
        os.replace(partial, cache)
        return ivf, f"built in process, written to {cache}"
    return ivf, "built in process"


# -------------------------------------------------------------------------------------- tables
def scan_width(dim: int) -> Optional[int]:
    for w in SCAN_WIDTHS:
        if w >= dim:
            return w
    return None


def zero_padded(x: torch.Tensor, width: int, dtype: torch.dtype) -> torch.Tensor:
    if width == x.shape[1] and x.dtype == dtype:
        return x
    t = torch.zeros((x.shape[0], width), dtype=dtype, device=x.device)
    t[:, : x.shape[1]] = x
    return t


def sq_norms(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    step = 1 << 20
    for s in range(0, x.shape[0], step):
        out[s : s + step] = (x[s : s + step] * x[s : s + step]).sum(1)
    return out


def l2_scan_rows(x: torch.Tensor, width: int, dtype: torch.dtype) -> torch.Tensor:
    """[x, -|x|^2, 0...]: against [2q, 1, 0...] the dot product is |q|^2 minus the squared L2."""
    d = x.shape[1]
    t = torch.zeros((x.shape[0], width), dtype=dtype, device=x.device)
    t[:, :d] = x
    t[:, d] = -sq_norms(x)
    return t


def l2_scan_queries(q: torch.Tensor, width: int, dtype: torch.dtype) -> torch.Tensor:
    d = q.shape[1]
    t = torch.zeros((q.shape[0], width), dtype=torch.float32, device=q.device)
    t[:, :d] = 2 * q
    t[:, d] = 1
    return t.to(dtype)


# ----------------------------------------------------------------------------------- real data
def read_manifest(directory: str) -> Dict[str, List[List[str]]]:
    fields: Dict[str, List[List[str]]] = {}
    with open(os.path.join(directory, "manifest")) as f:
        for line in f:
            parts = line.split()
            if parts and not parts[0].startswith("#"):
                fields.setdefault(parts[0], []).append(parts[1:])
    return fields


class RealData:
    """A dataset directory in the layout of the module docstring. numpy is needed only here."""

    def __init__(
        self, directory: str, filter_set: str, rows_limit: Optional[int] = None
    ) -> None:
        import numpy as np

        self.np = np
        self.directory = directory
        man = read_manifest(directory)
        sizes = []
        for key in ("rows", "dimensions"):
            values = man.get(key, [[]])[0]
            if not values or not values[0].isdigit() or int(values[0]) < 1:
                raise SystemExit(
                    f"cagra_two_hop_bench: {os.path.join(directory, 'manifest')} needs a "
                    f'line "{key} <positive integer>"'
                )
            sizes.append(int(values[0]))
        self.rows, self.dims = sizes
        file_words = (self.rows + 31) // 32
        # rows_limit: the table is the first rows of vectors.f32 and of every filter.
        self.limited = rows_limit is not None and rows_limit < self.rows
        if self.limited:
            self.rows = rows_limit
        values = man.get("metric", [[]])[0]
        self.metric = values[0] if values else "l2"
        self.filter_dir = fdir = os.path.join(directory, "filters", filter_set)
        if not os.path.isdir(fdir):
            raise SystemExit(
                f"cagra_two_hop_bench: no filter set {filter_set!r} (looked in {fdir})"
            )
        self.queries = np.fromfile(
            os.path.join(fdir, "queries.f32"), dtype="<f4"
        ).reshape(-1, self.dims)
        self.query_filter = np.fromfile(
            os.path.join(fdir, "query_filter.u32"), dtype="<u4"
        ).astype(np.int64)
        self.words = (self.rows + 31) // 32
        path = os.path.join(fdir, "filters.u32")
        size = os.path.getsize(path)
        if size == 0 or size % (4 * file_words):
            raise SystemExit(
                f"cagra_two_hop_bench: {path}: {size} bytes is not a multiple of {file_words} "
                f"uint32 words"
            )
        self.filters = np.memmap(
            path, dtype="<i4", mode="r", shape=(size // (4 * file_words), file_words)
        )
        if len(self.query_filter) != len(self.queries):
            raise SystemExit(
                f"cagra_two_hop_bench: {len(self.queries)} queries but {len(self.query_filter)} "
                f"query_filter entries"
            )
        if len(self.query_filter) and int(self.query_filter.max()) >= len(self.filters):
            raise SystemExit(
                "cagra_two_hop_bench: query_filter refers past the last filter"
            )

    def load_vectors(self, device: torch.device) -> torch.Tensor:
        np = self.np
        vec = np.memmap(
            os.path.join(self.directory, "vectors.f32"),
            dtype="<f4",
            mode="r",
            shape=(self.rows, self.dims),
        )
        x = torch.empty((self.rows, self.dims), dtype=torch.float32, device=device)
        step = 1 << 22
        for s in range(0, self.rows, step):
            x[s : s + step] = torch.from_numpy(np.array(vec[s : s + step])).to(device)
        return x

    def truth(self, k: int, tag: str) -> Tuple[Optional[Any], Optional[str]]:
        """Exact answers shipped with the filter set: truth-k<K'><tag>.i64 with the smallest
        K' >= k, as (int64 (queries, k) dataset row ids padded with -1, file name), or (None, None).
        tag: "" (each query under its own filter) or "-b<batch>" (every query of a batch under
        the filter of the batch's first query)."""
        np, fdir = self.np, self.filter_dir
        if self.limited:  # the files hold answers over all the rows
            return None, None
        best = None
        for name in os.listdir(fdir):
            if name.startswith("truth-k") and name.endswith(tag + ".i64"):
                body = name[len("truth-k") : len(name) - len(tag + ".i64")]
                if (
                    body.isdigit()
                    and int(body) >= k
                    and (best is None or int(body) < best)
                ):
                    best = int(body)
        if best is None:
            return None, None
        name = f"truth-k{best}{tag}.i64"
        t = np.fromfile(os.path.join(fdir, name), dtype="<i8")
        if t.size != len(self.queries) * best:
            raise SystemExit(
                f"cagra_two_hop_bench: {name}: {t.size} values for {len(self.queries)} queries "
                f"x {best}"
            )
        return np.ascontiguousarray(t.reshape(-1, best)[:, :k]), name

    def filter_words(
        self, f: int, device: torch.device, n_words: Optional[int] = None
    ) -> torch.Tensor:
        """int32 (1, n_words): the first words of filter f, cuVS layout, original row order."""
        w = self.np.array(self.filters[f][: n_words if n_words else self.words])
        return torch.from_numpy(w).to(device)[None, :]


def load_raw_graph(
    path: str,
    offset: int,
    n: int,
    degree: int,
    perm: Optional[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Raw little-endian uint32 (n, degree) in original row order -> int32 graph, as stored
    (perm None) or relabelled into the order perm[new] = old: graph_new = inv_perm[graph_old[perm]].
    """
    import numpy as np

    need = offset + n * degree * 4
    if os.path.getsize(path) < need:
        raise SystemExit(
            f"cagra_two_hop_bench: {path} has {os.path.getsize(path)} bytes; a ({n}, {degree}) "
            f"uint32 graph at offset {offset} needs {need}"
        )
    raw = np.memmap(path, dtype="<i4", mode="r", offset=offset, shape=(n, degree))
    old = torch.empty((n, degree), dtype=torch.int32, device=device)
    step = 1 << 22
    for s in range(0, n, step):
        old[s : s + step] = torch.from_numpy(np.array(raw[s : s + step])).to(device)
    lo, hi = int(old.min().item()), int(old.max().item())
    if lo < 0 or hi >= n:
        raise SystemExit(
            f"cagra_two_hop_bench: {path}: graph values span [{lo}, {hi}], outside [0, {n}); "
            f"check --graph-offset and --graph-degree"
        )
    if perm is None:
        return old
    inv_perm = torch.empty(n, dtype=torch.int32, device=device)
    inv_perm[perm] = torch.arange(n, dtype=torch.int32, device=device)
    new = torch.empty_like(old)
    step = 1 << 20
    for s in range(0, n, step):
        new[s : s + step] = inv_perm[old[perm[s : s + step]].long()]
    return new


# --------------------------------------------------------------------------------------- masks
class SyntheticFilters:
    """Two single-valued features per row and one filter expression per query (module docstring).
    The features are defined on the rows in cluster order; "original" order is the same rows
    moved back to where they came from."""

    def __init__(
        self,
        ivf: Ivf,
        n_labels: int,
        query_list: torch.Tensor,
        seed: int,
        device: torch.device,
    ) -> None:
        nlist = ivf.sizes.numel()
        self.perm = ivf.perm
        self._inv_perm: Optional[torch.Tensor] = None
        list_of_row = torch.repeat_interleave(
            torch.arange(nlist, device=device), ivf.sizes
        )
        self.label = list_of_row % n_labels
        g = torch.Generator()
        g.manual_seed(seed + 1)
        n = self.label.shape[0]
        self.bucket = torch.randint(0, 100, (n,), generator=g).to(device)
        nq = query_list.shape[0]
        buckets = torch.randint(0, 100, (nq,), generator=g).tolist()
        labels = (query_list % n_labels).tolist()
        self.specs = [(i % 4, int(labels[i]), int(buckets[i])) for i in range(nq)]

    def _ordered(self, values: torch.Tensor, order: str) -> torch.Tensor:
        """A per-row tensor in cluster order -> the given order."""
        if order == "cluster":
            return values
        if self._inv_perm is None:
            self._inv_perm = torch.empty_like(self.perm)
            self._inv_perm[self.perm] = torch.arange(
                self.perm.shape[0], device=self.perm.device
            )
        return values[self._inv_perm]

    def features(
        self, order: str = "cluster"
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n, device = self.label.shape[0], self.label.device
        feature_ids = torch.tensor([1, 2], dtype=torch.int32, device=device)
        feature_offsets = torch.arange(2 * n + 1, dtype=torch.int64, device=device)
        feature_values = (
            torch.stack(
                [self._ordered(self.label, order), self._ordered(self.bucket, order)], 1
            )
            .reshape(-1)
            .contiguous()
        )
        return feature_ids, feature_offsets, feature_values

    def expression(self, spec: int) -> str:
        kind, label, bucket = self.specs[spec]
        if kind == 0:
            return f"1:{label}"
        if kind == 1:
            return f"2:{bucket}"
        if kind == 2:
            return (
                f"1:{label} AND ("
                + " OR ".join(f"2:{(bucket + j) % 100}" for j in range(10))
                + ")"
            )
        return f"1:{label} AND 2:{bucket}"

    def exact(self, spec: int, order: str = "cluster") -> torch.Tensor:
        kind, label, bucket = self.specs[spec]
        if kind == 0:
            bits = self.label == label
        elif kind == 1:
            bits = self.bucket == bucket
        elif kind == 2:
            bits = (self.label == label) & (((self.bucket - bucket) % 100) < 10)
        else:
            bits = (self.label == label) & (self.bucket == bucket)
        return self._ordered(bits, order)


class RealFilters:
    """Filters of a dataset directory in the dataset's own row order ("original") or gathered
    into cluster order; a specification is a filter id."""

    def __init__(
        self,
        data: RealData,
        perm: Optional[torch.Tensor],
        period: Optional[int],
        device: torch.device,
    ) -> None:
        self.data, self.perm, self.period, self.device = data, perm, period, device

    def features(
        self, order: str = "cluster"
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = self.data.rows
        feature_ids = torch.tensor([1], dtype=torch.int32, device=self.device)
        feature_offsets = torch.arange(n + 1, dtype=torch.int64, device=self.device)
        row_ids = (
            self.perm
            if order == "cluster"
            else torch.arange(n, dtype=torch.int64, device=self.device)
        )
        return feature_ids, feature_offsets, (row_ids % self.period).contiguous()

    def expression(self, spec: int) -> str:
        p = self.period
        words = self.data.filter_words(spec, self.device, (p + 31) // 32)
        seeds = cagra_utils.unpack_bitset(words, p)[0].nonzero().flatten().tolist()
        # An empty expression means "match all" to the parser; an empty filter is a value no row has.
        return " OR ".join(f"1:{int(s)}" for s in seeds) if seeds else "1:-7"

    def exact(self, spec: int, order: str = "cluster") -> torch.Tensor:
        bits = cagra_utils.unpack_bitset(
            self.data.filter_words(spec, self.device), self.data.rows
        )[0]
        return bits[self.perm] if order == "cluster" else bits


class MaskSource:
    """Turns mask specifications into SilverTorch int64 mask rows (MSB-first) over the rows in one
    order, either through the Bloom index of that order (the timed stage) or from exact filters
    packed once. What prepare() returns does not depend on the order."""

    def __init__(
        self,
        filters: Any,
        n_rows: int,
        bloom: Optional[Tuple[torch.Tensor, torch.Tensor]],
        order: str = "cluster",
    ) -> None:
        self.filters, self.n_rows, self.bloom, self.order = (
            filters,
            n_rows,
            bloom,
            order,
        )
        self.measured_bloom = bloom is not None
        self._packed: Dict[int, torch.Tensor] = {}

    def prepare(self, specs: List[int]) -> Any:
        """Everything that happens before the timed region: parsed plans, or the specification list."""
        if self.bloom is None:
            return list(specs)
        exprs = [self.filters.expression(s) for s in specs]
        _, tensors = torch.ops.st.parse_expression_query_batch(
            exprs,
            torch.ones(1, dtype=torch.long),
            BLOOM_HASH_K,
            True,
            BLOOM_MAX_SUB_QUERIES,
        )
        return tensors[0], tensors[1]

    def masks(self, prepared: Any) -> torch.Tensor:
        """int64 (M, W), one row per prepared specification."""
        if self.bloom is not None:
            return torch.ops.st.bloom_index_search_batch(
                self.bloom[0],
                self.bloom[1],
                prepared[0],
                prepared[1],
                BLOOM_K,
                BLOOM_HASH_K,
                False,
            )
        rows = []
        for s in prepared:
            if s not in self._packed:
                self._packed[s] = cagra_utils.pack_filtering_bit_mask(
                    self.filters.exact(s, self.order)[None, :]
                )
            rows.append(self._packed[s])
        return rows[0] if len(rows) == 1 else torch.cat(rows).contiguous()


# ------------------------------------------------------------------------------------- batches
@dataclass
class Batch:
    q_exact: torch.Tensor  # float32 (B, d): centroid probe and exact search
    q_cagra: Optional[torch.Tensor]  # (B, cagra width), table dtype
    q_scan: Optional[torch.Tensor]  # (B, scan width), table dtype
    specs: List[int]  # M mask specifications
    index: Optional[
        torch.Tensor
    ]  # int64 (B,) into the M rows; None when row b belongs to query b
    prepared: Any


@dataclass
class Bench:
    args: argparse.Namespace
    device: torch.device
    emit: Emitter
    n: int
    metric: str
    rows_exact: (
        torch.Tensor
    )  # float32 (N, d), in base_order: cluster order when an IVF exists
    ivf: Optional[Ivf]
    cagra_table: Optional[torch.Tensor]
    graph: Optional[torch.Tensor]
    scan_table: Optional[torch.Tensor]
    queries_exact: torch.Tensor
    queries_cagra: Optional[torch.Tensor]
    queries_scan: Optional[torch.Tensor]
    filters: Any
    sources: Dict[str, MaskSource]  # row order -> masks in that order
    order: str  # order of the CAGRA table and of the ids every result is judged in
    base_order: str  # order of rows_exact
    spec_of_query: List[int]
    batches: List[Batch]
    truth: List[
        Optional[torch.Tensor]
    ]  # per call: exact top-k as judged ids, int64 (B, k)
    bucket_of_query: List[int]
    bucket_batches: List[List[Batch]]
    matmul_ran: bool  # a torch matmul has run on the device in this process
    reference: Optional[torch.Tensor] = (
        None  # int64 (queries, k): exact answers under the exact filters
    )
    reference_source: Optional[str] = None
    reference_same_metric: bool = (
        True  # the reference truth is by the metric of the run
    )
    rerank_table: Optional[torch.Tensor] = (
        None  # float (N, d) in the judged order: the table of the re-rank step
    )

    @property
    def source(self) -> MaskSource:
        """Masks in the order the results are judged in (the CAGRA engine's masks)."""
        return self.sources[self.order]

    @property
    def scan_source(self) -> MaskSource:
        return self.sources["cluster"]

    def to_judged(self, positions: torch.Tensor, order: str) -> torch.Tensor:
        """Row positions in the given order -> judged ids; negative values pass through."""
        if order == self.order:
            return positions
        # The only mixed case: positions in cluster order, judged ids in original order.
        return torch.where(
            positions >= 0, self.ivf.perm[positions.clamp(min=0)], positions
        )


def make_batch(b: Bench, qids: List[int], dedupe: bool, group: int = 1) -> Batch:
    """dedupe: one mask row per distinct specification. Otherwise one row per group of `group`
    consecutive queries (the specification of the group's first query), without an index when
    every query has its own row."""
    specs = [b.spec_of_query[q] for q in qids]
    index = None
    if dedupe:
        uniq = sorted(set(specs))
        pos = {s: i for i, s in enumerate(uniq)}
        index = torch.tensor(
            [pos[s] for s in specs], dtype=torch.int64, device=b.device
        )
        specs = uniq
    elif group > 1:
        index = (
            torch.arange(len(qids), dtype=torch.int64, device=b.device) // group
        ).contiguous()
        specs = specs[::group]
    sel = torch.tensor(qids, dtype=torch.int64, device=b.device)
    return Batch(
        q_exact=b.queries_exact[sel].contiguous(),
        q_cagra=None if b.queries_cagra is None else b.queries_cagra[sel].contiguous(),
        q_scan=None if b.queries_scan is None else b.queries_scan[sel].contiguous(),
        specs=specs,
        index=index,
        prepared=b.source.prepare(specs),
    )


def bucket_of(rate: float) -> int:
    return sum(1 for edge in BUCKET_EDGES if rate >= edge)


# ------------------------------------------------------------------------------------- engines
def cagra_search(
    b: Bench, batch: Batch, bitset: torch.Tensor, itopk: int, k: Optional[int] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.st.cagra_two_hop_search(
        b.cagra_table,
        b.graph,
        batch.q_cagra,
        b.args.k if k is None else k,
        b.metric,
        bitset,
        filtering_bit_index=batch.index,
        itopk_size=itopk,
        invalid_index_value=INVALID,
    )


def scan_sub_batch(b: Bench, nprobe: int) -> int:
    """Queries per fused_kmean_ann call: the op's output offsets (row x width) must stay below 2^31."""
    wmax = max(1, b.ivf.max_width(nprobe))
    # int8 rows are scored in int32, or in float16 with a divisor; float rows in their own dtype.
    if b.scan_table.dtype == torch.int8:
        esize = 4 if b.args.scan_divisor is None else 2
    else:
        esize = b.scan_table.element_size()
    return max(
        1,
        min(
            b.args.batch,
            int(SCAN_OUT_BYTES // (wmax * (esize + 4))),
            (2**31 - 1) // wmax,
        ),
    )


def _host(b: Bench, ids: torch.Tensor) -> torch.Tensor:
    """The end of a timed search call: with --ids-to-host the ids are copied to the host."""
    return ids.cpu() if b.args.ids_to_host else ids


def _scan_once(
    b: Bench,
    q_exact: torch.Tensor,
    q_scan: torch.Tensor,
    masks: torch.Tensor,
    index: Optional[torch.Tensor],
    nprobe: int,
    ncand: Optional[int] = None,
) -> torch.Tensor:
    """int64 judged ids, best first, INVALID where the scan found nothing: (B, k), or with
    ncand the (B, ncand) candidates by scan score for a separate re-rank step."""
    ivf, k, slack = b.ivf, b.args.k, b.args.rescore_slack
    if ncand is not None:
        k, slack = ncand, None
    dots = q_exact @ ivf.centroids.T
    if b.metric == "l2":
        probe = (
            (ivf.centroid_sq_norms[None, :] - 2 * dots)
            .topk(nprobe, dim=1, largest=False)
            .indices
        )
    else:
        probe = dots.topk(nprobe, dim=1).indices
    cluster_ids = probe.contiguous()
    cluster_length = ivf.sizes[cluster_ids].contiguous()
    width = int(cluster_length.sum(1).max().item())
    if width == 0:  # every probed list is empty
        return torch.full(
            (q_exact.shape[0], k), INVALID, dtype=torch.int64, device=b.device
        )
    scores, indices = torch.ops.st.fused_kmean_ann(
        ivf.offsets,
        cluster_ids,
        cluster_length,
        b.scan_table,
        q_scan,
        width,
        masks,
        INVALID,
        -1 if b.args.scan_divisor is None else b.args.scan_divisor,
        index,
        None,
    )
    kc = min(k if slack is None else int(k * (1 + slack)), scores.shape[1])
    top = scores.topk(kc, dim=1)
    cand = indices.gather(1, top.indices).long()
    # Holes (rows that fail the mask, padding) carry the invalid index and the dtype minimum.
    lowest = (
        torch.finfo(scores.dtype).min
        if scores.is_floating_point()
        else torch.iinfo(scores.dtype).min
    )
    valid = (cand >= 0) & (top.values > lowest)
    if slack is not None:
        # Re-rank the candidates by exact float32 scores of the unpadded rows.
        rows = b.rows_exact[cand.clamp(min=0)]
        if b.metric == "l2":
            exact = -((rows - q_exact[:, None, :]) ** 2).sum(-1)
        else:
            exact = (rows * q_exact[:, None, :]).sum(-1)
        exact[~valid] = float("-inf")
        order = exact.topk(min(k, kc), dim=1).indices
        cand, valid = cand.gather(1, order), valid.gather(1, order)
    else:
        cand, valid = cand[:, :k], valid[:, :k]
    out = torch.where(valid, cand, torch.full_like(cand, INVALID))
    if out.shape[1] < k:
        out = torch.cat(
            [out, out.new_full((out.shape[0], k - out.shape[1]), INVALID)], 1
        )
    return b.to_judged(out, "cluster")


def scan_search(
    b: Bench,
    batch: Batch,
    masks: torch.Tensor,
    nprobe: int,
    sub: int,
    ncand: Optional[int] = None,
) -> torch.Tensor:
    """int64 (B, k) judged ids, best first, INVALID where the scan found nothing. With ncand:
    the (B, ncand) candidates of a later re-rank step, left on the device."""
    n_queries = batch.q_exact.shape[0]
    if ncand is not None:
        outs = []
        for s in range(0, n_queries, sub):
            e = min(s + sub, n_queries)
            if batch.index is None:
                m, ix = masks[s:e], None
            elif sub >= n_queries:
                m, ix = masks, batch.index
            else:
                u, inv = torch.unique(batch.index[s:e], return_inverse=True)
                m, ix = masks[u].contiguous(), inv.contiguous()
            outs.append(
                _scan_once(
                    b, batch.q_exact[s:e], batch.q_scan[s:e], m, ix, nprobe, ncand
                )
            )
        return outs[0] if len(outs) == 1 else torch.cat(outs)
    if sub >= n_queries:
        return _host(
            b, _scan_once(b, batch.q_exact, batch.q_scan, masks, batch.index, nprobe)
        )
    outs = []
    for s in range(0, n_queries, sub):
        e = min(s + sub, n_queries)
        if batch.index is None:
            m, ix = masks[s:e], None
        else:  # the scan takes at most as many mask rows as queries
            u, inv = torch.unique(batch.index[s:e], return_inverse=True)
            m, ix = masks[u].contiguous(), inv.contiguous()
        outs.append(_scan_once(b, batch.q_exact[s:e], batch.q_scan[s:e], m, ix, nprobe))
    return _host(b, torch.cat(outs))


def _state_fields(b: Bench) -> Dict[str, Any]:
    return {"cublas_warm": b.matmul_ran, "small_alloc_us": small_alloc_us(b.device)}


def _free_bytes(b: Bench) -> int:
    return int(torch.cuda.mem_get_info(b.device)[0])


def _timing_fields(
    b: Bench, lat: Dict[str, List[float]], search: str
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    calls = len(b.batches)
    for stage, values in lat.items():
        out[f"{stage}_ms"], out[f"{stage}_ms_p99"] = median_p99(values)
        # Calls differ (plan lengths, masks): the mean, and the median of each call over the passes.
        out[f"{stage}_ms_mean"] = round(statistics.fmean(values), 4) if values else None
        out[f"{stage}_ms_per_call"] = (
            [round(statistics.median(values[c::calls]), 4) for c in range(calls)]
            if values
            else None
        )
    n_queries = len(lat[search]) * b.args.batch
    out["qps_search"] = round(n_queries / (sum(lat[search]) / 1e3), 1)
    if lat.get("rerank"):
        out["qps_rerank"] = round(n_queries / (sum(lat["rerank"]) / 1e3), 1)
        out["qps_search_and_rerank"] = round(
            n_queries / ((sum(lat[search]) + sum(lat["rerank"])) / 1e3), 1
        )
    out["qps_end_to_end"] = round(
        n_queries / (sum(sum(v) for v in lat.values()) / 1e3), 1
    )
    out["end_to_end_stages"] = [stage for stage, values in lat.items() if values]
    return out


def rerank(b: Bench, batch: Batch, candidates: torch.Tensor) -> torch.Tensor:
    """The re-rank step of both engines: int64 (B, k) judged ids by exact float32 scores of the
    re-rank table, from (B, C) candidate ids in the judged order."""
    return cagra_utils.rerank_candidates(
        b.rerank_table, batch.q_exact, candidates, b.args.k, b.metric, INVALID
    )[1]


def run_cagra(b: Bench, itopk: int, ncand: Optional[int] = None) -> Dict[str, Any]:
    """First call, quality pass, timed passes and per-bucket timing of one itopk variant. Quality
    fields are filled in later by evaluate(), so that nothing but the engine runs before the timing.
    ncand: the search returns that many candidates; above k they go through the re-rank step.
    """
    dev, n, reps = b.device, b.n, b.args.reps
    k = b.args.k
    kk = k if ncand is None else ncand
    two_stage = kk > k
    convert = torch.ops.st.filtering_bit_mask_to_bitset
    torch.cuda.reset_peak_memory_stats(dev)
    free_start = _free_bytes(b)

    def search(batch: Batch, bitset: torch.Tensor) -> torch.Tensor:
        # Followed by the re-rank step, the candidates stay on the device.
        out = cagra_search(b, batch, bitset, itopk, kk)[1]
        return out if two_stage else _host(b, out)

    first = b.batches[0]
    bitset, _ = convert(b.source.masks(first.prepared), n)
    _, first_ms = timed_ms(dev, lambda: search(first, bitset))
    free_low = _free_bytes(b)

    ids, before, cands = [], [], []
    for batch in b.batches:
        bitset, _ = convert(b.source.masks(batch.prepared), n)
        got = cagra_search(b, batch, bitset, itopk, kk)[1].long()
        if ncand is not None:
            before.append(got[:, :k].contiguous())
            cands.append(got)
        ids.append(rerank(b, batch, got) if two_stage else got)

    state = _state_fields(b)
    lat: Dict[str, List[float]] = {"bloom": [], "convert": [], "cagra": []}
    if two_stage:
        lat["rerank"] = []
    for _ in range(reps):
        for batch in b.batches:
            if b.source.measured_bloom:
                masks, t = timed_ms(dev, lambda: b.source.masks(batch.prepared))
                lat["bloom"].append(t)
            else:
                masks = b.source.masks(batch.prepared)
            (bitset, _), t = timed_ms(dev, lambda: convert(masks, n))
            lat["convert"].append(t)
            got, t = timed_ms(dev, lambda: search(batch, bitset))
            lat["cagra"].append(t)
            if two_stage:
                _, t = timed_ms(dev, lambda: _host(b, rerank(b, batch, got)))
                lat["rerank"].append(t)
    free_low = min(free_low, _free_bytes(b))
    peak = torch.cuda.max_memory_allocated(dev)

    bucket_lat: List[List[float]] = []
    for batches in b.bucket_batches:
        values: List[float] = []
        for batch in batches:
            bitset, _ = convert(b.source.masks(batch.prepared), n)
            for _ in range(reps):
                values.append(timed_ms(dev, lambda: search(batch, bitset))[1])
        bucket_lat.append(values)

    row = {
        "record": "result",
        "engine": "cagra",
        "itopk": itopk,
        "search_width": 1,
        **_candidate_fields(b, ncand),
        "first_call_ms": round(first_ms, 3),
        **state,
        **_timing_fields(b, lat, "cagra"),
    }
    share = None
    if lat["bloom"]:
        share = round(row["convert_ms"] / (row["bloom_ms"] + row["cagra_ms"]), 6)
    row.update(
        {
            "convert_share": share,
            "convert_over_cagra": round(row["convert_ms"] / row["cagra_ms"], 6),
            "torch_peak_allocated_mib": mib(peak),
            "device_free_drop_mib": mib(max(0, free_start - free_low)),
            "_stage": "cagra",
            "_ids": ids,
            "_before": before,
            "_cands": cands,
            "_bucket_lat": bucket_lat,
        }
    )
    return row


def _candidate_fields(b: Bench, ncand: Optional[int]) -> Dict[str, Any]:
    if ncand is None:
        return {}
    return {
        "candidates": ncand,
        "rerank": ncand > b.args.k,
        "rerank_table": (
            f"{str(b.rerank_table.dtype).replace('torch.', '')} {list(b.rerank_table.shape)}"
            if ncand > b.args.k
            else None
        ),
    }


def run_scan(b: Bench, nprobe: int, ncand: Optional[int] = None) -> Dict[str, Any]:
    """ncand: the scan keeps its top ncand rows as candidates (dataset or cluster positions
    mapped to judged ids); above k they go through the re-rank step."""
    dev, reps = b.device, b.args.reps
    k = b.args.k
    two_stage = ncand is not None and ncand > k
    sub = scan_sub_batch(b, nprobe)
    torch.cuda.reset_peak_memory_stats(dev)
    free_start = _free_bytes(b)

    def search(batch: Batch, masks: torch.Tensor) -> torch.Tensor:
        if ncand is None:
            return scan_search(b, batch, masks, nprobe, sub)
        out = scan_search(b, batch, masks, nprobe, sub, ncand)
        # Followed by the re-rank step, the candidates stay on the device.
        return out if two_stage else _host(b, out)

    source = b.scan_source
    first = b.batches[0]
    masks = source.masks(first.prepared)
    _, first_ms = timed_ms(dev, lambda: search(first, masks))
    b.matmul_ran = True  # the centroid probe
    free_low = _free_bytes(b)

    ids, before, cands = [], [], []
    for batch in b.batches:
        masks = source.masks(batch.prepared)
        if ncand is None:
            ids.append(scan_search(b, batch, masks, nprobe, sub).to(dev))
            continue
        got = scan_search(b, batch, masks, nprobe, sub, ncand)
        before.append(got[:, :k].contiguous())
        cands.append(got)
        ids.append(rerank(b, batch, got) if two_stage else before[-1])

    state = _state_fields(b)
    lat: Dict[str, List[float]] = {"bloom": [], "scan": []}
    if two_stage:
        lat["rerank"] = []
    for _ in range(reps):
        for batch in b.batches:
            if source.measured_bloom:
                masks, t = timed_ms(dev, lambda: source.masks(batch.prepared))
                lat["bloom"].append(t)
            else:
                masks = source.masks(batch.prepared)
            got, t = timed_ms(dev, lambda: search(batch, masks))
            lat["scan"].append(t)
            if two_stage:
                _, t = timed_ms(dev, lambda: _host(b, rerank(b, batch, got)))
                lat["rerank"].append(t)
    free_low = min(free_low, _free_bytes(b))
    peak = torch.cuda.max_memory_allocated(dev)

    bucket_lat: List[List[float]] = []
    for batches in b.bucket_batches:
        values: List[float] = []
        for batch in batches:
            masks = source.masks(batch.prepared)
            for _ in range(reps):
                values.append(timed_ms(dev, lambda: search(batch, masks))[1])
        bucket_lat.append(values)

    row = {
        "record": "result",
        "engine": "scan",
        "nprobe": nprobe,
        "scan_sub_batch": sub,
        "rescore_slack": b.args.rescore_slack,
        "scan_scores": (
            (
                "int32 dot products of the int8 rows (no divisor)"
                if b.args.scan_divisor is None
                else f"float16: int8 dot products / {b.args.scan_divisor}"
            )
            if b.scan_table.dtype == torch.int8
            else str(b.scan_table.dtype).replace("torch.", "")
        ),
        "scan_divisor": b.args.scan_divisor,
        **_candidate_fields(b, ncand),
        "first_call_ms": round(first_ms, 3),
        **state,
        **_timing_fields(b, lat, "scan"),
    }
    row.update(
        {
            "torch_peak_allocated_mib": mib(peak),
            "device_free_drop_mib": mib(max(0, free_start - free_low)),
            "_stage": "scan",
            "_ids": ids,
            "_before": before,
            "_cands": cands,
            "_bucket_lat": bucket_lat,
        }
    )
    return row


# ---------------------------------------------------------------------------------- evaluation
def eval_ranges(b: Bench, batch: Batch) -> List[Tuple[int, int]]:
    """Query ranges [s, e) of a call whose unpacked bool (e - s, N) masks stay within
    EVAL_MASK_BYTES; the whole call when it has one shared mask row."""
    n_queries = batch.q_exact.shape[0]
    if batch.index is not None and len(batch.specs) == 1:
        return [(0, n_queries)]
    step = max(1, EVAL_MASK_BYTES // max(1, b.n))
    return [(s, min(s + step, n_queries)) for s in range(0, n_queries, step)]


def received_passes(
    b: Bench, masks: torch.Tensor, batch: Batch, s: int, e: int
) -> torch.Tensor:
    """masks: the int64 (M, W) rows the engines received for this call. Returns them unpacked
    for the queries [s, e): bool (N,) when the call has one shared row, else (e - s, N).
    """
    if batch.index is None:
        rows = masks[s:e]
    elif masks.shape[0] == 1:
        return cagra_utils.unpack_filtering_bit_mask(masks, b.n)[0]
    else:
        rows = masks[batch.index[s:e]]
    return cagra_utils.unpack_filtering_bit_mask(rows.contiguous(), b.n)


def exact_filter_passes(
    b: Bench, batch: Batch, order: str, s: int, e: int
) -> torch.Tensor:
    """The exact filters behind the masks of the queries [s, e) of this call, in the shapes of
    received_passes."""
    if batch.index is None:
        specs = batch.specs[s:e]
    elif len(batch.specs) == 1:
        return b.filters.exact(batch.specs[0], order)
    else:
        specs = [batch.specs[m] for m in batch.index[s:e].tolist()]
    exact: Dict[int, torch.Tensor] = {}
    for spec in specs:
        if spec not in exact:
            exact[spec] = b.filters.exact(spec, order)
    return torch.stack([exact[spec] for spec in specs])


def found(truth: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """int64 (Q,): exact answers of each query that occur among its ids (any number of ids per
    query; a repeated id counts once)."""
    out = torch.zeros(truth.shape[0], dtype=torch.int64, device=truth.device)
    for s in range(0, truth.shape[0], 64):
        e = s + 64
        out[s:e] = (
            ((truth[s:e, :, None] == ids[s:e, None, :]).any(2) & (truth[s:e] >= 0))
            .sum(1)
            .long()
        )
    return out


def hits(ids: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """int64 (Q,): results of each query that are in its exact answers."""
    hit = torch.zeros_like(ids, dtype=torch.bool)
    for s in range(0, ids.shape[0], 64):
        e = s + 64
        hit[s:e] = (
            (ids[s:e, :, None] == truth[s:e, None, :]) & (truth[s:e, None, :] >= 0)
        ).any(2)
    hit &= ids >= 0
    return hit.sum(1)


def ensure_truth(b: Bench) -> None:
    """Exact answers of every call under the masks the engines received (as judged ids), and
    the reference truth under the exact filters when the run has one. Once, untimed."""
    if b.truth[0] is not None:
        return
    k, t0 = b.args.k, time.time()
    for c, batch in enumerate(b.batches):
        masks = b.sources[b.base_order].masks(batch.prepared)
        parts = []
        for s, e in eval_ranges(b, batch):
            p = received_passes(b, masks, batch, s, e)
            _, truth = cagra_utils.exact_filtered_topk(
                b.rows_exact, batch.q_exact[s:e], k, b.metric, p
            )
            parts.append(b.to_judged(truth.long(), b.base_order))
            del p
        b.truth[c] = torch.cat(parts)
        del masks
    b.matmul_ran = True  # exact search may use matmul; treated as such
    torch.cuda.synchronize(b.device)
    row: Dict[str, Any] = {
        "record": "truth",
        "truth": "exact_filtered_topk (float64) under the masks the "
        "engines received",
        "truth_s": round(time.time() - t0, 1),
    }
    if b.reference_source == "computed":
        t0, parts = time.time(), []
        for batch in b.batches:
            for s, e in eval_ranges(b, batch):
                p = exact_filter_passes(b, batch, b.base_order, s, e)
                _, ref = cagra_utils.exact_filtered_topk(
                    b.rows_exact, batch.q_exact[s:e], k, b.metric, p
                )
                parts.append(b.to_judged(ref.long(), b.base_order))
                del p
        b.reference = torch.cat(parts)
        b.reference_source = "exact_filtered_topk (float64) under the exact filters"
        torch.cuda.synchronize(b.device)
        row["reference_s"] = round(time.time() - t0, 1)
    if b.reference is not None:
        truth = torch.cat(b.truth)
        n_ref = (b.reference >= 0).sum(1)
        n_truth = (truth >= 0).sum(1)
        use = n_ref > 0
        overlap = hits(truth, b.reference)[use].double() / n_ref[use].double()
        row.update(
            {
                "reference": b.reference_source,
                # Mean share of the reference answers that are also answers under the received masks.
                "reference_overlap": (
                    round(float(overlap.mean()), 6) if bool(use.any()) else None
                ),
                "reference_overlap_min": (
                    round(float(overlap.min()), 6) if bool(use.any()) else None
                ),
                "queries_with_different_answer_count": int((n_ref != n_truth).sum()),
                "reference_empty": int((~use).sum()),
            }
        )
        if (
            b.reference_same_metric
            and not b.source.measured_bloom
            and row["reference_overlap"] not in (None, 1.0)
        ):
            log(
                f"WARNING: the masks are the exact filters, but the reference truth ({b.reference_source}) "
                f"agrees with the computed truth on only {row['reference_overlap']} of its answers: it does "
                f"not belong to these rows, filters or metric, and recall_exact_filter is not meaningful"
            )
    b.emit(row)


def evaluate(b: Bench, pending: List[Dict[str, Any]]) -> None:
    """Judges the quality-pass ids of the pending rows against exact search under the masks the
    engines received, and emits the rows."""
    if not pending:
        return
    ensure_truth(b)
    bloom = b.source.measured_bloom
    violations = [{key: 0 for key in VIOLATION_KEYS} for _ in pending]
    failing_exact: List[List[torch.Tensor]] = [[] for _ in pending]
    for c, batch in enumerate(b.batches):
        masks = b.source.masks(batch.prepared)
        for s, e in eval_ranges(b, batch):
            p = received_passes(b, masks, batch, s, e)
            # With Bloom masks and a reference truth: which results fail the exact filter.
            pe = (
                exact_filter_passes(b, batch, b.order, s, e)
                if bloom and b.reference is not None
                else None
            )
            for row, v, fe in zip(pending, violations, failing_exact):
                ids = row["_ids"][c][s:e]
                got = cagra_utils.count_violations(ids, p, INVALID)
                for key in VIOLATION_KEYS:
                    v[key] += int(got[key])
                if pe is not None:
                    pos = ids.clamp(0, b.n - 1)
                    ok = pe[pos] if pe.dim() == 1 else pe.gather(1, pos)
                    fe.append(((ids >= 0) & (ids < b.n) & ~ok).sum(1))
            del p, pe
        del masks
    truth = torch.cat([t for t in b.truth if t is not None])
    truth_count = (truth >= 0).sum(1)
    scored = (truth_count > 0).cpu()
    buckets = torch.tensor(b.bucket_of_query)
    for row, v, fe in zip(pending, violations, failing_exact):
        ids = torch.cat(row.pop("_ids"))
        per_query = (
            hits(ids, truth).double() / truth_count.clamp(min=1).double()
        ).cpu()
        returned = (ids >= 0).sum(1)
        stage = row.pop("_stage")
        bucket_lat = row.pop("_bucket_lat")
        before, cands = row.pop("_before", []), row.pop("_cands", [])
        if cands and bool(scored.any()):
            # Two-stage rows: the first k candidates in the engine's own order, and how many of
            # the exact answers are among all the candidates (the ceiling of the re-rank step).
            use = scored.to(truth.device)
            share = (
                found(truth, torch.cat(cands)).double() / truth_count.clamp(min=1)
            )[use]
            row.update(
                {
                    "recall_before_rerank": round(
                        float(cagra_utils.recall(torch.cat(before), truth)), 6
                    ),
                    "candidate_recall": round(float(share.mean()), 6),
                    "candidate_recall_min": round(float(share.min()), 6),
                }
            )
        row.update(
            {
                "recall": (
                    round(float(cagra_utils.recall(ids, truth)), 6)
                    if bool(scored.any())
                    else None
                ),
                "recall_min": (
                    round(float(per_query[scored].min()), 6)
                    if bool(scored.any())
                    else None
                ),
                "failing_results": v["failing"],
                "duplicate_ids": v["duplicates"],
                "out_of_range_ids": v["out_of_range"],
                "non_prefix_rows": v["non_prefix"],
                "short_results": int((returned < truth_count).sum()),
                "empty_truth": int((~scored).sum()),
            }
        )
        if b.reference is not None:
            ref_count = (b.reference >= 0).sum(1)
            ref_scored = (ref_count > 0).cpu()
            ref_recall = (
                hits(ids, b.reference).double() / ref_count.clamp(min=1).double()
            ).cpu()
            any_ref = bool(ref_scored.any())
            row.update(
                {
                    "reference_truth": b.reference_source,
                    "recall_exact_filter": (
                        round(float(ref_recall[ref_scored].mean()), 6)
                        if any_ref
                        else None
                    ),
                    "recall_exact_filter_min": (
                        round(float(ref_recall[ref_scored].min()), 6)
                        if any_ref
                        else None
                    ),
                    "queries_with_zero_recall_exact_filter": int(
                        (ref_recall[ref_scored] == 0).sum()
                    ),
                    "empty_reference": int((~ref_scored).sum()),
                }
            )
            if fe:
                per = torch.cat(fe)
                row.update(
                    {
                        "failing_exact_filter": int(per.sum()),
                        "queries_with_failing_exact_filter": int((per > 0).sum()),
                        "max_failing_exact_filter_in_one_query": int(per.max()),
                    }
                )
        row["buckets"] = []
        for j, name in enumerate(BUCKET_NAMES):
            sel = buckets == j
            use = sel & scored
            med, p99 = median_p99(bucket_lat[j])
            row["buckets"].append(
                {
                    "bucket": name,
                    "n_queries": int(sel.sum()),
                    "recall": (
                        round(float(per_query[use].mean()), 6)
                        if bool(use.any())
                        else None
                    ),
                    "recall_min": (
                        round(float(per_query[use].min()), 6)
                        if bool(use.any())
                        else None
                    ),
                    f"{stage}_ms": med,
                    f"{stage}_ms_p99": p99,
                    "timed_calls": len(bucket_lat[j]),
                }
            )
        b.emit(row)
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------- setup
def survey_masks(b: Bench) -> None:
    """One untimed pass over every call: pass counts from the conversion op (the routing input),
    checked against the unpacked mask, and Bloom masks against the exact filters; with two row
    orders, each order's masks and whether they select the same rows. It also takes the
    first-call cost of the Bloom search and of the conversion out of the timed passes.
    """
    n = b.n
    orders = [b.order] + [o for o in b.sources if o != b.order]
    counts = torch.zeros(len(b.spec_of_query), dtype=torch.int64)
    # per order: spec -> (exact passing, false positive, false negative)
    checked: Dict[str, Dict[int, Tuple[int, int, int]]] = {o: {} for o in orders}
    mismatches = {o: 0 for o in orders}
    order_mismatch_rows = 0
    q = 0
    for batch in b.batches:
        masks = {o: b.sources[o].masks(batch.prepared) for o in orders}
        pass_counts = {
            o: torch.ops.st.filtering_bit_mask_to_bitset(masks[o], n)[1] for o in orders
        }
        per_query = (
            pass_counts[b.order]
            if batch.index is None
            else pass_counts[b.order][batch.index]
        )
        counts[q : q + per_query.shape[0]] = per_query.cpu()
        q += per_query.shape[0]
        for m, spec in enumerate(batch.specs):
            if spec in checked[b.order]:
                continue
            got = {
                o: cagra_utils.unpack_filtering_bit_mask(masks[o][m : m + 1], n)[0]
                for o in orders
            }
            for o in orders:
                mismatches[o] += int(
                    int(got[o].sum().item()) != int(pass_counts[o][m].item())
                )
                if b.sources[o].measured_bloom:
                    exact = b.filters.exact(spec, o)
                    checked[o][spec] = (
                        int(exact.sum().item()),
                        int((got[o] & ~exact).sum().item()),
                        int((~got[o] & exact).sum().item()),
                    )
                else:
                    checked[o][spec] = (int(got[o].sum().item()), 0, 0)
            if len(orders) > 1:
                order_mismatch_rows += int(
                    (got["original"][b.ivf.perm] != got["cluster"]).sum().item()
                )
            del got
        del masks
    rates = (counts.double() / n).tolist()
    b.bucket_of_query = [bucket_of(r) for r in rates]
    ordered = sorted(rates)

    def bloom_fields(o: str) -> Dict[str, Any]:
        values = checked[o].values()
        with_fp = [v for v in values if v[1] > 0]
        return {
            "bloom_false_positive_rows": sum(v[1] for v in values),
            "bloom_false_negative_rows": sum(v[2] for v in values),
            "masks_with_false_positives": len(with_fp),
            "max_relative_inflation": max(
                (v[1] / v[0] for v in with_fp if v[0] > 0), default=0.0
            ),
            "false_positive_rows_on_empty_filters": sum(
                v[1] for v in values if v[0] == 0
            ),
        }

    row: Dict[str, Any] = {
        "record": "masks",
        "distinct_masks": len(checked[b.order]),
        "pass_count_mismatches": mismatches[b.order],
        "pass_rate_min": ordered[0],
        "pass_rate_median": ordered[len(ordered) // 2],
        "pass_rate_max": ordered[-1],
        "queries_per_bucket": {
            name: b.bucket_of_query.count(j) for j, name in enumerate(BUCKET_NAMES)
        },
        "empty_masks": sum(1 for c in counts.tolist() if c == 0),
    }
    if b.source.measured_bloom:
        row.update(bloom_fields(b.order))
    if len(orders) > 1:
        other = orders[1]
        row.update(
            {
                "masks_order": b.order,
                "mask_order_mismatch_rows": order_mismatch_rows,
                "other_order": {
                    "masks_order": other,
                    "pass_count_mismatches": mismatches[other],
                    **(bloom_fields(other) if b.sources[other].measured_bloom else {}),
                },
            }
        )
    b.emit(row)
    if order_mismatch_rows:
        raise SystemExit(
            f"cagra_two_hop_bench: the masks of the two row orders differ on {order_mismatch_rows} "
            f"rows; the engines would not be searching under the same filters"
        )


def make_bucket_batches(b: Bench) -> None:
    size = b.args.batch
    b.bucket_batches = []
    for j in range(len(BUCKET_NAMES)):
        qs = [q for q, bucket in enumerate(b.bucket_of_query) if bucket == j]
        batches = []
        for c in range(math.ceil(len(qs) / size)):
            batches.append(
                make_batch(
                    b, [qs[(c * size + i) % len(qs)] for i in range(size)], dedupe=True
                )
            )
        b.bucket_batches.append(batches)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Bloom masks into the cuVS CAGRA two-hop search and the IVF scan, one process, JSON lines"
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--rows", type=int, default=200000, help="synthetic: rows")
    p.add_argument("--dim", type=int, default=64, help="synthetic: dimensions")
    p.add_argument("--queries", type=int, default=256, help="synthetic: queries")
    p.add_argument(
        "--clusters", type=int, default=256, help="synthetic: clusters of the generator"
    )
    p.add_argument(
        "--labels",
        type=int,
        default=50,
        help="synthetic: values of the cluster-correlated feature",
    )
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument(
        "--data",
        default=None,
        help="dataset directory: manifest, vectors.f32, filters/<NAME>/...",
    )
    p.add_argument("--filter-set", default=None, help="name under DATA/filters")
    p.add_argument(
        "--graph-raw",
        default=None,
        help="file with a little-endian uint32 (N, G) graph in dataset row order, instead of "
        "cagra_build",
    )
    p.add_argument(
        "--graph-offset",
        type=int,
        default=0,
        help="byte offset of the (N, G) array in --graph-raw: 0 for a bare array, the position of "
        "the array in a file with a header",
    )
    p.add_argument(
        "--graph-degree",
        type=int,
        default=64,
        help="degree G of --graph-raw, or of the graph to build (intermediate degree 2 G)",
    )
    p.add_argument(
        "--cagra-order",
        choices=("cluster", "original"),
        default=None,
        help="row order of the CAGRA table, graph and masks, and the id space results are judged "
        "in: cluster (IVF list order, shared with the scan; default for synthetic data) or "
        "original (the dataset's order, the order of a --graph-raw graph; default with --data)",
    )
    p.add_argument(
        "--ivf-cache",
        default=None,
        help="file with the IVF's centroids and permutation: loaded when it exists (a torch.load: "
        "use only files you trust), written otherwise",
    )
    p.add_argument(
        "--mask-source",
        choices=("bloom", "bitset"),
        default=None,
        help="default: bloom for synthetic data, bitset for real data (bloom with --bloom-period)",
    )
    p.add_argument(
        "--bloom-period",
        type=int,
        default=None,
        help="real data only: Bloom feature row %% P; queries are OR lists of the residues set in "
        "the first P bits of a filter",
    )
    p.add_argument(
        "--metric",
        choices=("inner_product", "l2"),
        default=None,
        help="default: inner_product for synthetic data, the manifest metric for real data",
    )
    p.add_argument(
        "--dtype",
        choices=("float32", "float16", "int8"),
        default=None,
        help="element type of both engines' tables. default: float32 for synthetic data, float16 "
        "for real data. int8: rows quantized with one global scale (see the module docstring)",
    )
    p.add_argument(
        "--int8-scale",
        type=float,
        default=None,
        help="--dtype int8: the multiplier of the rows (default 127 / max|x|)",
    )
    p.add_argument(
        "--scan-divisor",
        type=int,
        default=None,
        help="--dtype int8: divisor_for_int8 of fused_kmean_ann. The scan then returns float16 "
        "scores (dot product / divisor) instead of exact int32 sums; a parameter of the run",
    )
    p.add_argument(
        "--rerank-candidates",
        type=int,
        nargs="+",
        default=None,
        help="candidates C per query that each engine returns, a sweep; values above --k are "
        "re-ranked to k by cagra_utils.rerank_candidates on the float rows as a separate timed "
        "stage, a value equal to --k runs without that stage",
    )
    p.add_argument(
        "--rerank-dtype",
        choices=("float32", "float16"),
        default="float32",
        help="element type of the re-rank table",
    )
    p.add_argument(
        "--rows-limit",
        type=int,
        default=None,
        help="real data: use only the first ROWS rows (a multiple of 64) of the table and of "
        "every filter",
    )
    p.add_argument(
        "--graph-rows",
        choices=("table", "float32", "float16"),
        default="table",
        help="rows cagra_build reads when the graph is built here: the CAGRA table, or the float "
        "rows in that element type (a graph built on float rows, searched on the table)",
    )
    p.add_argument(
        "--graph-metric",
        choices=("inner_product", "l2"),
        default=None,
        help="metric of cagra_build when the graph is built here (default: the metric of the run)",
    )
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--batch", type=int, default=64, help="queries per call")
    p.add_argument("--reps", type=int, default=5, help="timed passes over every call")
    p.add_argument(
        "--itopk",
        type=int,
        nargs="+",
        default=[64, 256, 1024],
        help="CAGRA itopk_size sweep",
    )
    p.add_argument("--nlist", type=int, default=256, help="IVF lists")
    p.add_argument(
        "--nprobe", type=int, nargs="+", default=[8, 32], help="scan probe sweep"
    )
    p.add_argument(
        "--mask-sharing",
        choices=("per-query", "shared"),
        default="per-query",
        help="shared: every query of a batch uses the mask of the batch's first query",
    )
    p.add_argument(
        "--mask-rows-per-call",
        type=int,
        default=None,
        help="M mask rows per call instead of --mask-sharing: every batch / M consecutive queries "
        "use the mask of the first of them (M must divide --batch)",
    )
    p.add_argument(
        "--rescore-slack",
        type=float,
        default=None,
        help="scan: re-rank the top k * (1 + S) candidates by exact float32 scores (default: no re-score)",
    )
    p.add_argument(
        "--ids-to-host",
        action="store_true",
        help="copy the result ids to the host inside the timed search stage of both engines",
    )
    p.add_argument(
        "--no-warm",
        action="store_true",
        help="skip the torch.matmul warm-up (see the module docstring)",
    )
    p.add_argument(
        "--engines", nargs="+", choices=("cagra", "scan"), default=["cagra", "scan"]
    )
    p.add_argument(
        "--out",
        default=None,
        help="append the JSON lines to this file instead of stdout",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    engines = [
        e for e in ("cagra", "scan") if e in args.engines
    ]  # CAGRA first: the scan's probe uses cuBLAS
    if "cagra" in engines and not HAS_CUVS:
        raise SystemExit(
            "cagra_two_hop_bench: the cagra engine needs the optional cuVS extension, which "
            + (
                f"was built but cannot be used ({LOAD_ERROR}). Fix the load error"
                if LOAD_ERROR
                else "this build does not have. Rebuild with SILVERTORCH_WITH_CUVS=1"
            )
            + ", or pass --engines scan."
        )
    if not torch.cuda.is_available():
        raise SystemExit("cagra_two_hop_bench: CUDA is not available")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit(
            f"cagra_two_hop_bench: --device must be a CUDA device (got {args.device})"
        )
    if (
        device.index is None
    ):  # "cuda": name the ordinal, which the memory and device calls below need
        device = torch.device("cuda", torch.cuda.current_device())
    if args.data is None and (args.filter_set or args.graph_raw or args.bloom_period):
        raise SystemExit(
            "cagra_two_hop_bench: --filter-set, --graph-raw and --bloom-period need --data"
        )
    if args.graph_offset and not args.graph_raw:
        log("--graph-offset has no effect without --graph-raw")
    if args.graph_raw and "cagra" not in engines:
        log("--graph-raw has no effect without the cagra engine")
    if args.data is not None and not args.filter_set:
        raise SystemExit("cagra_two_hop_bench: --data needs --filter-set")
    if min(args.k, args.batch, args.reps, args.nlist, args.labels) < 1:
        raise SystemExit(
            "cagra_two_hop_bench: --k, --batch, --reps, --nlist and --labels must be positive"
        )
    mask_rows = args.mask_rows_per_call
    if mask_rows is None:
        mask_rows = 1 if args.mask_sharing == "shared" else args.batch
    if mask_rows < 1 or args.batch % mask_rows:
        raise SystemExit(
            f"cagra_two_hop_bench: --mask-rows-per-call must be positive and divide --batch "
            f"{args.batch}"
        )
    if args.rescore_slack is not None and args.rescore_slack < 0:
        raise SystemExit("cagra_two_hop_bench: --rescore-slack must not be negative")
    if args.rerank_candidates is not None:
        if args.rescore_slack is not None:
            raise SystemExit(
                "cagra_two_hop_bench: --rerank-candidates and --rescore-slack are two ways to "
                "re-rank; pass one of them"
            )
        if min(args.rerank_candidates) < args.k:
            raise SystemExit(
                f"cagra_two_hop_bench: --rerank-candidates must not be below --k {args.k}"
            )
    if args.dtype == "int8" and args.rescore_slack is not None:
        raise SystemExit(
            "cagra_two_hop_bench: --dtype int8 re-ranks with --rerank-candidates, not with "
            "--rescore-slack"
        )
    if args.int8_scale is not None and not (
        args.dtype == "int8" and 0 < args.int8_scale < float("inf")
    ):
        raise SystemExit(
            "cagra_two_hop_bench: --int8-scale needs --dtype int8 and a positive finite value"
        )
    if args.scan_divisor is not None and not (
        args.dtype == "int8" and args.scan_divisor >= 1
    ):
        raise SystemExit(
            "cagra_two_hop_bench: --scan-divisor needs --dtype int8 and a positive value"
        )
    if args.rows_limit is not None:
        if args.data is None or args.graph_raw or args.rows_limit < 1:
            raise SystemExit(
                "cagra_two_hop_bench: --rows-limit needs --data, a positive value and a graph "
                "built here (no --graph-raw)"
            )
        if args.rows_limit % 64:
            # A filter is cut at a whole word of both mask layouts (32 and 64 bits): a
            # partial last word would keep bits of rows past the limit.
            raise SystemExit(
                "cagra_two_hop_bench: --rows-limit must be a multiple of 64"
            )
    if args.graph_raw and (args.graph_rows != "table" or args.graph_metric):
        raise SystemExit(
            "cagra_two_hop_bench: --graph-rows and --graph-metric apply to a graph built here; "
            "drop them or drop --graph-raw"
        )
    order = args.cagra_order or ("cluster" if args.data is None else "original")
    mask_source = args.mask_source or (
        "bloom" if args.data is None or args.bloom_period else "bitset"
    )
    if args.data is not None and mask_source == "bloom" and not args.bloom_period:
        raise SystemExit(
            "cagra_two_hop_bench: a dataset directory ships bitsets only; pass --bloom-period P "
            "for a Bloom feature, or --mask-source bitset"
        )
    if mask_source == "bitset" and args.bloom_period:
        raise SystemExit(
            "cagra_two_hop_bench: --bloom-period builds Bloom masks; drop it or drop "
            "--mask-source bitset"
        )
    torch.cuda.set_device(device)
    torch.zeros(1, device=device)
    emit = Emitter(args.out)
    use_matmul = not args.no_warm
    t_start = time.time()

    # ---- 1. rows and queries (original order)
    real = None
    if args.data is None:
        x_cpu, q_cpu = cagra_utils.make_clustered_data(
            args.rows,
            args.queries,
            args.dim,
            args.seed,
            "cpu",
            n_clusters=args.clusters,
        )
        x, queries = x_cpu.to(device), q_cpu.to(device)
        del x_cpu, q_cpu
        metric = args.metric or "inner_product"
        dtype = DTYPES[args.dtype or "float32"]
        data_name, filter_set = "synthetic", None
    else:
        real = RealData(args.data, args.filter_set, args.rows_limit)
        x = real.load_vectors(device)
        queries = torch.from_numpy(real.queries.copy()).to(device)
        manifest_metric = {
            "l2": "l2",
            "sqeuclidean": "l2",
            "ip": "inner_product",
            "inner_product": "inner_product",
        }.get(real.metric)
        metric = args.metric or manifest_metric
        if metric is None:
            raise SystemExit(
                f"cagra_two_hop_bench: manifest metric {real.metric!r} is not l2 or inner product; "
                f"pass --metric"
            )
        dtype = DTYPES[args.dtype or "float16"]
        data_name, filter_set = (
            os.path.basename(os.path.normpath(args.data)),
            args.filter_set,
        )
    n, dim = x.shape
    nq = queries.shape[0] - queries.shape[0] % args.batch
    if nq == 0:
        raise SystemExit(
            f"cagra_two_hop_bench: {queries.shape[0]} queries are fewer than one batch of {args.batch}"
        )
    if args.nlist > n:
        raise SystemExit(
            f"cagra_two_hop_bench: --nlist {args.nlist} exceeds the {n} rows"
        )
    queries = queries[:nq].contiguous()
    calls = nq // args.batch
    log(
        f"{data_name}: {n} rows x {dim}, {nq} queries in {calls} calls of {args.batch}, metric {metric}, "
        f"{str(dtype).replace('torch.', '')}"
    )

    # ---- 2. IVF. rows_by holds the float32 rows in each order that is needed.
    need_ivf = real is None or "scan" in engines or order == "cluster"
    base_order = "cluster" if need_ivf else "original"
    rows_by = {"original": x}
    ivf, ivf_s, ivf_how, query_list = None, 0.0, "none (not needed)", None
    del x
    if args.ivf_cache and not need_ivf:
        log("--ivf-cache has no effect: this run builds no IVF")
    if need_ivf:
        t = time.time()
        ivf, ivf_how = load_or_build_ivf(
            rows_by["original"], args.nlist, args.seed, use_matmul, args.ivf_cache
        )
        rows_by["cluster"] = rows_by["original"][ivf.perm].contiguous()
        if order == "cluster":
            del rows_by["original"]
            torch.cuda.empty_cache()
        if real is None:
            query_list = nearest_centroid(queries, ivf.centroids, use_matmul)
        torch.cuda.synchronize(device)
        ivf_s = time.time() - t
        log(
            f"IVF: {args.nlist} lists in {ivf_s:.1f}s ({ivf_how}), largest {int(ivf.sizes.max())} rows, "
            f"{int((ivf.sizes == 0).sum())} empty"
        )
    rows_exact = rows_by[base_order]

    # ---- 3. tables
    cagra_table = scan_table = queries_cagra = queries_scan = None
    int8_info: Dict[str, Any] = {}
    if dtype == torch.int8:
        # One global scale for the rows. Inner product: the queries get a scale of their own
        # (a factor per query batch does not change a ranking); l2: the scale of the rows.
        some = next(iter(rows_by.values()))
        row_scale = args.int8_scale
        if row_scale is None:
            low, high = torch.aminmax(some)
            row_scale = 127.0 / max(abs(float(low)), abs(float(high)))
        query_scale = row_scale if metric == "l2" else None
        q8, query_scale = cagra_utils.quantize_to_int8(queries, query_scale)
        clipped_queries = int(((queries * query_scale).abs() > 127.5).sum())
        clipped_rows = sum(
            int(((some[r : r + (1 << 20)] * row_scale).abs() > 127.5).sum())
            for r in range(0, some.shape[0], 1 << 20)
        )
        if "cagra" in engines:
            cagra_table = cagra_utils.pad_rows_for_cagra(
                cagra_utils.quantize_to_int8(rows_by[order], row_scale)[0]
            )
            queries_cagra = zero_padded(q8, cagra_table.shape[1], dtype)
        if "scan" in engines:
            # fused_kmean_ann scores int8 rows by dot product only; there is no L2 encoding
            # that fits int8, so under l2 the scan still ranks by dot product.
            width = scan_width(dim)
            if width is None:
                raise SystemExit(
                    f"cagra_two_hop_bench: {dim} dimensions: fused_kmean_ann supports at most "
                    f"{SCAN_WIDTHS[-1]}"
                )
            scan_table = zero_padded(
                cagra_utils.quantize_to_int8(rows_by["cluster"], row_scale)[0],
                width,
                dtype,
            )
            queries_scan = zero_padded(q8, width, dtype)
        for name, t in (("rows", cagra_table), ("rows", scan_table), ("queries", q8)):
            if t is not None and not bool(t.any()):
                raise SystemExit(
                    f"cagra_two_hop_bench: the int8 {name} are all zero; check --int8-scale"
                )
        int8_info = {
            "int8_row_scale": row_scale,
            "int8_query_scale": query_scale,
            "int8_clipped_row_values": clipped_rows,
            "int8_clipped_query_values": clipped_queries,
            "int8_quantizer": "round(x * scale) clamped to [-127, 127], one scale for all rows",
            "scan_int8_ranking": (
                "int8 dot product"
                + (" (the run's metric is l2)" if metric == "l2" else "")
                if "scan" in engines
                else None
            ),
        }
        del q8, some
    elif metric == "inner_product":
        width = scan_width(dim)
        if width is None:
            if "scan" in engines:
                raise SystemExit(
                    f"cagra_two_hop_bench: {dim} dimensions: fused_kmean_ann supports at most "
                    f"{SCAN_WIDTHS[-1]}"
                )
            width = dim
        # One table for both engines when they share the row order. pad_rows_for_cagra is a no-op
        # on a table that already satisfies both 16-byte rules.
        tables = {
            o: cagra_utils.pad_rows_for_cagra(zero_padded(rows_by[o], width, dtype))
            for o in ({order} if "cagra" in engines else set())
            | ({"cluster"} if "scan" in engines else set())
        }
        if "cagra" in engines:
            cagra_table = tables[order]
            queries_cagra = zero_padded(queries, cagra_table.shape[1], dtype)
        if "scan" in engines:
            scan_table = tables["cluster"]
            queries_scan = zero_padded(queries, scan_table.shape[1], dtype)
        del tables
    else:
        if "cagra" in engines:
            cagra_table = cagra_utils.pad_rows_for_cagra(rows_by[order].to(dtype))
            queries_cagra = zero_padded(queries, cagra_table.shape[1], dtype)
        if "scan" in engines:
            width = scan_width(dim + 1)
            if width is None:
                raise SystemExit(
                    f"cagra_two_hop_bench: {dim} dimensions plus the norm column: fused_kmean_ann "
                    f"supports at most {SCAN_WIDTHS[-1]}"
                )
            scan_table = l2_scan_rows(rows_by["cluster"], width, dtype)
            queries_scan = l2_scan_queries(queries, width, dtype)
            # The scan's L2 encoding stores -|x|^2 and 2q in the table dtype. In float16 they
            # overflow for rows that are not near unit norm; every scan score would be -inf and the
            # scan would report recall 0 as if that were the engine's result.
            if not (
                bool(torch.isfinite(scan_table[:, dim]).all())
                and bool(torch.isfinite(queries_scan).all())
            ):
                raise SystemExit(
                    "cagra_two_hop_bench: the scan's L2 encoding ([x, -|x|^2] against [2q, 1]) overflows "
                    f"{str(dtype).replace('torch.', '')} on this data; pass --dtype float32 or --engines cagra"
                )
    # The re-rank table: the float rows in the judged order, one table for both engines (the
    # scan maps its positions to judged ids before the re-rank step).
    rerank_table = None
    if args.rerank_candidates is not None and max(args.rerank_candidates) > args.k:
        rerank_table = rows_by[order]
        if args.rerank_dtype == "float16":
            rerank_table = rerank_table.to(torch.float16)
    graph_rows = None
    if "cagra" in engines and not args.graph_raw and args.graph_rows != "table":
        graph_rows = cagra_utils.pad_rows_for_cagra(
            rows_by[order].to(DTYPES[args.graph_rows])
        )
    del rows_by
    torch.cuda.empty_cache()

    # ---- 4. graph
    graph, graph_info = None, {}
    if "cagra" in engines:
        degree = args.graph_degree
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        free_before = int(torch.cuda.mem_get_info(device)[0])
        t = time.time()
        if args.graph_raw:
            graph = load_raw_graph(
                args.graph_raw,
                args.graph_offset,
                n,
                degree,
                ivf.perm if order == "cluster" else None,
                device,
            )
            graph_info = {
                "graph": "raw file, "
                + (
                    "relabelled into cluster order"
                    if order == "cluster"
                    else "as stored (dataset row order)"
                )
                + " (its build metric is not checked)"
            }
        else:
            intermediate = min(2 * degree, n - 1)
            if not 1 <= degree <= min(224, intermediate):
                raise SystemExit(
                    f"cagra_two_hop_bench: --graph-degree {degree} must be in [1, 224] and below "
                    f"the {n} rows"
                )
            graph_metric = args.graph_metric or metric
            graph = torch.ops.st.cagra_build(
                cagra_table if graph_rows is None else graph_rows,
                graph_metric,
                degree,
                intermediate,
            )
            graph_info = {
                "graph": "cagra_build",
                "graph_built_on": (
                    f"the CAGRA table ({str(dtype).replace('torch.', '')})"
                    if graph_rows is None
                    else f"the {args.graph_rows} rows"
                ),
                "graph_metric": graph_metric,
                "intermediate_graph_degree": intermediate,
            }
            del graph_rows
            torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        graph_info.update(
            {
                "graph_degree": int(graph.shape[1]),
                "graph_s": round(time.time() - t, 2),
                "graph_device_free_drop_mib": mib(
                    max(0, free_before - int(torch.cuda.mem_get_info(device)[0]))
                ),
            }
        )
        log(
            f"graph: degree {graph.shape[1]} in {graph_info['graph_s']}s ({graph_info['graph']})"
        )

    # ---- 5. masks: one source per row order in use (the judged order, the scan's, the truth's)
    if real is None:
        filters: Any = SyntheticFilters(ivf, args.labels, query_list, args.seed, device)
        spec_of_query = list(range(nq))
    else:
        if args.bloom_period is not None and not 1 <= args.bloom_period <= n:
            raise SystemExit(f"cagra_two_hop_bench: --bloom-period must be in [1, {n}]")
        filters = RealFilters(
            real, None if ivf is None else ivf.perm, args.bloom_period, device
        )
        spec_of_query = [int(f) for f in real.query_filter[:nq]]
    group = args.batch // mask_rows
    if group > 1:
        spec_of_query = [spec_of_query[(q // group) * group] for q in range(nq)]
    orders = [order] + [
        o
        for o in (["cluster"] if "scan" in engines else []) + [base_order]
        if o != order
    ][:1]
    sources: Dict[str, MaskSource] = {}
    bloom_info: Dict[str, Any] = {}
    for o in orders:
        bloom = None
        if mask_source == "bloom":
            feature_ids, feature_offsets, feature_values = filters.features(o)
            t = time.time()
            index, bundle_b_offsets = torch.ops.st.bloom_index_build(
                feature_ids,
                feature_offsets,
                feature_values,
                BLOOM_B_MULTIPLIER,
                BLOOM_K,
            )
            torch.cuda.synchronize(device)
            bloom = (index, bundle_b_offsets)
            if not bloom_info:
                bloom_info = {
                    "bloom_k": BLOOM_K,
                    "bloom_hash_k": BLOOM_HASH_K,
                    "bloom_b_multiplier": BLOOM_B_MULTIPLIER,
                    "bloom_features_per_row": int(feature_ids.numel()),
                    "bloom_build_s": round(time.time() - t, 2),
                    "bloom_index_mib": mib(index.numel() * 8),
                    "bloom_indexes": len(orders),
                }
            del feature_ids, feature_offsets, feature_values
            log(
                f"Bloom index ({o} order): {mib(index.numel() * 8)} MiB in {time.time() - t:.2f}s"
            )
        sources[o] = MaskSource(filters, n, bloom, o)

    bench = Bench(
        args=args,
        device=device,
        emit=emit,
        n=n,
        metric=metric,
        rows_exact=rows_exact,
        ivf=ivf,
        cagra_table=cagra_table,
        graph=graph,
        scan_table=scan_table,
        queries_exact=queries,
        queries_cagra=queries_cagra,
        queries_scan=queries_scan,
        filters=filters,
        sources=sources,
        order=order,
        base_order=base_order,
        spec_of_query=spec_of_query,
        batches=[],
        truth=[None] * calls,
        bucket_of_query=[],
        bucket_batches=[],
        matmul_ran=use_matmul,
        rerank_table=rerank_table,
    )
    shared_masks = mask_rows == 1
    bench.batches = [
        make_batch(
            bench,
            list(range(c * args.batch, (c + 1) * args.batch)),
            dedupe=shared_masks,
            group=group,
        )
        for c in range(calls)
    ]

    # Reference truth under the exact filters (dataset directories only; see the module docstring).
    if real is not None:
        tag = (
            ""
            if mask_rows == args.batch
            else f"-b{args.batch}" if mask_rows == 1 else None
        )
        # A truth file holds answers by the manifest metric, in dataset row ids. A run by the
        # other metric still reports its results against the file (recall_exact_filter is then
        # the recall by the manifest metric), and the "truth" record says how far the two agree.
        usable = order == "original" and tag is not None and manifest_metric is not None
        shipped, name = real.truth(args.k, tag) if usable else (None, None)
        if shipped is not None:
            bench.reference = torch.from_numpy(shipped[:nq]).to(device)
            bench.reference_source = f"{name}[:{args.k}]"
            bench.reference_same_metric = metric == manifest_metric
            if not bench.reference_same_metric:
                bench.reference_source += f" (answers by {manifest_metric})"
        elif mask_source == "bloom":
            bench.reference_source = "computed"

    emit.common.update(
        {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "data": data_name,
            "filter_set": filter_set,
            "rows": n,
            "dim": dim,
            "queries": nq,
            "calls": calls,
            "batch": args.batch,
            "reps": args.reps,
            "k": args.k,
            "metric": metric,
            "dtype": str(dtype).replace("torch.", ""),
            "nlist": args.nlist,
            "seed": args.seed,
            "mask_source": mask_source,
            "mask_sharing": (
                "shared"
                if mask_rows == 1
                else "per-query" if mask_rows == args.batch else "groups"
            ),
            "mask_rows_per_call": mask_rows,
            "bloom_stage": "timed" if mask_source == "bloom" else "not measured",
            "bloom_period": args.bloom_period,
            "rmm_pool": "none",
            "warmup_matmul": not args.no_warm,
            "cagra_order": order,
            "ids_to_host": args.ids_to_host,
        }
    )
    emit(
        {
            "record": "setup",
            "engines": engines,
            "has_cuvs": HAS_CUVS,
            "labels": args.labels if real is None else None,
            "clusters": args.clusters if real is None else None,
            "ivf": ivf_how,
            "ivf_s": round(ivf_s, 2),
            "ivf_largest_list": None if ivf is None else int(ivf.sizes.max()),
            "ivf_empty_lists": None if ivf is None else int((ivf.sizes == 0).sum()),
            "cagra_table": None if cagra_table is None else list(cagra_table.shape),
            "scan_table": None if scan_table is None else list(scan_table.shape),
            # Tensor sizes (elements x element size), not free-memory differences.
            "cagra_table_mib": None if cagra_table is None else mib(cagra_table.nbytes),
            "scan_table_mib": None if scan_table is None else mib(scan_table.nbytes),
            "graph_mib": None if graph is None else mib(graph.nbytes),
            "rerank_table": (
                None
                if rerank_table is None
                else f"{args.rerank_dtype} {list(rerank_table.shape)}"
            ),
            "rerank_table_mib": (
                None if rerank_table is None else mib(rerank_table.nbytes)
            ),
            "truth_rows_mib": mib(rows_exact.nbytes),
            "rerank_table_is_truth_rows": rerank_table is not None
            and rerank_table.data_ptr() == rows_exact.data_ptr(),
            "scan_probe": (
                None
                if "scan" not in engines
                else "float32 centroids, "
                + (
                    "largest dot product"
                    if metric == "inner_product"
                    else "nearest by L2"
                )
            ),
            "rows_limit": args.rows_limit,
            **int8_info,
            "tables_shared": cagra_table is not None
            and scan_table is not None
            and cagra_table.data_ptr() == scan_table.data_ptr(),
            "truth_rows_order": base_order,
            "mask_orders": orders,
            **graph_info,
            **bloom_info,
            "torch_allocated_mib": mib(torch.cuda.memory_allocated(device)),
            "device_free_mib": mib(torch.cuda.mem_get_info(device)[0]),
        }
    )

    survey_masks(bench)
    make_bucket_batches(bench)

    # ---- warm-up
    if not args.no_warm:
        a = torch.randn(1024, 1024, device=device)
        torch.matmul(a, a)
        torch.cuda.synchronize(device)
        del a
        bench.matmul_ran = True

    # ---- engines: all variants of an engine are timed before its results are judged
    if "cagra" in engines:
        pending = []
        for itopk in args.itopk:
            bound = 32 * max(1, math.ceil(itopk / 32))
            if args.k > bound:
                log(
                    f"cagra itopk {itopk}: skipped, k = {args.k} exceeds 32 * max(search_width, "
                    f"ceil(itopk / 32)) = {bound}"
                )
                emit(
                    {
                        "record": "skipped",
                        "engine": "cagra",
                        "itopk": itopk,
                        "reason": f"k = {args.k} exceeds the bound {bound} of this itopk_size",
                    }
                )
                continue
            for ncand in args.rerank_candidates or [None]:
                if ncand is not None and ncand > bound:
                    emit(
                        {
                            "record": "skipped",
                            "engine": "cagra",
                            "itopk": itopk,
                            "candidates": ncand,
                            "reason": f"{ncand} candidates exceed the bound {bound} of this itopk_size",
                        }
                    )
                    continue
                log(f"cagra itopk {itopk}" + ("" if ncand is None else f" C {ncand}"))
                pending.append(run_cagra(bench, itopk, ncand))
        evaluate(bench, pending)
    if "scan" in engines:
        pending = []
        for nprobe in args.nprobe:
            nprobe = max(1, min(nprobe, args.nlist))
            for ncand in args.rerank_candidates or [None]:
                log(f"scan nprobe {nprobe}" + ("" if ncand is None else f" C {ncand}"))
                pending.append(run_scan(bench, nprobe, ncand))
        evaluate(bench, pending)
    log(f"done in {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
