```text
███████╗██╗██╗     ██╗   ██╗███████╗██████╗ ████████╗ ██████╗ ██████╗  ██████╗██╗  ██╗
██╔════╝██║██║     ██║   ██║██╔════╝██╔══██╗╚══██╔══╝██╔═══██╗██╔══██╗██╔════╝██║  ██║
███████╗██║██║      ██║ ██║ █████╗  ██████╔╝   ██║   ██║   ██║██████╔╝██║     ███████║
╚════██║██║██║      ██║ ██║ ██╔══╝  ██╔══██╗   ██║   ██║   ██║██╔══██╗██║     ██╔══██║
███████║██║███████╗ ╚████╔╝ ███████╗██║  ██║   ██║   ╚██████╔╝██║  ██║╚██████╗██║  ██║
╚══════╝╚═╝╚══════╝  ╚═══╝  ╚══════╝╚═╝  ╚═╝   ╚═╝    ╚═════╝ ╚═╝  ╚═╝ ╚═════╝╚═╝  ╚═╝
```

# SilverTorch

GPU Retrieval Library for **Recommendation • GenAI RAG • Search Systems**

SilverTorch is a high-performance open-source GPU retrieval engine designed for
large-scale recommender systems, generative retrieval (RAG), and vector search —
optimized for latency, throughput, and GPU cost efficiency.

- **Version:** 1.0.0
- **Contact:** Bi Xue, leich@meta.com, zhenwang@meta.com, pengxia@meta.com, jiazhouwang@meta.com
- **License:** Apache 2.0

---

## Installation

SilverTorch builds a PyTorch C++/CUDA extension (`silvertorch._C`) from source.
The **single most common install failure is a CUDA / PyTorch version mismatch** —
PyTorch wheels are pinned to a specific CUDA toolkit version, and your local
`nvcc` must match. The 4-step flow below avoids that.

### 1. Tested matrix

These combinations are verified end-to-end (build + OSS test suite + benchmark).

| Python    | PyTorch       | CUDA toolkit | Notes                       |
|-----------|---------------|--------------|-----------------------------|
| 3.10–3.11 | 2.4 – 2.6     | 12.1 / 12.4  | Conservative                |
| 3.11–3.12 | **2.7 – 2.10**| **12.8**     | **Recommended**             |
| 3.13      | 2.10+         | 12.8         | Experimental                |

PyTorch 2.11+ paired with CUDA 13.x is **not yet supported** — the bundled
CCCL 3.x headers conflict with PyTorch's `at_cuda_detail::cub` shim. Use
PyTorch ≤ 2.10 with CUDA 12.x instead.

### 2. Install (4 steps)

```bash
# 2.1  Point CUDA_HOME at your CUDA toolkit. nvcc must be on PATH and its
#      version MUST match the torch wheel you install in step 2.2.
export CUDA_HOME=/usr/local/cuda-12.8        # adjust to your install
export PATH=$CUDA_HOME/bin:$PATH

# 2.2  Install a PyTorch wheel built against the SAME CUDA version.
#      Index URLs: cu121 → CUDA 12.1, cu124 → CUDA 12.4, cu128 → CUDA 12.8
pip install "torch>=2.7,<2.11" --index-url https://download.pytorch.org/whl/cu128

# 2.3  Install ninja (cuts the C++/CUDA build to roughly 30 seconds).
pip install ninja

# 2.4  Build SilverTorch against the torch you just installed.
#      --no-build-isolation is REQUIRED — without it, pip creates a fresh build
#      env and pulls the "latest" torch, re-introducing the version mismatch.
pip install --no-build-isolation silvertorch
```

For local development from a checkout:

```bash
git clone https://github.com/meta-recsys/silvertorch.git
cd silvertorch
pip install --no-build-isolation -e .
```

### 3. Verify the install

```python
import silvertorch.ops._load_ops  # loads silvertorch._C, registers torch.ops.st.*
import torch
assert hasattr(torch.ops.st, "bloom_index_build")
assert hasattr(torch.ops.st, "bloom_index_search_batch")
print("SilverTorch ready —", "GPU" if torch.cuda.is_available() else "CPU only")
```

Run the OSS test suite:

```bash
pytest silvertorch/
```

### 4. CPU-only build

If `torch.cuda.is_available()` returns False at install time, `setup.py`
automatically builds a CPU-only extension. The bloom-index search ops still
work; only the CUDA-accelerated kernels are unavailable.

---

## Quick start

SilverTorch's bloom index lets you boolean-filter millions of documents on
GPU in a few microseconds per query. A document is a small set of
`(feature_id, feature_value)` pairs — for example, a video tagged with
`(language, "en")`, `(category, "music")`, `(creator_id, 12345)`. You build
a packed bloom index once, then evaluate boolean queries (`AND`, `OR`,
`NOT`, parens) over millions of documents in a single fused kernel.

In this fork the default way to search embeddings under those filters is the
two-hop CAGRA graph search: the bloom index gives one mask per query, and the
graph search returns the nearest rows that pass it. Example 1 is that whole
path. It needs the build with the cuVS switch
([Build switch](#2-build-switch)); Examples 2 and 3 show the bloom index on
its own and run on the default build, CPU included.

### Example 1 — Filtered vector search: bloom masks + two-hop CAGRA (default)

```python
import silvertorch.ops._load_ops  # noqa: F401  registers torch.ops.st.*
import torch
from silvertorch.modules import CagraTwoHopSearchModuleBuilder

device = torch.device("cuda")

# ----- A corpus: 20,000 rows with an embedding and one feature each -----
# Feature 1 is "category" (20 values); row i has category i % 20.
N, D, B, TOP_K = 20_000, 64, 8, 10
torch.manual_seed(0)
embeddings = torch.randn(N, D, device=device)
queries = torch.randn(B, D, device=device)

feature_ids = torch.tensor([1], dtype=torch.int32, device=device)
feature_offsets = torch.arange(N + 1, dtype=torch.long, device=device)
feature_values = torch.arange(N, dtype=torch.long, device=device) % 20

# ----- 1. Build the bloom index and the search graph, once -----
K, HASH_K = 4, 7
bloom_index, bundle_b_offsets = torch.ops.st.bloom_index_build(
    feature_ids, feature_offsets, feature_values, 32.0, K
)
searcher = (
    CagraTwoHopSearchModuleBuilder("inner_product")
    .set_embeddings(embeddings)
    .set_search_params(itopk_size=256)
    .set_device(device)
    .build()
)

# ----- 2. One boolean filter per query -> one packed mask per query -----
expressions = [f"1:{b % 20}" for b in range(B)]
_, [plans_data, plans_offsets] = torch.ops.st.parse_expression_query_batch(
    expressions, torch.full((B,), K, dtype=torch.long), HASH_K, True, 5
)
mask = torch.ops.st.bloom_index_search_batch(
    bloom_index, bundle_b_offsets,
    plans_data.to(device), plans_offsets.to(device),
    K, HASH_K, False,   # return_bool_mask=False: int64 words, one row per query
)

# ----- 3. Nearest neighbours among the rows that pass each query's filter -----
scores, indices, _ = searcher(queries, TOP_K, mask)

print(indices[0].tolist())            # 10 row ids, best first, all of category 0
print((indices[0] % 20).tolist())     # [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

The filter is applied during the search, not afterwards, so every query gets
`TOP_K` rows of its own category even though only 5% of the rows pass. The
module pads the rows as cuVS needs, builds the graph and converts the masks;
[Usage example (ops)](#3-usage-example-ops) shows the same steps as single
ops, and [Contracts](#5-contracts) and [Known limits](#6-known-limits) say
what the search accepts and where the IVF scan is still the better choice.

### Example 2 — Low-level ops API (recommended for production pipelines)

```python
import silvertorch.ops._load_ops  # noqa: F401  registers torch.ops.st.*
import torch

# ----- 1. Describe a small corpus of 4 documents over 2 features -----
# Feature schema (column order matters):
#   feature_ids[0] = 1  → "language"
#   feature_ids[1] = 2  → "category"
#
# Documents:
#   doc 0: language={en},        category={music, pop}
#   doc 1: language={en, es},    category={music}
#   doc 2: language={ja},        category={news}
#   doc 3: language={en},        category={music, rock}
feature_ids = torch.tensor([1, 2], dtype=torch.int32)

# Jagged layout: feature_offsets has (num_docs * num_features + 1) entries.
# For document d, feature f, the values are
#   feature_values[feature_offsets[d * num_features + f]
#                : feature_offsets[d * num_features + f + 1]]
feature_values = torch.tensor(
    [
        100,                # doc 0, language: en
        200, 201,           # doc 0, category: music, pop
        100, 101,           # doc 1, language: en, es
        200,                # doc 1, category: music
        102,                # doc 2, language: ja
        202,                # doc 2, category: news
        100,                # doc 3, language: en
        200, 203,           # doc 3, category: music, rock
    ],
    dtype=torch.long,
)
feature_offsets = torch.tensor(
    [0, 1, 3, 5, 6, 7, 8, 9, 11], dtype=torch.long
)

# ----- 2. Build the bloom index -----
K = 3        # number of hash positions per term (more = lower false-positive rate)
HASH_K = 7   # number of pre-computed hashes (used by V2 indexer; HASH_K >= K)
B_MULTIPLIER = 5.0  # bloom width = max_features_per_doc * K * B_MULTIPLIER
                    # Higher = fewer false positives, more memory.
                    # Rule of thumb: start at 5–10 for production corpora.

bloom_index, bundle_b_offsets = torch.ops.st.bloom_index_build(
    feature_ids,
    feature_offsets,
    feature_values,
    B_MULTIPLIER,
    K,
)

# ----- 3. Parse boolean queries -----
# Query syntax:  feature_id:value joined with AND / OR / NOT / parentheses.
queries = [
    "1:100",                            # docs in English
    "1:100 AND NOT 2:201",              # English, but NOT tagged 'pop'
    "1:102 OR 2:203",                   # Japanese OR rock
]
silvertorch_ks = torch.full((len(queries),), K, dtype=torch.long)

_, [plans_data, plans_offsets] = torch.ops.st.parse_expression_query_batch(
    queries,
    silvertorch_ks,
    HASH_K,
    True,   # return_query_plan
    5,      # max_sub_queries
)

# ----- 4. Search the index -----
# Returns a [num_queries, num_docs] bool mask.
mask = torch.ops.st.bloom_index_search_batch(
    bloom_index,
    bundle_b_offsets,
    plans_data,
    plans_offsets,
    K,
    HASH_K,
    True,  # return_bool_mask (False → packed uint64 bitmask)
)

num_docs = feature_offsets.numel() // feature_ids.numel()
for q, m in zip(queries, mask[:, :num_docs]):
    hits = m.nonzero().flatten().tolist()
    print(f"{q!r:30} → docs {hits}")
# '1:100'                        → docs [0, 1, 3]
# '1:100 AND NOT 2:201'          → docs [1, 3]
# '1:102 OR 2:203'               → docs [2, 3]
```

> **Bloom is a candidate filter, not an exact one.** The mask returned by
> `bloom_index_search_batch` is guaranteed to contain every true match, but
> may include a few false positives — that's the bloom-filter trade-off. To
> reduce the false-positive rate, increase `K` and/or `B_MULTIPLIER` (they
> trade off against index size and build time). For exact filtering, treat
> the mask as a candidate set and verify each candidate against your source
> of truth.

To run on GPU, move the input tensors to CUDA before calling
`bloom_index_build` and `bloom_index_search_batch`. The query parser stays
on CPU; only `plans_data` and `plans_offsets` need `.cuda()` before the
search call.

### Example 3 — High-level Module API (recommended for `nn.Module` pipelines)

The same flow wrapped in `torch.nn.Module`s, ready to plug into a serving
graph or `torch.compile`-traced model. This snippet is self-contained — it
re-defines the same 4-document corpus from Example 2 so you can run it
standalone:

```python
import silvertorch.ops._load_ops  # noqa: F401
import torch
from silvertorch.modules import (
    BloomIndexSearchModule,
    FilterQueryParserModule,
)

# Same 4-doc / 2-feature corpus as Example 2.
feature_ids = torch.tensor([1, 2], dtype=torch.int32)
feature_values = torch.tensor(
    [100, 200, 201, 100, 101, 200, 102, 202, 100, 200, 203],
    dtype=torch.long,
)
feature_offsets = torch.tensor(
    [0, 1, 3, 5, 6, 7, 8, 9, 11], dtype=torch.long
)

K, HASH_K = 3, 7

# 1. Build the index (using the ops API as in Example 2). Use B_MULTIPLIER=5.0
#    or higher to keep the bloom-filter false-positive rate low — see the
#    note under Example 2.
bloom_index, bundle_b_offsets = torch.ops.st.bloom_index_build(
    feature_ids, feature_offsets, feature_values, 5.0, K
)

# 2. Wrap the index as a Module and stash it as a buffer.
search = BloomIndexSearchModule(k=K, hash_k=HASH_K)
search.set_bloom_index(bloom_index)
search.set_bloom_bundle_b_offsets(bundle_b_offsets)

# 3. Wrap the parser; it has no state.
parser = FilterQueryParserModule(hash_k=HASH_K, max_sub_queries=5)

# 4. Run end-to-end as a normal nn.Module.
queries = ["1:100 AND 2:200", "1:102"]
silvertorch_ks = torch.full((len(queries),), K, dtype=torch.long)

_, [plans_data, plans_offsets] = parser(queries, silvertorch_ks)
mask = search(plans_data, plans_offsets, return_bool_mask=True)
print(mask.shape, mask.dtype)   # torch.Size([2, 2048]) torch.bool
# Mask is sized to the bundle-aligned doc space (rounded up to a multiple of
# 32 docs * 64 bits per uint64). The first `num_docs` positions are real;
# the rest are padding. Slice with `mask[:, :num_docs]` for the true matches:
num_docs = feature_offsets.numel() // feature_ids.numel()
for q, m in zip(queries, mask[:, :num_docs]):
    print(f"{q!r:25} -> docs {m.nonzero().flatten().tolist()}")
# '1:100 AND 2:200'         -> docs [0, 1, 3]
# '1:102'                   -> docs [2]
```

For end-to-end CPU/GPU consistency tests and batched-query examples, see
`silvertorch/ops/csrc/tests/test_bloom_search_integration.py` and
`silvertorch/ops/csrc/tests/bloom_index_bench.py`.

---

## Optional: filtered graph search with cuVS CAGRA (two-hop)

This section describes an experimental addition that exists only in the fork
[chenqin/silvertorch](https://github.com/chenqin/silvertorch). It is not part
of `meta-recsys/silvertorch` or of the `silvertorch` package on PyPI, and the
contacts at the top of this file do not maintain it. To use it, clone the
fork and build from that checkout, with the
commands of "Build switch" below. The `git clone` command under
"Installation" above fetches the upstream repository, which does not contain
these files, and neither does `pip install silvertorch`. Questions about it
belong to the fork.

### 1. What it is

An optional extension that runs the cuVS CAGRA graph search under SilverTorch
filter masks, as an alternative to scanning IVF clusters with
`fused_kmean_ann`. The search uses cuVS's `PASSING_TWO_HOP` filter expansion:
distances are computed only for rows that pass the filter, only those rows
are kept and expanded, and from a row the search reaches its passing graph
neighbours and, through each neighbour that fails, that neighbour's passing
neighbours. Every query of a batch can have its own mask.

| Piece | Built | Devices | Purpose |
|---|---|---|---|
| `torch.ops.st.filtering_bit_mask_to_bitset` | always (`silvertorch._C`) | CPU, CUDA | converts SilverTorch masks to cuVS bitsets and counts the passing rows |
| `torch.ops.st.cagra_build` | optional (`silvertorch._C_cuvs`) | CUDA | builds a CAGRA graph over an embedding table |
| `torch.ops.st.cagra_two_hop_search` | optional (`silvertorch._C_cuvs`) | CUDA | filtered graph search |
| `CagraTwoHopSearchModule`, `CagraTwoHopSearchModuleBuilder` | always (`silvertorch.modules`) | CUDA to run | `nn.Module` wrapper: padding, mask conversion, search, routing hint, optional re-rank |
| `silvertorch.ops.cagra_utils` | always, pure torch | any | `pad_rows_for_cagra`, mask packing helpers, exact reference search, `rerank_candidates` (re-rank on a full-precision table), `quantize_to_int8` (test and benchmark aid) |

There is no index object. The index is two plain tensors that you pass on
every call: the embedding table `(N, D)` and the graph, int32 `(N, G)`. Save
and load them with `torch.save` / `torch.load`.

The table can be float32, float16 or int8. int8 rows are searched as the
integers they are, with int8 queries; a re-rank of the returned rows on a
full-precision table is a separate, optional step in plain torch
(`cagra_utils.rerank_candidates`), usable after either engine. See "int8
rows and re-rank" under "Contracts".

### 2. Build switch

After steps 2.1 to 2.3 of "Installation" above (`CUDA_HOME`, torch, ninja):

```bash
git clone --recurse-submodules \
    https://github.com/chenqin/silvertorch.git
cd silvertorch
# 10.0 is the architecture of the GPUs this was tested on (B200): put your own.
TORCH_CUDA_ARCH_LIST=10.0 SILVERTORCH_WITH_CUVS=1 \
    pip install --no-build-isolation -e .
```

With the switch the build compiles cuVS itself, from the git submodule
`third_party/cuvs`, and then the extension against it. There is nothing to
build or install beforehand, and no path to a cuVS installation to pass.
`SILVERTORCH_CUVS_PREFIX`, the variable of earlier revisions of this branch
that named a prebuilt cuVS, is gone: the build stops when it is set.

The switch is on for `1`, `on`, `true` and `yes`, off for `0`, `off`,
`false`, `no`, an empty value and when it is not set; any other value stops
the build. Name the architecture as above (or with
`SILVERTORCH_CUVS_CUDA_ARCH`, below): that is what was built and tested.
Without either variable cuVS is compiled for the GPUs that the build sees,
and for seven architectures, several times the work, when it sees none (a
container without a GPU); that route was configured but never built.

- **The cuVS sources.** The submodule is the fork
  [chenqin/cuvs](https://github.com/chenqin/cuvs) at commit
  `f033c029d522334db9eac400cc19d58463d1a523` (cuVS version 27.02.00). The
  extension needs two search parameters that exist there,
  `cagra::search_params::filter_expansion` (`PASSING_TWO_HOP`) and
  `cagra::search_params::query_bitsets`; the commit also changes the
  MULTI_CTA search kernels. `NVIDIA/cuvs` `main` did not have the two
  parameters at its commit `99f8f00e` (2026-11-24). Every build, test and
  number in this section used that fork commit. Fetch the submodule with
  `git submodule update --init third_party/cuvs` (or clone with
  `--recurse-submodules`). When the directory is empty in a git clone, the
  build runs that command itself. Outside a git clone (a source archive, a
  copy without `.git`) it cannot, and stops with a sentence. In a git clone
  the build also stops when the submodule is checked out at another commit
  than the one this repository records, as after a `git pull` that moved
  the pin without a `git submodule update`;
  `SILVERTORCH_CUVS_ANY_COMMIT=1` builds the commit that is checked out
  instead. An edit of the files without a commit is not stopped: it is
  built.
- **Tools, only with the switch.** cmake 4.3 or later and ninja on `PATH`
  (checked before the cuVS build starts), git for the submodule, a host
  compiler with C++20 (cmake's usual choice for cuVS; `CXX`, default `g++`,
  for the one cuVS file of the extension), and network access: the cuVS
  configure step downloads its dependencies (rapids-cmake, RAFT, RMM, kvikio,
  CCCL and others). The configure step also looks for OpenMP in the host
  compiler and for cuFile in the CUDA toolkit. Both were found in the tested
  environment (gcc 13.3 and the CUDA 12.8.1 development toolkit); a machine
  without them was not tried.
- **CUDA.** torch must find the CUDA toolkit: `CUDA_HOME` is set, or `nvcc`
  is on `PATH`, or the toolkit is in `/usr/local/cuda` (the extension needs
  the CUDA build). cuVS is compiled with that toolkit's `nvcc`, so cuVS and
  PyTorch must use the same CUDA major version.
- **GPU architecture of the cuVS build** (`CMAKE_CUDA_ARCHITECTURES`), first
  match:
  1. `SILVERTORCH_CUVS_CUDA_ARCH`, passed on as it is (for example
     `100-real`, or `90-real;100-real`);
  2. the entries of `TORCH_CUDA_ARCH_LIST`, the variable that sets the
     architectures of the extensions themselves: `10.0` becomes `100-real`,
     `9.0+PTX` becomes `90`. An entry that is a name stops the build and
     asks for the first variable;
  3. `NATIVE`: the architectures of the GPUs that the build sees. A build
     that sees no GPU (a container without one) then compiles cuVS for
     seven architectures instead of one.
- **Jobs.** `MAX_JOBS` limits the parallel jobs of the cuVS build, as it
  does for the extensions; without it ninja uses every core.
- **Time and space.** cuVS is 5288 build steps for one architecture. On the
  machine of "What was tested" below (224 cores, `MAX_JOBS=96`) the cuVS
  part (download, configure, build and install) took 329 s when it was the
  only cuVS build on the machine, and 417 s of a first build of 491 s while a
  second cuVS build ran beside it. A machine with fewer cores takes
  correspondingly longer; set `MAX_JOBS` to what its memory allows (the
  memory per job was not measured). The cuVS build tree is 1.5 GB and its
  install 0.2 GB, both under `build/cuvs`; the package gains about 140 MB
  of libraries.

What the build does, in order (all of it in `setup.py`):

1. Configures cuVS with cmake and ninja in `build/cuvs/build`: a Release
   build of `libcuvs.so` alone (no tests, benchmarks, multi-GPU algorithms or
   static library), with `-Wno-error=maybe-uninitialized` because an earlier
   build of the fork with gcc 13.3 had stopped on that warning.
2. Builds it and installs it in `build/cuvs/prefix`: cuVS, then every
   dependency its build fetched (the first step does not install them), then
   the CCCL headers cuVS was compiled with (thrust, cub, libcudacxx), which
   no install step copies.
3. Compiles the one cuVS file of the extension against that prefix and links
   `silvertorch._C_cuvs`.
4. Copies `libcuvs.so`, `librmm.so`, `librapids_logger.so` and
   `libkvikio.so` into the package, as `silvertorch/_cuvs_libs/`. The
   extension looks for them there, relative to its own file
   (`RUNPATH $ORIGIN/_cuvs_libs`), and they look for each other in their own
   directory (`RUNPATH $ORIGIN`, set by their cmake install). Nothing at run
   time points into `build/`: the installed package works after the build
   directory is removed. The CUDA libraries that `libcuvs.so` needs
   (cuBLAS, cuSOLVER, cuSPARSE, nvJitLink, NVRTC) are not copied; they come
   from the CUDA installation or from torch's wheels, as before.

**Pinned dependencies.** cuVS at this commit asks for rapids-cmake, RAFT,
RMM and kvikio by branch (`main`), so an unpinned build gets whatever those
branches hold that day and may not compile. This build pins them:
`third_party/cuvs_pinned_versions.json` is the file that rapids-cmake wrote
for the build this section was first tested with, and it is passed back as
`RAPIDS_CMAKE_CPM_OVERRIDE_VERSION_FILE`; rapids-cmake itself, which that
file cannot hold, is pinned with `rapids-cmake-sha`. The commits: rapids-cmake
`5489a8cd`, RAFT `d107c555`, RMM `3762e0bd`, kvikio `6d1effdb`, CCCL 3.7.0
(`37f7afdf`), and the ten smaller packages in the file. Each configure
writes the commits it resolved to into
`build/cuvs/build/pinned_versions.json`. To move a pin, edit the JSON file
(or `RAPIDS_CMAKE_COMMIT` in `setup.py`). Both are part of what the build
compares (see "Rebuilding"), so the next build is meant to build cuVS again
in an empty build tree; a build after a moved pin was not run.

**What was tested.** One GPU configuration: NVIDIA B200 GPUs
(`TORCH_CUDA_ARCH_LIST=10.0`), CUDA 12.8.1, torch 2.8.0+cu128, Python 3.12,
gcc 13.3, cmake 4.4.5, ninja 1.13.2 and the cuVS commit above.

The test suite below is this command; the counts are its output:

```bash
python -m pytest silvertorch/ -q -p no:cacheprovider \
    --ignore=silvertorch/ops/csrc/tests/test_is_topk.py \
    --ignore=silvertorch/ops/csrc/tests/test_fresh_index_post_processing.py \
    --ignore=silvertorch/ops/csrc/tests/test_bloom_search_integration.py
```

The three files are left out because pytest cannot collect them in this
repository, with or without this section's changes: two have a syntax error
and the third loads a library from a path that is not in the tree. A plain
`pytest silvertorch/` stops with those three collection errors and runs
nothing.

All of the following was run for this revision of the build, in trees in
which nothing of an earlier build was present, except where a line says
otherwise:

- Without the switch, in a container without network access:
  `python setup.py build_ext --inplace` and the suite on one device
  (118 passed, 21 skipped: the tests that need the cuVS extension).
- With the switch: `TORCH_CUDA_ARCH_LIST=10.0 MAX_JOBS=96 python setup.py
  build_ext --inplace`, which built cuVS and both extensions; the suite on
  one device (138 passed, 1 skipped, which needs two devices) and on two
  (139 passed); and the torch-free self-test of the cuVS file
  (`st_cuvs_bridge_selftest.cpp`), built against `build/cuvs/prefix`. The
  dependency commits that the configure step wrote were the pinned ones.
  The cuVS sources of this tree were a copy of the submodule commit without
  git metadata.
- A second build in that tree: cuVS not rebuilt (no cmake run,
  `libcuvs.so` untouched).
- In that tree, a non-editable `pip install --target` with the switch
  (cuVS not rebuilt). Then `build/` was removed: with `LD_LIBRARY_PATH`
  unset the installed package loads the four libraries from its own
  `_cuvs_libs/` and passes the op and module tests, run from a directory
  outside the tree (48 passed, 2 skipped: two devices, and a test that
  looks for `setup.py`).
- In that tree, before `build/` was removed, the same `pip install
  --target` without the switch: the package has neither the cuVS extension
  nor the libraries, and `HAS_CUVS` is `False`.
- The editable install of the command block above, in a fresh git clone
  whose submodule directory was empty (`--prefix` and `--no-deps` added
  because the container's site-packages directory was read-only): the build
  fetched the submodule at the pinned commit (one commit deep), built cuVS,
  and put the extension and `_cuvs_libs/` into the source tree. The import
  through the editable install was checked only after the further builds of
  the next line, which rebuilt those files in place: it loads the libraries
  from the tree's `_cuvs_libs/` and builds a graph. The clone was
  made from a local copy of this repository with the same `.gitmodules` and
  submodule commit, not from GitHub; the submodule came from GitHub.
- In that clone: a second build with the interpreter spelled `python3`
  (cuVS not rebuilt); the submodule moved to another commit with the same
  files (the build stops, and with `SILVERTORCH_CUVS_ANY_COMMIT=1` goes on
  without rebuilding cuVS); then a build with
  `SILVERTORCH_CUVS_CUDA_ARCH=100a-real`, another configure command: the
  cuVS build tree was removed and all 5288 steps ran again, and the suite
  on one device passed with that build (138 passed, 1 skipped). After that,
  a build with `--force` (cuVS not rebuilt), and an edit of one cuVS source
  file without a commit and its revert: each time one object was recompiled
  and two libraries relinked, and the suite passed again afterwards.
- The builds that must stop, each with its sentence: with
  `SILVERTORCH_CUVS_PREFIX` set; with a switch value that is not
  understood; with an empty submodule outside a git clone; without the pin
  file; without cmake, with a cmake that reports 3.28, and without ninja;
  with a cmake that fails; with a name in `TORCH_CUDA_ARCH_LIST`.

Configured but not built, with the cmake command of an earlier version of
this build code run by hand (the same options): `NATIVE`, which resolved to
`100a-real` with a B200 visible and to seven architectures without a GPU;
and a pin file with another kvikio commit, which the configure step
followed.

Not run for this revision: the `git clone` command above against GitHub
(it needs this revision to be on the branch); a build with a `+PTX` entry
or with `NATIVE`; a rebuild after a moved pin; the benchmarks and the
examples of the sections below (their figures were measured with the
earlier revision, in which the same cuVS commit with the same dependency
commits was built by hand outside `setup.py`); a build of the extensions
without ninja; a build without CUDA (the earlier revision's default
extension was built on macOS arm64, Python 3.9, torch 2.8.0, where the CPU
tests pass and the CUDA tests skip); a Python environment with RAPIDS
wheels installed, whose CMake packages cuVS would add to its search path;
other GPU models and architectures; more than two devices; and the other
rows of the tested matrix above.

**int8 rows and the re-rank step** were added after the runs above and
tested separately, on the same GPU configuration, in two new trees (copies
of the sources without git metadata):

- Without the switch, in a container without network access: the build and
  the suite on one device (134 passed, 26 skipped).
- With the switch (`MAX_JOBS=48`): `setup.py` built cuVS from the submodule
  sources again (all 5288 steps) and both extensions. After the last source
  edits (comments and the wrapping of one message in the C++ files, tests)
  both extensions were built again, this time without network access and
  with that cuVS build reused, and the suite was run on one device (159
  passed, 1 skipped, which needs two devices) and on two (160 passed).
  Every test that passed before is among them. Before those last edits the
  seven tests that search int8 rows or re-rank had been run ten more times
  in a row and passed each time; that loop was not repeated.
- The self-test, built with its two commands against that build, which
  now also covers int8 for both metrics: at `dim` 64 and 80 (int8 scores
  equal to the integer sums), and at `dim` 72, where it skips int8 and
  says so.
- What the tests cover: int8 graph build and search for both metrics on
  200,000 x 64 rows and on 20,000 x 65 rows padded to 80 (results pass
  their filter, are unique, unfilled slots last, scores equal to the exact
  integer sums); one mask per query; a graph built on the float rows
  searched with the int8 rows; 65 and 72 int8 columns, uint8 rows and
  mixed row and query types rejected; the re-rank helper against exact
  search restricted to the candidates, with holes, duplicates and
  out-of-range ids among them (CPU, every build); and the module with an
  int8 table and a re-rank table.
- Recall seen on the test fixture (200,000 x 64 synthetic clustered rows
  quantized with one global scale, one mask passing 2 %, `k = 10`,
  `itopk_size = 256`, five graph builds per metric, one process): the int8
  search against exact search on the int8 rows, 1.0 for both metrics with
  a graph built on the int8 rows; 1.0 (squared L2) and 0.9984 (inner
  product) with the graph built on the float rows. Against exact search on
  the float rows the int8 results reach 0.9891 (0.9875 for inner product
  with the float-built graph); an exact search on the int8 rows reaches
  0.9891 there, so that loss is the quantization. 20 int8 candidates
  re-ranked on the float rows: 1.0. These are values of one easy synthetic
  table; they say that the int8 path works, not what recall or speed it has
  on other data.
- The benchmark with int8 rows and the re-rank helper was run afterwards;
  see "int8 rows and re-rank" under "Benchmark".
- Not run: int8 tables wider than 80 columns, a table quantized with a
  scale per row, the two README blocks under "int8 table and re-rank" as
  written, and the pip installs and rebuild checks of the list above with
  this revision.

Verify:

```python
from silvertorch.ops._load_cuvs_ops import HAS_CUVS, LOAD_ERROR
print(HAS_CUVS, LOAD_ERROR)   # True None
```

Without the switch only the default extension `silvertorch._C` is built,
which now also contains `filtering_bit_mask_to_bitset`; no cuVS code is
fetched, compiled or linked, and neither cmake nor the network is needed.
`HAS_CUVS` is `False`, `cagra_build` and `cagra_two_hop_search` are not
registered, and the cuVS tests skip. The module classes and `cagra_utils`
are there on every build.

Rebuilding:

- cuVS is not rebuilt by a later build. A stamp (`build/cuvs/cuvs.stamp`)
  records a digest of the cuVS source files that are compiled, the pin
  file, the configure command and the Python environment (`sys.prefix`);
  while they are the same the build prints "cuVS ... is up to date: not
  rebuilt" and runs no cmake. `--force` does not rebuild cuVS either. A
  change of the sources (another submodule commit, an edit under
  `third_party/cuvs`) builds again in the same build tree, where ninja
  recompiles what changed. A change of the configure command, of the pins
  or of the Python environment removes the cuVS build tree and builds all
  of cuVS again: another architecture or CUDA toolkit, a moved pin, another
  virtual environment, and also a checkout that was moved, because the
  command holds absolute paths. `MAX_JOBS` is not part of the stamp.
  Removing `build/` removes the cuVS build with it: the next build with
  the switch starts from nothing.
- What the stamp does not see: the host compiler (`CC`, `CXX`), the cmake
  version, and other environment variables that cmake reads. After such a
  change remove `build/cuvs` and build again.
- The extensions themselves are rebuilt as before: with ninja (torch's
  default when it is installed) every build recompiles the cuVS file of the
  extension and relinks both extensions, changed or not; without ninja a
  second stamp decides, which notices a rebuilt cuVS, a changed `CXX` and
  changed compile flags.
- A build without the switch after one with it, in the same tree, removes
  the cuVS extension and `_cuvs_libs/` from the build directory
  (`build/lib*/silvertorch/`), so a wheel or a non-editable install made
  then does not contain them. It does not touch the source tree: after an
  in-place or editable build, a leftover `silvertorch/_C_cuvs*.so` is still
  imported there and `HAS_CUVS` stays `True`. Delete that file and
  `silvertorch/_cuvs_libs/` to switch the extension off.

### 3. Usage example (ops)

```python
import silvertorch.ops._load_ops  # noqa: F401
import torch
from silvertorch.ops._load_cuvs_ops import HAS_CUVS, LOAD_ERROR

assert HAS_CUVS, LOAD_ERROR
device = torch.device("cuda")

# ----- A corpus: 20,000 rows, one feature ("category", 20 values) -----
N, D, B, TOP_K = 20_000, 64, 8, 10
torch.manual_seed(0)
embeddings = torch.randn(N, D, device=device)   # float32, D % 4 == 0
queries = torch.randn(B, D, device=device)

feature_ids = torch.tensor([1], dtype=torch.int32, device=device)
feature_offsets = torch.arange(N + 1, dtype=torch.long, device=device)
feature_values = torch.arange(N, dtype=torch.long, device=device) % 20

K, HASH_K = 4, 7
bloom_index, bundle_b_offsets = torch.ops.st.bloom_index_build(
    feature_ids, feature_offsets, feature_values, 32.0, K
)

# ----- One filter per query -----
expressions = [f"1:{b % 20}" for b in range(B)]
_, [plans_data, plans_offsets] = torch.ops.st.parse_expression_query_batch(
    expressions, torch.full((B,), K, dtype=torch.long), HASH_K, True, 5
)

# 1. Bloom search with the packed output: int64 (B, words), MSB-first.
mask = torch.ops.st.bloom_index_search_batch(
    bloom_index, bundle_b_offsets,
    plans_data.to(device), plans_offsets.to(device),
    K, HASH_K, False,   # return_bool_mask=False
)

# 2. Convert to the cuVS layout: int32 (B, 2 * ceil(N / 64)), LSB-first.
#    pass_counts is int64 (B,): rows that pass each mask.
bitset, pass_counts = torch.ops.st.filtering_bit_mask_to_bitset(mask, N)

# 3. Build the graph once, over the rows in the order the masks use.
graph = torch.ops.st.cagra_build(embeddings, "inner_product")   # int32 (N, 64)

# 4. Search. scores float32 (B, TOP_K), indices int32 (B, TOP_K), best first.
scores, indices = torch.ops.st.cagra_two_hop_search(
    embeddings, graph, queries, TOP_K, "inner_product", bitset, itopk_size=256
)

# One mask shared by the whole batch: a single bitset row and an index of zeros.
shared = bitset[:1].contiguous()
scores, indices = torch.ops.st.cagra_two_hop_search(
    embeddings, graph, queries, TOP_K, "inner_product", shared,
    filtering_bit_index=torch.zeros(B, dtype=torch.long, device=device),
    itopk_size=256,
)
```

### 4. Usage example (module)

Continuing from the example above (`embeddings`, `queries`, `mask`):

```python
from silvertorch.modules import (
    CagraTwoHopSearchModule,
    CagraTwoHopSearchModuleBuilder,
)

module: CagraTwoHopSearchModule = (
    CagraTwoHopSearchModuleBuilder("inner_product")
    .set_embeddings(embeddings)       # any width: rows are zero-padded to a 16-byte multiple
    .set_graph_build_params(graph_degree=64, intermediate_graph_degree=128)
    .set_search_params(itopk_size=256)
    .set_scan_below_pass_count(200)   # your threshold; there is no default
    .set_device(device)
    .build()                          # builds the graph; or pass one with .set_graph(graph)
)

# The module takes the int64 SilverTorch mask (the Bloom output) directly.
scores, indices, use_scan = module(queries, TOP_K, mask)
```

`use_scan` is a bool `(B,)` routing hint: True where the query's mask passes
fewer than `scan_below_pass_count` rows. The module always runs the graph
search for the whole batch and never calls the scan, because the scan needs
IVF inputs that the module does not hold. To route, run `fused_kmean_ann` for
the flagged queries on the same mask rows and overwrite their output rows.
The block below is a sketch with placeholder inputs: unlike the examples
above it was not run as written.

```python
rows = use_scan.nonzero().flatten()
if rows.numel() > 0:
    # Your IVF inputs: cluster_offsets, the probed cluster_ids / cluster_length
    # per query, max_tensor_size_per_row, and the scan table and queries. The
    # scan table must hold the rows in the same order as the graph and the masks.
    scan_scores, scan_indices = torch.ops.st.fused_kmean_ann(
        cluster_offsets, cluster_ids[rows], cluster_length[rows],
        scan_embeddings, scan_queries[rows], max_tensor_size_per_row,
        mask[rows],                   # one int64 mask row per routed query
    )
    # The scan output is wide and unsorted: take the top k before overwriting.
    top = scan_scores.float().topk(min(TOP_K, scan_scores.size(1)), dim=1)
    picked = scan_indices.gather(1, top.indices)
    width = picked.size(1)
    unfilled = torch.finfo(torch.float32).min     # the graph search's mark for inner product
    scores[rows] = unfilled
    indices[rows] = -1
    scores[rows, :width] = top.values.masked_fill(picked < 0, unfilled)
    indices[rows, :width] = picked
```

With a `filtering_bit_index`, gather one mask row per routed query
(`mask[filtering_bit_index[rows]]`), or pass the `torch.unique(...,
return_inverse=True)` rows with the inverse as the scan's index: the scan
needs at least as many queries as mask rows. The scan returns dot products;
for an `"l2"` module, convert them before mixing them with the squared L2
distances of the graph search.

**int8 table and re-rank.** The search runs on int8 rows and returns more
rows than needed; a second step re-scores them on the float rows. Continuing
from the ops example (`embeddings`, `queries`, `bitset`):

```python
from silvertorch.ops.cagra_utils import (
    pad_rows_for_cagra, quantize_to_int8, rerank_candidates,
)

# A test and benchmark aid, not a production quantizer: one global scale,
# q = round(x * scale) clamped to [-127, 127].
int8_rows, scale = quantize_to_int8(embeddings)
int8_queries, _ = quantize_to_int8(queries, scale=scale)   # the rows' scale
int8_rows = pad_rows_for_cagra(int8_rows)         # int8 needs D % 16 == 0
int8_queries = pad_rows_for_cagra(int8_queries)

int8_graph = torch.ops.st.cagra_build(int8_rows, "inner_product")
CANDIDATES = 2 * TOP_K                            # your choice; no default
_, candidates = torch.ops.st.cagra_two_hop_search(
    int8_rows, int8_graph, int8_queries, CANDIDATES, "inner_product", bitset,
    itopk_size=256,
)
# float32 scores of the float rows, best TOP_K of the candidates.
# scores float32 (B, TOP_K), indices int64 (B, TOP_K).
scores, indices = rerank_candidates(
    embeddings, queries, candidates, TOP_K, "inner_product"
)
```

The module does the same when it is given a re-rank table:

```python
module = (
    CagraTwoHopSearchModuleBuilder("inner_product")
    .set_embeddings(int8_rows)                    # padded to 16-byte rows if needed
    .set_rerank(embeddings, candidates=CANDIDATES)
    .set_search_params(itopk_size=256)
    .set_device(device)
    .build()
)
scores, indices, use_scan = module(
    int8_queries, TOP_K, mask, rerank_queries=queries
)
```

Both blocks were run as written, after the ops and module examples above, on
one B200: every query's result equalled the exact filtered top 10.

### 5. Contracts

**Masks.** Two layouts exist, and the two engines read different ones:

| | SilverTorch `filtering_bit_mask` | cuVS `filtering_bitset` |
|---|---|---|
| dtype, shape | int64 `(M, W)` | int32 `(M, W32)` |
| row `i` passes when | bit `63 - (i % 64)` of word `i // 64` is set (MSB-first) | bit `i & 31` of word `i >> 5` is set (LSB-first, words read as uint32) |
| width | `W * 64 >= N`; Bloom output is padded to a multiple of 2048 rows and its padding bits are not constant | `W32 >= ceil(N / 32)`; bits at positions `>= N` should be 0 |
| produced by | `bloom_index_search_batch(..., return_bool_mask=False)` | `filtering_bit_mask_to_bitset` |
| read by | `fused_kmean_ann` (GPU), `CagraTwoHopSearchModule` | `cagra_two_hop_search` |

- `filtering_bit_mask_to_bitset(filtering_bit_mask, num_docs)` reverses the
  bits of each 64-bit word and stores it as two little-endian 32-bit words.
  It returns `bitset`, int32 `(M, 2 * ceil(num_docs / 64))` with every bit at
  a position `>= num_docs` cleared, and `pass_counts`, int64 `(M,)`. It is a
  copy: the int64 mask stays valid for the scan.
- `cagra_two_hop_search` accepts a bitset from any source in the cuVS layout.
  It rejects an int64 tensor, a row narrower than `ceil(N / 32)` words and an
  out-of-range `filtering_bit_index`.
- Rows are shared through `filtering_bit_index`, int64 `(B,)`: query `b` uses
  bitset row `filtering_bit_index[b]`. Without it there is one row per query.
- Mask bit `i` and the returned ids are row positions. The graph, the
  embedding table and the masks must share one row order. A graph built over
  another order is relabelled once: with `perm[new] = old`,
  `graph_new = inv_perm[graph_old[perm]]`.

**Rows.**

- `embeddings` and `queries` are float32, float16 or int8, contiguous, of
  the same dtype and width, on one CUDA device. `1 <= N < 2^31`. Nothing is
  cast: float queries with an int8 table are rejected.
- Row bytes must be a multiple of 16: `D % 4 == 0` for float32, `D % 8 == 0`
  for float16, `D % 16 == 0` for int8 (65 columns become 68, 72 and 80).
  Other widths are rejected, not padded. Zero-pad rows and
  queries with `silvertorch.ops.cagra_utils.pad_rows_for_cagra`; zero columns
  change neither metric.
- The data pointer of `embeddings` must be 16-byte aligned. A table that
  starts its allocation, or a row slice of one, is; a view at an odd storage
  offset is not, and `.clone()` fixes it. `pad_rows_for_cagra` and the
  builder do both the padding and the clone.
- The ops borrow the tensors for one call and keep nothing.

**int8 rows and re-rank.**

- `cagra_build` and `cagra_two_hop_search` accept int8 rows (signed; uint8
  is rejected) for both metrics. The values are used as they are: the ops
  know no scale, divisor or offset. `fused_kmean_ann`'s `divisor_for_int8`
  and `per_embedding_scale` have no counterpart here.
- Scores for int8 rows are float32 in raw integer units: the dot product of
  the int8 values (descending) or their squared L2 distance (ascending). A
  float32 holds integers exactly up to 2^24; a sum can exceed that above
  roughly 258 columns for squared L2 and 1024 for the dot product, and then
  the returned score is rounded. The widths tested here are 64 and 80,
  where the scores equalled the integer sums.
- The ranking is that of the int8 values. With one scale for all rows it is
  the ranking of the rounded vectors. If rows were quantized with a scale
  per row, the walk compares raw sums and does not apply the scales:
  such a table gives another order here than under the scan with
  `per_embedding_scale`. A re-rank on full-precision rows restores the
  order only among the rows that were returned.
- `fused_kmean_ann` ranks int8 rows by dot product only. The graph search
  also offers squared L2 on int8 rows; pick the metric the graph was built
  for.
- Queries must be int8 and quantized by the caller. For `"l2"` use the
  scale of the rows; for `"inner_product"` any positive scale per query
  gives the same ranking.
- The graph is row positions only. A graph built on float rows can be
  searched with the int8 rows of the same table in the same order, and the
  other way round (the tests do the first).
- `cagra_utils.rerank_candidates(embeddings, queries, candidates, k,
  metric)` is the re-rank step: plain torch, any device, not part of the
  search op. `embeddings` is the full-precision table (float32 or float16)
  in the row order of the ids, `queries` are the float queries, `candidates`
  is an integer `(B, C)` tensor from either engine: the `C` results of
  `cagra_two_hop_search`, or the ids of the top `C` scores of a
  `fused_kmean_ann` scan. Slots holding `invalid_index_value` or an id
  outside `[0, N)` are skipped wherever they are, and an id that occurs
  twice in a row is scored once. It returns float32 scores and int64 ids
  `(B, k)`, best first by float32 scores of that table (dot product
  descending, squared L2 ascending); unfilled slots come last with
  `invalid_index_value` and `-inf` / `+inf`. It applies no filter: the
  candidates already passed it.
- For the graph search the candidate count `C` is the op's `k`, so it has
  the same bounds, `32 * max(search_width, ceil(itopk_size / 32))` and 1024.
- The module re-ranks when it has a re-rank table
  (`CagraTwoHopSearchModuleBuilder.set_rerank(table, candidates=C)` or
  `module.set_rerank_embeddings`). It then searches for `max(k, C)` rows and
  returns the best `k` in the op's output contract (int32 ids, `-FLT_MAX` /
  `+FLT_MAX` in unfilled slots). The table is a third buffer,
  `rerank_embeddings`, that exists only when set; it is not padded. With an
  int8 search table, pass the float queries as `rerank_queries`.
- `cagra_utils.quantize_to_int8` exists for the tests and the benchmark. It
  is not taken from any production system; this repository does not contain
  a quantizer, a production divisor or scale, a production candidate count,
  or any code that re-ranks scan results (no module calls
  `fused_kmean_ann`). Those are choices of the caller.

**Output**, next to `fused_kmean_ann`:

| | `fused_kmean_ann` | `cagra_two_hop_search` |
|---|---|---|
| Shape | `(B, max_tensor_size_per_row rounded up to 32)` | `(B, k)` |
| `indices` | int32 row positions, pad `invalid_index_value` | same |
| `scores` dtype | embedding dtype (int32 for int8) | float32 always |
| `scores` meaning | dot product (int8: the integer sum, or float16 after `divisor_for_int8` / `per_embedding_scale`) | `"inner_product"`: dot product, descending. `"l2"`: squared L2 distance, ascending. int8 rows: the integer sum as float32, unscaled |
| Order in a row | unsorted, holes on GPU | best first; filled slots form a prefix |
| Unfilled slot | `invalid_index_value`, dtype minimum | `invalid_index_value`; score `-FLT_MAX` (inner product) or `+FLT_MAX` (l2) |
| Exactness | exact over probed clusters | approximate; varies run to run (about ±0.005 recall in the runs here) |
| Duplicates | possible | none |
| Mask | int64 MSB-first; width and index unchecked on GPU | int32 LSB-first; width and index range checked |
| Fewer than k pass | holes | found rows first, then unfilled slots |
| Mask rows with an index | needs `B >= M` | any `M >= 1` |
| Devices | CPU reference and CUDA | CUDA only |
| Completion | asynchronous | all cuVS work has completed when the op returns |

**Completion.** `cagra_build` and `cagra_two_hop_search` are synchronous:
they wait for the CUDA stream that is current at the call, run cuVS on its
own stream, and return when that work has completed. Inputs written on any
other stream must be complete before the call, as for any torch op.

**Parameters.**

- `1 <= k <= 32 * max(search_width, ceil(itopk_size / 32))`. Raise
  `itopk_size` for a larger `k`. `search_width` acts only through this
  maximum: it has no effect below `ceil(itopk_size / 32)`.
- `k <= 1024` as well, whatever `itopk_size` is: the last merge step of this
  cuVS search mode has no kernel for more, and a larger `k` fails with a cuVS
  error ("topk must be lower than or equal to 1024"). The op does not check
  this itself. The limit also applies to a candidate count for a re-rank.
- A call must satisfy `B * k < 2^32` and
  `max(search_width, ceil(itopk_size / 32)) * min(B, 65535) <= 2^27`. cuVS
  computes positions in 32 bits beyond that, so the op rejects such a call:
  split the batch.
- The graph degree must be in `[1, 224]`. `cagra_build` needs
  `graph_degree <= intermediate_graph_degree <= N - 1`.
- `metric` is `"inner_product"` or `"l2"` and must be the metric the graph
  was built for.

### 6. Known limits

The timings and recall figures quoted in this section were measured with
the earlier revision of this branch (cuVS built by hand outside `setup.py`,
same commits); see "What was tested".

- The search is approximate and not deterministic: results vary from run to
  run. About ±0.005 recall was seen in the tests and benchmark runs here;
  that is an observation on those data sets, not a bound.
- `itopk_size = 64` is cuVS's default, not a recall claim. Measure recall on
  your data and filters.
- Very narrow filters, below roughly one passing row in
  `graph_degree * graph_degree` rows, cannot leave their random seed rows.
  Route them to the scan with a threshold you set (`scan_below_pass_count`);
  no default is claimed. When the passing rows are spread uniformly over the
  table at a rate not far above that, the search converges slowly and needs
  a much larger `itopk_size` for the same recall. Recall can depend strongly
  on `itopk_size` above that range too: in the benchmark below, with filters
  that pass about 2 % of the rows, it is 0.85 at 256 and 0.98 at 1024.
- Bloom masks are candidate sets: false positives pass through, and plans
  with `NOT` can also lose true matches. The search returns rows that pass
  the mask it was given.
- cuVS allocates device memory outside PyTorch's allocator; no RMM pool is
  set up. Call `torch.cuda.empty_cache()` before `cagra_build`. Each search
  call makes a small device allocation whose cost depends on the state of
  the process (the benchmark below reports it).
- The first search of each kernel variant links its kernels at run time:
  about 2 s with a cold NVIDIA compute cache (`~/.nv/ComputeCache`), tens of
  milliseconds in later processes that share the cache. A new metric, dtype
  or `itopk_size` can be a new variant.
- Calls on one device are serialised.
- More than one CUDA device in one process was run on two B200s only: the
  two-device test (a search on device 0, a graph build and a search on
  device 1, then device 0 again) passes there. Two threads searching one
  device each at the same time were tried once, outside the test suite (300
  calls per device, correct results). Other GPU pairs and more than two
  devices were not run.
- Row order can matter for latency at large `itopk_size`, in a case whose
  cause is not diagnosed. It was seen on the benchmark's 200,000-row
  synthetic default, where the rows are in IVF-list order and the filters
  are made of several whole lists: calls at `itopk_size >= 512` were measured
  at 2-60 ms per 64-query batch instead of about 1.3 ms. On that table it
  did not happen with random masks, a filter of a single list, or rows in no
  particular order, and it reproduced through a direct cuVS caller, so it is
  behaviour of the cuVS search and not of the op. It was not seen on the
  46,499,330-row set of the benchmark below: with that table, graph and masks in
  IVF-list order, 64-query calls took 0.696 and 1.335 ms (one shared mask)
  and 0.714 and 1.370 ms (one mask per query) at `itopk_size` 256 and 1024,
  against 0.691 and 1.253 ms and 0.742 and 1.422 ms in dataset order. That
  check was one process per mask mode with exact masks, in an earlier
  session than the results table below, and `itopk_size` 1024 was the
  largest value run in that order. There is no rule yet for which rows and
  filters show the slow calls. Routing flagged queries to the scan (module
  usage above) needs the table in IVF-list order: measure on your rows and
  filters before raising `itopk_size`.
- CUDA only; float32, float16 and int8 rows (no uint8); inner product and
  squared L2; no cosine; no unfiltered search (an all-ones bitset row
  expresses it).
- int8: what was run is the test suite, the self-test (200,000 x 64 and
  20,000 x 65 synthetic rows quantized with one global scale; see "What was
  tested") and the benchmark on one synthetic table ("int8 rows and
  re-rank" under "Benchmark"). On that table the int8 ranking alone stops
  near recall 0.92 for both engines, whatever `itopk_size` or probe count;
  a re-rank on float rows is needed to go beyond it. Recall of an int8 walk
  on a table quantized from real embeddings, with or without re-rank, was
  not measured, and neither was any quantizer other than one global scale.
- cuVS may log warning lines of its own.
- Known upstream inconsistency: the CPU reference of `fused_kmean_ann` reads
  masks LSB-first, unlike its GPU path and the Bloom ops. The GPU
  (MSB-first) order is the contract here.

### 7. Benchmark

```bash
python silvertorch/ops/csrc/tests/cagra_two_hop_bench.py
```

One process, both engines as torch ops: Bloom masks fed to
`cagra_two_hop_search` and to `fused_kmean_ann`. Without arguments it makes a
synthetic clustered table (200,000 x 64), an IVF and a CAGRA graph over the
same row order. It prints JSON lines with per-stage times (`bloom_ms`,
`convert_ms`, `cagra_ms`, `scan_ms`), recall against exact filtered search
under the same masks, and recall and latency per pass-rate bucket, which is
the data for choosing `scan_below_pass_count`. `--help` lists every option;
`--engines scan` runs without the cuVS extension.

All figures of this section, except those under "int8 rows and re-rank" at
its end, were measured with the earlier revision of this branch, in which
the same cuVS commit with the same dependency commits was built by hand
outside `setup.py`. Of those, only the four rows with exact masks of the
results table were measured again with a cuVS that `setup.py` built (see
"int8 rows and re-rank").

The synthetic default is the layout in which the slow calls described
under "Known limits" were seen (rows in IVF-list order, masks made of whole lists): one run
measured `cagra_ms` 0.69, 0.88 and 14.5 at `itopk_size` 64, 256 and 1024. Do
not read its `itopk_size` 1024 row as typical; `--labels 256` (one list per
mask) does not show the jump.

**A dataset on disk.** `--data DIR --filter-set NAME` reads rows, queries
and filters from a directory (`manifest`, `vectors.f32`,
`filters/<NAME>/{queries.f32, filters.u32, query_filter.u32}`) instead of
generating them. The rows are then searched as float16 and the metric is the
manifest's, unless `--dtype` or `--metric` say otherwise. The masks are the
exact filters, packed once, and the Bloom stage is reported as not measured;
`--bloom-period P` builds a Bloom index instead and times its search: the
feature is the row id modulo `P`, and a query's plan is the OR of the
residues set in the first `P` bits of its filter. `--graph-raw FILE` loads
a graph instead of calling `cagra_build`: FILE holds a little-endian uint32
`(rows, G)` array in dataset row order, `--graph-degree` is `G`, and
`--graph-offset` is the byte position of the array when FILE has a header
(a serialized cuVS index, for example; the default is 0). The layout of the
directory (file names, dtypes, shapes, bit order of the filters and the
optional truth files) is described at the top of the script.

```bash
python silvertorch/ops/csrc/tests/cagra_two_hop_bench.py \
    --data DIR --filter-set NAME --graph-raw FILE --graph-degree 32 \
    --nlist 8192 --ivf-cache ivf.pt --nprobe 512 --rescore-slack 1.0 \
    --ids-to-host --reps 3
```

| Option | Default | Effect |
|---|---|---|
| `--cagra-order {cluster,original}` | `cluster` for synthetic data, `original` with `--data` | Row order of the CAGRA table, its graph and its masks, and the id space every result is judged in. See below. |
| `--ivf-cache PATH` | none: k-means runs in the process | Loads the IVF's centroids and row permutation from `PATH` when the file exists and writes them there otherwise, so that several processes scan the same lists. The file records the seed and a checksum of sampled rows; a file written for other rows, another `--seed` or another `--nlist` stops the run. It is read with `torch.load`: use only files you trust. |
| `--mask-rows-per-call M` | unset: `--mask-sharing` decides (one row per query, or one per batch with `shared`) | `M` mask rows per call: every `batch / M` consecutive queries use the mask of the first of them. `M` must divide `--batch`. |
| `--rescore-slack S` | unset: no re-score | Scan only: the top `k * (1 + S)` candidates are re-ranked by exact float32 scores, inside `scan_ms`. |
| `--ids-to-host` | off | The search stage of both engines also copies the result ids to the host. |

**Row order.** The scan needs the rows sorted by IVF list (`cluster`
order). With `--cagra-order cluster` the CAGRA table, graph and masks use
that order too: both engines read one mask tensor and return one id space,
and a `--graph-raw` graph is relabelled. With `--cagra-order original`,
which is the default with `--data`, the CAGRA table, its graph and its
masks stay in the dataset's row order, the order a `--graph-raw` graph was
built in, and results are judged in dataset row ids. The scan keeps its own
table and masks in cluster order and maps its positions back to dataset rows
inside `scan_ms`. With Bloom masks there is then one Bloom index per order,
searched with the same parsed plans. The `masks` record counts the rows on
which the masks of the two orders differ (`mask_order_mismatch_rows`), and
the script stops when that is not 0. With `--data`, `--engines cagra` and
the `original` order no IVF is built.

**Records.** Each line has a `record` field: `setup`, `masks`, `truth`,
`result` (one per engine and `itopk_size` or probe count) or `skipped`. A
`result` gives each stage as `<stage>_ms` (median over the timed calls),
`<stage>_ms_p99`, `<stage>_ms_mean` and `<stage>_ms_per_call` (one value per
batch; calls differ when their filter plans differ in length), `qps_search`
(queries over the search stage alone) and `qps_end_to_end` (queries over
all timed stages of the engine: Bloom search when it is measured, mask
conversion for the graph search, and the search). `recall` is against exact
search under the masks the engines received. With a dataset directory there
can be a second truth, the exact answers under the exact filters: read from
the filter set's `truth-k<K'>.i64` or `truth-k<K'>-b<batch>.i64` file with
the smallest `K' >= k` (its first `k` columns are used) when there is one
and results are in dataset row ids by the manifest's metric, otherwise
computed when the masks come from a Bloom index. `recall_exact_filter` is the recall
against it; a result that passes a Bloom mask but fails the exact filter is
a miss there, and with Bloom masks `failing_exact_filter` counts such
results. The `truth` record says how far the two truths agree
(`reference_overlap`; 1 for exact masks).

**Results on 46,499,330 rows.** Measured with the earlier revision (cuVS
built by hand, see the top of this section), not with the build that
"Build switch" describes. These figures are one synthetic data set,
one family of filters, one graph and one GPU model; they are not a general
comparison of the two engines. The data set, its filters and its graph are
not distributed, so the table cannot be reproduced from this repository.

Synthetic rows (46,499,330 x 65), a graph of degree 32 that had been built
with cuVS CAGRA for squared L2 and was read out of a serialized cuVS index
file with `--graph-raw` and `--graph-offset`, an IVF of 8192 lists, and 256
queries whose filters pass 0 to 5 % of the rows (median 2.2 %, 3 of them
empty). The command is the one above plus `--graph-offset` and `--seed 7`,
with `--k 10 --itopk 256 1024 2048` for the rows with exact masks and
`--bloom-period 9862 --mask-rows-per-call M --k 10 --itopk 256 1024` for the
Bloom rows. The IVF lists were not built by these runs: `--ivf-cache` named
a file that an earlier version of the benchmark had written with the same
k-means settings (8192 lists, 2,000,000 sampled rows, 12 iterations, seed
7). That file has no seed or checksum record, so the script took it on its
shapes alone. With lists that the script builds itself (the command above
as written, on a new `--ivf-cache` file), one run measured scan recall
0.9937 at 8.3k q/s, against 0.9885 at 8.2k q/s in the table.

One B200, float16 rows, squared L2,
batches of 64 queries, `k = 10`, matmul warm-up on, ids copied to the host;
the first call is excluded, a process times 12 calls (4 batches, 3 passes),
and each value is the median of three processes. The graph search runs on
the float16 rows without re-scoring; the scan probes 512 lists and re-ranks
with float32 scores (`--rescore-slack 1.0`); recall of both is against exact
search over the float32 rows under the exact filters. `M` is the number of
mask rows per call (64: one per query). "search" is `qps_search`, "end to
end" is `qps_end_to_end`.

| Masks | `M` | Engine | `itopk_size` / probes | Recall | q/s | q/s over |
|---|---|---|---|---|---|---|
| exact | 64 | two-hop | 256 | 0.8482 | 85.6k | search |
| exact | 64 | two-hop | 1024 | 0.9806 | 43.3k | search |
| exact | 64 | two-hop | 2048 | 0.9960 | 37.9k | search |
| exact | 64 | IVF scan + re-score | 512 | 0.9885 | 8.2k | search |
| Bloom | 1 | two-hop | 256 | 0.8207 | 13,717 | end to end |
| Bloom | 1 | two-hop | 1024 | 0.9629 | 12,197 | end to end |
| Bloom | 1 | IVF scan + re-score | 512 | 0.9754 | 5,556 | end to end |
| Bloom | 8 | two-hop | 256 | 0.8160 | 1,976 | end to end |
| Bloom | 8 | two-hop | 1024 | 0.9602 | 1,934 | end to end |
| Bloom | 8 | IVF scan + re-score | 512 | 0.9812 | 1,625 | end to end |
| Bloom | 64 | two-hop | 256 | 0.8482 | 257 | end to end |
| Bloom | 64 | two-hop | 1024 | 0.9806 | 256 | end to end |
| Bloom | 64 | IVF scan + re-score | 512 | 0.9874 | 250 | end to end |

Do not read the ratio of two-hop to scan in this table as a ratio of the two
searches. The scan op returns every score it computed, and the benchmark
picks the candidates from them with `torch.topk`, which takes most of the
scan's time. "int8 rows and re-rank" below compares the engines at matched
recall and gives the scan's time without that step too.

The rows with exact masks time the search alone: no Bloom search, and the
mask conversion is outside `qps_search`; with the conversion of the 64 mask
rows of each call included, the three two-hop rows are 69.6k, 38.8k and
34.4k q/s. Without the warm-up (`--no-warm`, two-hop engine alone) their
`qps_search` was 70.7k, 39.0k and 34.8k q/s: at `itopk_size` 256 a call
takes 0.90 ms instead of 0.73 ms, a difference of the size of the small
allocation described under "Known limits" (about 150 us against 4.5 us).

The Bloom plan of a query in this set is an OR over the residues of its
filter (`--bloom-period 9862`). The time of the Bloom search grows with the
number of mask rows: on average 3.9, 31.5 and 248 ms per call at `M` = 1, 8
and 64. With one mask row per query (`M` = 64) the Bloom search is more
than 99 % of the two-hop call and about 97 % of the scan call, and both
engines end near 250 q/s.

The two-hop end-to-end rows also include the mask conversion
(`convert_ms`). In these runs, called right after the Bloom search on masks
of 46,499,330 rows, it took 0.029 ms at `M` = 1, 0.043 to 0.049 ms at `M` =
8 and 0.17 to 0.18 ms at `M` = 64 (median of the 12 timed calls of a
process; range over the three processes and both `itopk_size` values):
under 1 % of the Bloom search plus the graph search at every `M`, and at
`M` = 64 about a fifth of the graph search at `itopk_size` 256.

**int8 rows and re-rank.** The figures above compare a float16 graph search
without re-ranking with a float32 re-scored scan. The runs of this
subsection put both engines on int8 rows with the same re-rank step. They
were made later, on the same GPU model, table, filter set and IVF file,
with the cuVS that `setup.py` built:

```bash
python silvertorch/ops/csrc/tests/cagra_two_hop_bench.py \
    --data <dir> --filter-set <name> --dtype int8 --metric <metric> \
    --rerank-candidates 10 20 --itopk 1024 2048 --nprobe 384 1024 \
    --graph-raw <file> --graph-offset <bytes> --graph-degree 32 \
    --nlist 8192 --ids-to-host --reps 3      # and --scan-divisor 64
```

The four rows with exact masks of the table above were run again from this
tree first and came out as before (two-hop 0.850, 0.981 and 0.996 at 85.2k,
43.6k and 37.6k q/s; scan 0.989 at 8.2k q/s).

What the script does with `--dtype int8` is a set of choices of the
benchmark, none of them taken from a production system (this repository
contains no quantizer, divisor, candidate count or re-rank of scan results):

- Rows are `round(x * scale)` clamped to `[-127, 127]` with one global scale
  (`127 / max|x|`, 200.8 on this table; no value was clipped). The graph
  search gets them padded to 80 columns, the scan to 96. Queries are int8
  as well.
- `fused_kmean_ann` ranks int8 rows by dot product only. The rows of this
  table have unit norm, so the dot-product order and the L2 order of the
  float rows are the same (the two exact truths agree on every query); on
  other rows they are not, and a dot-product scan is then not an L2 search.
- The existing graph (built on the float16 rows by squared L2) is searched
  with the int8 rows. On the first 2,000,000 rows, graphs built on the int8
  rows gave the same recall within the spread of three builds.
- `--rerank-candidates C`: the graph search is called with `k = C`, the scan
  keeps its top `C` by scan score, and `cagra_utils.rerank_candidates`
  re-ranks them to `k = 10` on the float32 rows, the same call for both
  engines, as its own timed stage. Recall is against exact filtered search
  on the float32 rows.
- `--scan-divisor 64` makes the scan return float16 scores; without it the
  scores are exact int32 sums, over which `torch.topk` is slower.
- `--metric` decides how the graph search compares int8 rows (dot product or
  squared L2), which centroids the scan probes (largest dot product or
  nearest by L2) and the metric of the re-rank and of the truth; the scan
  ranks by int8 dot product either way. The two-hop column below is from
  the `inner_product` runs and the scan columns from the `l2` runs, the
  better configuration of each scan. The graph search by int8 squared L2
  reached the same recall after the re-rank (0.981 and 0.997 at
  `itopk_size` 1024 and 2048) at the same speed within the spread; the
  scan with the dot-product probe needed more lists (0.977 at 512, 0.987
  at 768, 0.992 at 1024).

Medians of three processes, batches of 64 queries, one mask per query,
exact masks, `C = 20` (`C = 10`: no re-rank stage). The two-hop column
includes the mask conversion and the re-rank; the scan columns include the
re-rank. The scan probes the nearest centroids by L2 and its two columns
are float16 scores (divisor 64) and int32 scores:

| Recall@10 | two-hop: `itopk_size`, q/s | scan, float16 scores: probes, q/s | scan, int32 scores: probes, q/s | scan floor, q/s |
|---|---|---|---|---|
| 0.98 | 1024: 0.981, 30.5k | 384: 0.979, 10.2k | 384: 0.980, 7.1k | 28.9k |
| 0.988 | 1536: 0.988, 35.1k | 512: 0.988, 8.4k | 512: 0.988, 5.8k | 25.0k |
| 0.997 | 2048: 0.997, 28.2k | 1024: 0.996, 5.0k | 1024: 0.997, 3.3k | 17.5k |
| 0.998 | 4096: 0.998, 20.1k | 1536: 0.998, 3.6k | 1536: 0.999, 2.3k | 14.4k |
| 0.918, no re-rank | 2048: 0.919, 35.5k | 1536: 0.918, 3.7k | 1024: 0.918, 3.3k | 15.7k |

Read the table with these limits:

- Between 62 and 85 % of a scan call in this benchmark is `torch.topk` over
  the op's unsorted score matrix (64 rows of 3 to 18 million scores), not
  the scan op. The script selects the top rows that way because no module
  of this repository consumes `fused_kmean_ann` output; a caller with
  another selection step gets other scan figures. The sources contain one
  such step, `is_topk` (`silvertorch/ops/csrc/is_topk.cpp`, `is_topk.cu`: it
  marks the top `k` scores of each row of a float score matrix), but
  `setup.py` does not build it, and it was not built or timed here. "Scan
  floor" is the centroid probe, the op and the re-rank alone, from a
  separate one-process timing of the op (made with the dot-product probe;
  the lists probed by L2 differ slightly): no scan can be faster, since the
  scores must be read at least once, and it is not a measurement of any
  scan. So the graph search
  was between 1.1 and 1.6 times (against the floor) and 3 to 9 times
  (against the scan as measured) faster at recall 0.98 to 0.998.
- Without a re-rank both engines stop near 0.92 on these int8 rows (graph
  search 0.788, 0.908, 0.919 at `itopk_size` 256, 1024, 2048; scan 0.865,
  0.912, 0.920 at 128, 512, 2048 probes). Re-ranking 20 candidates brings
  the graph search to 0.838, 0.981, 0.997, the values of the float16 graph
  search without re-ranking (0.850, 0.981, 0.996) except at 256.
  Re-ranking 50 or 100 candidates instead of 20 gave the scan nothing; for
  the graph search the small gain at `itopk_size` 256 also appears on
  float16 rows, where the re-rank changes no order, so it comes from the
  larger `k` of the search call.
- The re-rank stage took 0.37 to 0.45 ms per call of 64 queries for 20, 50
  and 100 candidates alike: a third of a two-hop call at `itopk_size` 256
  (84.9k q/s without it and without the mask conversion, 52.5k with it).
- int8 did not change the speed of the graph search (84.9k, 44.1k, 39.3k
  q/s at `itopk_size` 256, 1024, 2048 against 84.9k, 43.8k, 37.5k on
  float16 rows, search stage alone). `itopk_size` 1536 was faster than 1024
  in every process (1.17 ms against 1.45 ms per call); see the known limit
  on slow calls.
- Device memory, tensor sizes: int8 table 3,547 MiB (graph search) or 4,257
  MiB (scan) against 6,385 MiB and 8,514 MiB for float16; the graph 5,676
  MiB; the float32 re-rank table 11,529 MiB. The int8 table with the graph
  and a float32 re-rank table on the device (20,752 MiB) is larger than the
  float16 table with the graph (12,061 MiB), which reaches the same recall
  without a re-rank.
- Not run: a graph built on int8 rows at full size, a float16 re-rank
  table, a scale per row (`per_embedding_scale`), other quantizers or
  divisors, Bloom masks with int8 rows, `k` other than 10, batches other
  than 64, real embeddings.

### 8. Troubleshooting

**`HAS_CUVS` is `False`.** Read `LOAD_ERROR`. `None` means the extension was
not built: rebuild with `SILVERTORCH_WITH_CUVS=1`. Otherwise the
extension was built but does not load, and `LOAD_ERROR` holds the import
error of `silvertorch._C_cuvs`. In that state the module raises "the cuVS
extension was built but cannot be used: ...", and the cuVS tests and
`test_oss_imports` fail instead of skipping.

**`libcuvs.so: cannot open shared object file`** (in `LOAD_ERROR`). The
directory `silvertorch/_cuvs_libs/` is not beside the extension file
`silvertorch/_C_cuvs*.so`, which looks for the cuVS libraries only there:
the extension was copied without it, or the directory was deleted. Rebuild
with the switch, or copy the directory from `build/cuvs/prefix/lib` (all
`lib*.so` files except `libcuvs_c.so`).

The build stops with one of these sentences:

**`SILVERTORCH_CUVS_PREFIX is no longer supported`.** The variable of
earlier revisions is set in the environment. Unset it and build with
`SILVERTORCH_WITH_CUVS=1`.

**`SILVERTORCH_WITH_CUVS='...' is not understood`** (or the same about
`SILVERTORCH_CUVS_ANY_COMMIT`). Use `1` or `0`.

**`SILVERTORCH_WITH_CUVS is set but CUDA_HOME is not`.** torch found no CUDA
toolkit: set `CUDA_HOME` (step 2.1 of "Installation").

**`third_party/cuvs_pinned_versions.json ... is missing`.** The copy of the
repository is incomplete: take the file from the branch.

**`the cuVS sources are not in third_party/cuvs and could not be fetched`.**
The submodule is empty and the build could not fill it: the tree is not a
git clone, or git or the network is missing. Build from a git clone and run
`git submodule update --init third_party/cuvs`.

**`third_party/cuvs is at commit ... but this repository records ...`.**
The submodule was not updated after the recorded commit moved, or another
commit was checked out in it. Run
`git submodule update --init third_party/cuvs`, or set
`SILVERTORCH_CUVS_ANY_COMMIT=1` to build what is checked out.

**`cmake 4.3 or later is needed to build cuVS`**, or
**`ninja is needed to build cuVS`**. `pip install cmake ninja` installs
both into the Python environment.

**`cannot turn TORCH_CUDA_ARCH_LIST entry '...' into a CUDA architecture`.**
The entry is a name, not a number such as `10.0`. Set
`SILVERTORCH_CUVS_CUDA_ARCH` to a `CMAKE_CUDA_ARCHITECTURES` value, for
example `100-real`.

**`the cmake configure step of cuVS failed`** (or `the build of cuVS`, or
an install step). The output of cmake is above the sentence. The configure
step needs network access for its dependencies. After a change of the host
compiler (`CC`, `CXX`), which the build does not notice, remove
`build/cuvs` and build again.

**`... cuVS needs a multiple of 16 bytes`** or **`embeddings data pointer is
not 16-byte aligned`.** Pass the table and the queries through
`silvertorch.ops.cagra_utils.pad_rows_for_cagra`, or use the module builder.

**`filtering_bitset must be int32 ...`.** An int64 SilverTorch mask was
passed to the search op: convert it with
`torch.ops.st.filtering_bit_mask_to_bitset` first.

**`Could not run 'st::cagra_two_hop_search' with arguments from the 'CPU'
backend`.** The cuVS ops have CUDA kernels only: move the tensors to a CUDA
device.

---

## Troubleshooting

**`The detected CUDA version (X.Y) mismatches the version that was used to compile PyTorch (A.B)`**
Your `nvcc` (from `CUDA_HOME` / `PATH`) does not match the CUDA the torch wheel
was built against. Re-do step 2.1 with the right `CUDA_HOME`, or reinstall
torch from the matching `--index-url` (step 2.2).

**`namespace "at_cuda_detail::cub" has no member ...`**
You are on PyTorch 2.11+ with CUDA 13. Downgrade to PyTorch ≤ 2.10 with
CUDA 12.x — see the tested matrix above.

**`ModuleNotFoundError: No module named 'torch'` during `pip install .`**
You omitted `--no-build-isolation` and pip's isolated build env did not pick
up your local torch. Rerun with `--no-build-isolation` after step 2.2.

**`Attempted to use ninja as the BuildExtension backend but we could not find ninja`**
Cosmetic warning. `pip install ninja` cuts build time roughly 5×.

**`ninja: error: build.ninja:NN: multiple rules generate <name>.o`**
You added a new pair of `name.cpp` + `name.cu` files. Rename the `.cu` to
`name_cuda.cu` (PyTorch ≤ 2.5 strips file extensions when computing object
filenames, so same-base-name pairs collide).

---
© 2025 The Silvertorch Project | Open Source
