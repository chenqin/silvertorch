# SPDX-License-Identifier: Apache-2.0

# pyre-unsafe

"""Pure-torch helpers around the cuVS CAGRA two-hop search ops.

Nothing here needs the C++ extensions. The helpers cover the row padding that
cuVS requires, the two filter layouts, exact references for tests and
benchmarks, and result checks.

Filter layouts (document / row ``i`` of a mask row):

* SilverTorch ``filtering_bit_mask``: int64 words, MSB-first. Document ``i`` is
  bit ``63 - (i % 64)`` of word ``i // 64``. This is what
  ``bloom_index_search_batch(..., return_bool_mask=False)`` returns and what
  the GPU ``fused_kmean_ann`` reads.
* cuVS bitset: int32 words read as uint32, LSB-first. Row ``i`` is bit
  ``i & 31`` of word ``i >> 5``. This is what ``cagra_two_hop_search`` takes
  and what ``torch.ops.st.filtering_bit_mask_to_bitset`` produces.

``metric`` is always ``"inner_product"`` or ``"l2"`` (squared L2 distance).
"""

import math
import sys
from typing import Dict, Tuple

import torch

_ITEMSIZE = {torch.float32: 4, torch.float16: 2}

# cuVS reads dataset rows with 16-byte vector loads.
_ROW_ALIGNMENT_BYTES = 16

# Bit weights inside one byte, in document order.
_MSB_FIRST = (128, 64, 32, 16, 8, 4, 2, 1)
_LSB_FIRST = (1, 2, 4, 8, 16, 32, 64, 128)

_BIT_REVERSAL_ROUNDS = (
    (1, 0x5555555555555555),
    (2, 0x3333333333333333),
    (4, 0x0F0F0F0F0F0F0F0F),
    (8, 0x00FF00FF00FF00FF),
    (16, 0x0000FFFF0000FFFF),
    (32, 0x00000000FFFFFFFF),
)

# Upper bound on the float64 elements of one (queries x rows) score block of
# exact_filtered_topk: 2^25 elements are 256 MiB.
_SCORE_BLOCK_ELEMENTS = 1 << 25
_SCORE_BLOCK_ROWS = 1 << 20


def _is_inner_product(metric: str) -> bool:
    if metric == "inner_product":
        return True
    if metric == "l2":
        return False
    raise ValueError(f'metric must be "inner_product" or "l2" (got "{metric}")')


def _require_little_endian() -> None:
    # The packed layouts are produced and read by reinterpreting bytes as
    # wider words, as the C++ kernels do.
    if sys.byteorder != "little":
        raise RuntimeError("cagra_utils needs a little-endian host")


# ---------------------------------------------------------------------------
# Row width
# ---------------------------------------------------------------------------


def cagra_row_width(dim: int, dtype: torch.dtype) -> int:
    """Smallest ``D' >= dim`` with ``D' * itemsize % 16 == 0``.

    cuVS needs rows of a multiple of 16 bytes: float32 needs ``D % 4 == 0``,
    float16 needs ``D % 8 == 0``.

    Raises:
        ValueError: dtype is neither float32 nor float16, or dim < 1.
    """
    if dtype not in _ITEMSIZE:
        raise ValueError(f"dtype must be torch.float32 or torch.float16 (got {dtype})")
    if dim < 1:
        raise ValueError(f"dim must be positive (got {dim})")
    per_row = _ROW_ALIGNMENT_BYTES // _ITEMSIZE[dtype]
    return (dim + per_row - 1) // per_row * per_row


def pad_rows_for_cagra(x: torch.Tensor) -> torch.Tensor:
    """Make a table (or a batch of queries) acceptable to the CAGRA ops.

    ``(R, D)`` float32 / float16 becomes ``(R, cagra_row_width(D, x.dtype))``
    with zero columns appended: contiguous, same dtype and device. Zero columns
    change neither the inner product nor the L2 distance.

    When the width is already aligned the result is ``x.contiguous()`` (no
    copy for a contiguous input), except that a tensor whose data pointer is
    not 16-byte aligned (a view at an odd storage offset) is cloned. The
    result therefore always satisfies both ``embeddings`` rules of
    ``cagra_two_hop_search`` and ``cagra_build``.
    """
    if x.dim() != 2:
        raise ValueError(f"expected a 2-D tensor (got shape {tuple(x.shape)})")
    width = cagra_row_width(x.size(1), x.dtype)
    if width == x.size(1):
        out = x.contiguous()
        if out.data_ptr() % _ROW_ALIGNMENT_BYTES != 0:
            out = out.clone()
        return out
    out = torch.zeros((x.size(0), width), dtype=x.dtype, device=x.device)
    out[:, : x.size(1)] = x
    return out


# ---------------------------------------------------------------------------
# Filter layouts
# ---------------------------------------------------------------------------


def _check_passes(passes: torch.Tensor) -> None:
    if passes.dtype != torch.bool or passes.dim() != 2:
        raise ValueError(
            f"passes must be a 2-D bool tensor (got {passes.dtype}, shape {tuple(passes.shape)})"
        )


def _bits_to_bytes(passes: torch.Tensor, weights: Tuple[int, ...]) -> torch.Tensor:
    """bool (M, n) -> uint8 (M, 8 * ceil(n / 64)).

    Byte j holds documents 8j .. 8j+7 with the given bit weights; the bits
    past n are 0."""
    m, n = passes.shape
    n_bytes = 8 * ((n + 63) // 64)
    bits = torch.zeros((m, n_bytes * 8), dtype=torch.uint8, device=passes.device)
    bits[:, :n] = passes
    w = torch.tensor(weights, dtype=torch.uint8, device=passes.device)
    return (bits.view(m, n_bytes, 8) * w).sum(dim=-1).to(torch.uint8)


def _bytes_to_bits(packed: torch.Tensor, weights: Tuple[int, ...]) -> torch.Tensor:
    """uint8 (M, n_bytes) -> bool (M, 8 * n_bytes), the inverse of _bits_to_bytes."""
    w = torch.tensor(weights, dtype=torch.uint8, device=packed.device)
    bits = (packed.unsqueeze(-1) & w) != 0
    return bits.view(packed.size(0), packed.size(1) * 8)


def pack_filtering_bit_mask(passes: torch.Tensor) -> torch.Tensor:
    """bool ``(M, n)`` -> int64 ``(M, ceil(n / 64))`` in SilverTorch's layout.

    MSB-first: document ``i`` is bit ``63 - (i % 64)`` of word ``i // 64``.
    Padding bits are 0."""
    _check_passes(passes)
    _require_little_endian()
    m, n = passes.shape
    words = (n + 63) // 64
    if m == 0 or words == 0:
        return torch.empty((m, words), dtype=torch.int64, device=passes.device)
    packed = _bits_to_bytes(passes, _MSB_FIRST)
    # Document 0 of a word is its most significant bit, so the bytes of a word
    # are in big-endian order; flip them into the host's order.
    return (
        packed.view(m, words, 8).flip(-1).contiguous().view(torch.int64).view(m, words)
    )


def unpack_filtering_bit_mask(mask: torch.Tensor, num_docs: int) -> torch.Tensor:
    """int64 ``(M, W)`` in SilverTorch's layout -> bool ``(M, num_docs)``."""
    if mask.dtype != torch.int64 or mask.dim() != 2:
        raise ValueError(
            f"mask must be a 2-D int64 tensor (got {mask.dtype}, shape {tuple(mask.shape)})"
        )
    words = (num_docs + 63) // 64
    if num_docs < 0 or mask.size(1) < words:
        raise ValueError(
            f"mask has {mask.size(1) * 64} bits per row, fewer than num_docs = {num_docs}"
        )
    _require_little_endian()
    m = mask.size(0)
    if m == 0 or words == 0:
        return torch.zeros((m, num_docs), dtype=torch.bool, device=mask.device)
    packed = mask[:, :words].contiguous().view(torch.uint8)
    packed = packed.view(m, words, 8).flip(-1).reshape(m, words * 8)
    return _bytes_to_bits(packed, _MSB_FIRST)[:, :num_docs].contiguous()


def pack_bitset(passes: torch.Tensor) -> torch.Tensor:
    """bool ``(M, n)`` -> int32 ``(M, 2 * ceil(n / 64))`` in cuVS's layout.

    LSB-first: row ``i`` is bit ``i & 31`` of word ``i >> 5`` (words read as
    uint32). Padding bits are 0. The width is the one
    ``filtering_bit_mask_to_bitset`` produces."""
    _check_passes(passes)
    _require_little_endian()
    m, n = passes.shape
    words = 2 * ((n + 63) // 64)
    if m == 0 or words == 0:
        return torch.empty((m, words), dtype=torch.int32, device=passes.device)
    return _bits_to_bytes(passes, _LSB_FIRST).view(torch.int32)


def unpack_bitset(bitset: torch.Tensor, num_docs: int) -> torch.Tensor:
    """int32 ``(M, W32 >= ceil(num_docs / 32))`` in cuVS's layout -> bool ``(M, num_docs)``."""
    if bitset.dtype != torch.int32 or bitset.dim() != 2:
        raise ValueError(
            f"bitset must be a 2-D int32 tensor (got {bitset.dtype}, shape {tuple(bitset.shape)})"
        )
    words = (num_docs + 31) // 32
    if num_docs < 0 or bitset.size(1) < words:
        raise ValueError(
            f"bitset has {bitset.size(1) * 32} bits per row, fewer than num_docs = {num_docs}"
        )
    _require_little_endian()
    m = bitset.size(0)
    if m == 0 or words == 0:
        return torch.zeros((m, num_docs), dtype=torch.bool, device=bitset.device)
    packed = bitset[:, :words].contiguous().view(torch.uint8)
    return _bytes_to_bits(packed, _LSB_FIRST)[:, :num_docs].contiguous()


def reference_filtering_bit_mask_to_bitset(
    filtering_bit_mask: torch.Tensor, num_docs: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-torch reference of ``torch.ops.st.filtering_bit_mask_to_bitset``.

    Same contract as the op: int64 ``(M, W)`` MSB-first masks with
    ``W * 64 >= num_docs`` become ``(bitset, pass_counts)`` with ``bitset``
    int32 ``(M, 2 * ceil(num_docs / 64))`` LSB-first and every bit at a
    position ``>= num_docs`` cleared, and ``pass_counts`` int64 ``(M,)``.

    It is slow (six shift-and-mask rounds with temporaries) and exists as the
    test reference of the op.
    """
    if filtering_bit_mask.dtype != torch.int64:
        raise ValueError(
            f"filtering_bit_mask must be int64 (got {filtering_bit_mask.dtype})"
        )
    if filtering_bit_mask.dim() != 2:
        raise ValueError("filtering_bit_mask must be a 2-D tensor")
    if num_docs < 1:
        raise ValueError(f"num_docs must be positive (got {num_docs})")
    used = (num_docs + 63) // 64
    if filtering_bit_mask.size(1) < used:
        raise ValueError(
            f"filtering_bit_mask has {filtering_bit_mask.size(1) * 64} bits per row, "
            f"fewer than num_docs = {num_docs}"
        )
    _require_little_endian()
    m = filtering_bit_mask.size(0)
    device = filtering_bit_mask.device
    if m == 0:
        return (
            torch.empty((0, 2 * used), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int64, device=device),
        )

    # Reverse the bits of every 64-bit word. ">>" is arithmetic on int64; the
    # mask clears the sign-extended bits.
    x = filtering_bit_mask[:, :used]
    for shift, keep in _BIT_REVERSAL_ROUNDS:
        x = ((x >> shift) & keep) | ((x & keep) << shift)
    # Each reversed word is two little-endian uint32 words.
    bitset = x.contiguous().view(torch.int32)

    last = num_docs // 32
    if num_docs % 32:
        bitset[:, last] &= (1 << (num_docs % 32)) - 1
        last += 1
    bitset[:, last:] = 0

    pass_counts = unpack_bitset(bitset, num_docs).sum(dim=1)
    return bitset, pass_counts


# ---------------------------------------------------------------------------
# Exact references
# ---------------------------------------------------------------------------


def exact_filtered_topk(
    embeddings: torch.Tensor,
    queries: torch.Tensor,
    k: int,
    metric: str,
    passes: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact filtered top-k in float64, chunked over rows and queries.

    Args:
        embeddings: ``(N, D)`` table.
        queries: ``(B, D)``.
        k: results per query.
        metric: ``"inner_product"`` or ``"l2"``.
        passes: bool ``(N,)`` (one filter for all queries) or ``(B, N)``;
            True = the row passes.

    Returns:
        ``(scores, indices)``: float32 ``(B, k)`` and int64 ``(B, k)``, best
        first. Scores have the sign of ``cagra_two_hop_search``: dot products
        (descending) for inner product, squared L2 distances (ascending) for
        l2. When fewer than k rows pass, the remaining slots hold index -1 and
        score ``-inf`` (inner product) or ``+inf`` (l2).
    """
    inner_product = _is_inner_product(metric)
    if (
        embeddings.dim() != 2
        or queries.dim() != 2
        or embeddings.size(1) != queries.size(1)
    ):
        raise ValueError(
            f"embeddings (N, D) and queries (B, D) must share D "
            f"(got {tuple(embeddings.shape)} and {tuple(queries.shape)})"
        )
    if k < 1:
        raise ValueError(f"k must be positive (got {k})")
    n, b = embeddings.size(0), queries.size(0)
    shared = passes.dim() == 1
    if passes.dtype != torch.bool or tuple(passes.shape) not in ((n,), (b, n)):
        raise ValueError(
            f"passes must be bool of shape ({n},) or ({b}, {n}) "
            f"(got {passes.dtype}, shape {tuple(passes.shape)})"
        )
    device = embeddings.device
    passes = passes.to(device)
    fill = float("-inf") if inner_product else float("inf")

    best_scores = torch.full((b, k), fill, dtype=torch.float64, device=device)
    best_indices = torch.full((b, k), -1, dtype=torch.int64, device=device)
    q = queries.to(device=device, dtype=torch.float64)
    q_sq = (q * q).sum(dim=1, keepdim=True)

    row_chunk = max(1, min(n, _SCORE_BLOCK_ROWS))
    query_chunk = max(1, _SCORE_BLOCK_ELEMENTS // row_chunk)
    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        x = embeddings[r0:r1].to(torch.float64)
        x_sq = (x * x).sum(dim=1).unsqueeze(0)
        for q0 in range(0, b, query_chunk):
            q1 = min(b, q0 + query_chunk)
            s = q[q0:q1] @ x.T
            if not inner_product:
                s = (q_sq[q0:q1] - 2.0 * s + x_sq).clamp_(min=0.0)
            ok = passes[r0:r1].unsqueeze(0) if shared else passes[q0:q1, r0:r1]
            s = s.masked_fill(~ok, fill)
            top_scores, top_rows = torch.topk(
                s, min(k, r1 - r0), dim=1, largest=inner_product
            )
            cand_scores = torch.cat([best_scores[q0:q1], top_scores], dim=1)
            cand_indices = torch.cat([best_indices[q0:q1], top_rows + r0], dim=1)
            merged, pos = torch.topk(cand_scores, k, dim=1, largest=inner_product)
            best_scores[q0:q1] = merged
            best_indices[q0:q1] = torch.gather(cand_indices, 1, pos)

    # A slot that still holds the fill score is unfilled, whichever row id the
    # top-k happened to put there.
    best_indices = best_indices.masked_fill(~torch.isfinite(best_scores), -1)
    return best_scores.to(torch.float32), best_indices


def exact_knn_graph(
    embeddings: torch.Tensor, degree: int, metric: str, chunk: int = 4096
) -> torch.Tensor:
    """Exact k-nearest-neighbour graph: int32 ``(N, degree)``.

    Row ``i`` lists the ``degree`` nearest other rows of row ``i`` (self
    excluded), nearest first, as row positions. Requires ``N > degree``. It
    scores ``chunk`` rows against the whole table at a time in float32.
    """
    inner_product = _is_inner_product(metric)
    if embeddings.dim() != 2:
        raise ValueError(f"expected a 2-D tensor (got shape {tuple(embeddings.shape)})")
    n = embeddings.size(0)
    if degree < 1 or n <= degree:
        raise ValueError(f"need 1 <= degree < N (got degree = {degree}, N = {n})")
    if chunk < 1:
        raise ValueError(f"chunk must be positive (got {chunk})")
    device = embeddings.device
    fill = float("-inf") if inner_product else float("inf")
    x = embeddings.to(torch.float32)
    x_sq = (x * x).sum(dim=1)
    graph = torch.empty((n, degree), dtype=torch.int32, device=device)
    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        s = x[r0:r1] @ x.T
        if not inner_product:
            s = x_sq[r0:r1].unsqueeze(1) - 2.0 * s + x_sq.unsqueeze(0)
        own = torch.arange(r1 - r0, device=device)
        s[own, own + r0] = fill
        graph[r0:r1] = torch.topk(s, degree, dim=1, largest=inner_product).indices.to(
            torch.int32
        )
    return graph


def make_clustered_data(
    n: int,
    nq: int,
    dim: int,
    seed: int,
    device,
    n_clusters: int = 256,
    local_dim: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Clustered synthetic rows and queries: float32 ``(n, dim)`` and ``(nq, dim)``.

    Each point is a cluster centre plus a random point of that cluster's
    ``local_dim``-dimensional subspace plus a little isotropic noise. Rows and
    queries share the centres and the subspace bases. ``local_dim`` is clamped
    to ``dim``. The result is a function of the arguments (including the
    device type) only.
    """
    device = torch.device(device)
    local_dim = min(local_dim, dim)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    centers = 0.25 * torch.randn(n_clusters, dim, generator=gen, device=device)
    bases = torch.randn(
        n_clusters, local_dim, dim, generator=gen, device=device
    ) / math.sqrt(dim)

    def make_rows(count: int) -> torch.Tensor:
        c = torch.randint(0, n_clusters, (count,), generator=gen, device=device)
        z = torch.randn(count, local_dim, generator=gen, device=device)
        x = torch.empty((count, dim), dtype=torch.float32, device=device)
        # bases[c] is (rows, local_dim, dim): gathered in pieces to bound memory.
        step = 65536
        for r0 in range(0, count, step):
            cc = c[r0 : r0 + step]
            x[r0 : r0 + step] = centers[cc] + 0.5 * torch.bmm(
                z[r0 : r0 + step, None, :], bases[cc]
            ).squeeze(1)
        x += 0.02 * torch.randn(count, dim, generator=gen, device=device)
        return x

    rows = make_rows(n)
    queries = make_rows(nq)
    return rows, queries


# ---------------------------------------------------------------------------
# Result checks
# ---------------------------------------------------------------------------


def recall(indices: torch.Tensor, truth_indices: torch.Tensor) -> float:
    """Mean recall of ``indices`` ``(B, k)`` against ``truth_indices`` ``(B, kt)``.

    Per query: ``|found & truth| / |truth|`` over the valid truth ids; the
    result is the mean over the queries whose truth is not empty. Ids ``< 0``
    are ignored on both sides (unfilled slots). Returns ``nan`` when no query
    has a truth id.
    """
    if (
        indices.dim() != 2
        or truth_indices.dim() != 2
        or indices.size(0) != truth_indices.size(0)
    ):
        raise ValueError(
            f"indices (B, k) and truth_indices (B, kt) must share B "
            f"(got {tuple(indices.shape)} and {tuple(truth_indices.shape)})"
        )
    truth = truth_indices.to(torch.int64)
    found = indices.to(device=truth.device, dtype=torch.int64)
    truth_valid = truth >= 0
    hit = (truth.unsqueeze(2) == found.unsqueeze(1)).any(dim=2) & truth_valid
    n_truth = truth_valid.sum(dim=1)
    has_truth = n_truth > 0
    if not bool(has_truth.any()):
        return float("nan")
    per_query = hit.sum(dim=1)[has_truth].to(torch.float64) / n_truth[has_truth].to(
        torch.float64
    )
    return float(per_query.mean())


def count_violations(
    indices: torch.Tensor, passes: torch.Tensor, invalid_index_value: int = -1
) -> Dict[str, int]:
    """Count the broken invariants of a filtered search result.

    Args:
        indices: ``(B, k)`` integer ids as returned by the search.
        passes: bool ``(N,)`` or ``(B, N)``: the filter each query was given.
        invalid_index_value: the fill of unfilled slots.

    A slot is *valid* when its id is in ``[0, N)`` and is not
    ``invalid_index_value``. Returns a dict of ints:

    * ``failing``: valid ids whose filter bit is 0.
    * ``duplicates``: valid ids repeated within a row (occurrences beyond the
      first).
    * ``out_of_range``: slots that are neither valid nor ``invalid_index_value``.
    * ``non_prefix``: valid ids that come after a slot that is not valid.
    """
    if indices.dim() != 2:
        raise ValueError(f"indices must be 2-D (got shape {tuple(indices.shape)})")
    b, k = indices.shape
    n = passes.size(-1)
    if passes.dtype != torch.bool or tuple(passes.shape) not in ((n,), (b, n)):
        raise ValueError(
            f"passes must be bool of shape (N,) or ({b}, N) "
            f"(got {passes.dtype}, shape {tuple(passes.shape)})"
        )
    device = passes.device
    ids = indices.to(device=device, dtype=torch.int64)
    unfilled = ids == invalid_index_value
    valid = (ids >= 0) & (ids < n) & ~unfilled
    clamped = ids.clamp(min=0, max=max(n - 1, 0))
    if n == 0:
        passing = torch.zeros_like(valid)
    elif passes.dim() == 1:
        passing = passes[clamped]
    else:
        passing = torch.gather(passes, 1, clamped)

    # Give every slot that is not valid its own negative key, so that only
    # valid ids can compare equal after sorting.
    keys = torch.where(valid, ids, (-1 - torch.arange(k, device=device)).expand(b, k))
    keys = keys.sort(dim=1).values
    repeated = (keys[:, 1:] == keys[:, :-1]) & (keys[:, 1:] >= 0)

    after_hole = (~valid).to(torch.int64).cumsum(dim=1) > 0
    return {
        "failing": int((valid & ~passing).sum()),
        "duplicates": int(repeated.sum()),
        "out_of_range": int((~valid & ~unfilled).sum()),
        "non_prefix": int((valid & after_hole).sum()),
    }
