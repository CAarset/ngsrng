"""Selected inversion: a prior's covariance on element-local dof pairs from sparse factorisations, without n_free
applications of the covariance.

The covariance of an SPDE prior is a rational function of its stiffness matrix K and the mass matrix M (free dofs):

- integer power p (Matern): Sigma = scale^2 (K^-1 M)^(p-1) K^-1;
- an assembled precision Q: Sigma = scale^2 Q^-1;
- a fractional power, as ngsrng samples it: Sigma = scale^2 (K^-1 M)^n R M R (M K^-1)^n with the rational
  R = c0 M^-1 + sum_l c_l (K + t_l M)^-1 (:mod:`ngsrng.rational`).

Each is a weighted sum of *chains* C = A_1^-1 M A_2^-1 M ... M A_1^-1 (palindromic; stage matrices K, K + t M or M), and
every chain is a block of the inverse of a sparse symmetric block-tridiagonal matrix B whose blocks are combinations of
K and M (:func:`chain`): for C = A^-1 M A^-1 (power 2), B = [[M, A], [A, 0]] and (B^-1)_22 = -C. The local covariance
needs C on the pattern of M, which lies in the pattern of B's factor. So one factorisation of B and a selected inversion
(Takahashi, Fagan & Chin 1973; Erisman & Tinney 1975; Lin et al. 2011) give it.

Implementation (ngsrng's own; numpy and scipy on the host, torch on the source's device):

- Ordering: nested dissection of the graph of K + M by breadth-first level-set separators (George 1973), dofs grouped
  as p-tuples (one dof of every block of B). With whole tuples, every leading block of B is nonsingular (its Schur
  complements are -A, M A^-1 M, ...: SPD stage matrices), so no pivoting across tuples is needed; each tree node is
  one dense front, factorised with partial pivoting inside it.
- Symbolic analysis: the elimination-tree fronts (rows of every node), shared by every chain and stage matrix of a
  space and form (cached by sparsity pattern). Memory and flops are known from it before any numeric work.
- Numeric: multifrontal block LDL^T, then the selected inversion from the root down (each front's inverse block from
  its parent's), in float64 torch.

Cost: in 3D the fill grows like n^(4/3) and the flops like n^2; B has p^2 times the entries and p^3 times the flops of
a factorisation of K.
"""

import hashlib
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import torch

# Vertices (dof tuples) per leaf of the dissection: dense leaves of this size cost little and keep the number of fronts
# (Python-level steps) small.
LEAF = 64
# "auto" takes the selected inversion while its factor (all chains' largest, float64 entries of B's factor) is at most
# this: a fixed count, not the machine's memory, so that the choice is the same on every machine (2 GiB).
SELINV_LIMIT = 2**28
_SYMBOLIC = OrderedDict()  # pattern digest -> Symbolic (two: parameter studies on one mesh reuse it)
_SYMBOLIC_SIZE = 2


# ------------------------------------------------------------------ chains


@dataclass
class Chain:
    """C = -(B^-1)_{p-1,p-1} for B with p x p blocks, block (i, j) = ck[i, j] K + cm[i, j] M (symmetric); ``weight``
    its coefficient in Sigma / scale^2."""

    ck: np.ndarray
    cm: np.ndarray
    weight: float
    label: str = ""

    @property
    def p(self) -> int:
        return self.ck.shape[0]


def chain(p: int, shift: float = 0.0, mass: bool = False, weight: float = 1.0) -> Chain:
    """The palindromic chain with p stages, the outer ones K and the innermost A = K + shift M (or A = M, p = 1):

    - odd p = 2q + 1: (K^-1 M)^q A^-1 (M K^-1)^q, as B with B_11 = -A and the off-diagonal blocks M, K, M, K, ...;
    - even p = 2q + 2: (K^-1 M)^q A^-1 M A^-1 (M K^-1)^q, as B with B_11 = M and the off-diagonal blocks A, M, K, M,
      K, ...

    The Schur complements of B's leading blocks are -A, M A^-1 M, -K M^-1 A M^-1 K, ... (odd) and M, -A M^-1 A,
    M A^-1 M A^-1 M, ... (even): the last is -C^-1, so (B^-1)_{p-1,p-1} = -C. With shift 0 the chain is the integer
    power p: (K^-1 M)^(p-1) K^-1."""
    if mass and p != 1:
        raise ValueError("a chain with the mass matrix as its stage has one stage")
    ck, cm = np.zeros((p, p)), np.zeros((p, p))
    a = (0.0, 1.0) if mass else (1.0, float(shift))  # A = a[0] K + a[1] M

    def put(i, j, k, m):
        ck[i, j] = ck[j, i] = k
        cm[i, j] = cm[j, i] = m

    if p % 2:
        put(0, 0, -a[0], -a[1])
        for i in range(p - 1):
            put(i, i + 1, *((0.0, 1.0) if i % 2 == 0 else (1.0, 0.0)))
    else:
        put(0, 0, 0.0, 1.0)
        put(0, 1, *a)
        for i in range(1, p - 1):
            put(i, i + 1, *((0.0, 1.0) if i % 2 == 1 else (1.0, 0.0)))
    what = "M" if mass else ("K" if shift == 0 else f"K + {shift:.3g} M")
    return Chain(ck, cm, float(weight), f"{p}-stage chain ({what})")


def rational_chains(rational, n: int) -> list:
    """Chains of (K^-1 M)^n R M R (M K^-1)^n, R = r(M^-1 K) M^-1, r(x) = c0 + sum_l c_l / (x + t_l): as a function of
    T = M^-1 K this is T^-2n r(T)^2 M^-1, and r^2 = c0^2 + sum_l [c_l^2 / (x + t_l)^2 + beta_l / (x + t_l)] with
    beta_l = 2 c_l (c0 + sum_{k != l} c_k / (t_k - t_l)) (partial fractions of the cross terms). So the chains are, per
    pole, the even (n outer stages, inner pair K + t_l M; weight c_l^2) and the odd one (inner K + t_l M; beta_l), and
    c0^2 times T^-2n M^-1 (M^-1 for n = 0)."""
    c0, c, t = float(rational.c0), np.asarray(rational.coeffs, float), np.asarray(rational.shifts, float)
    out = []
    for l in range(len(t)):
        others = np.delete(np.arange(len(t)), l)
        beta = 2.0 * c[l] * (c0 + float(np.sum(c[others] / (t[others] - t[l]))))
        out.append(chain(2 * n + 2, shift=t[l], weight=c[l] ** 2))
        out.append(chain(2 * n + 1, shift=t[l], weight=beta))
    if c0:
        out.append(chain(1, mass=True, weight=c0**2) if n == 0 else chain(2 * n, weight=c0**2))
    return out


@dataclass
class SparseCovariance:
    """Sigma = scale2 * sum_c weight_c C_c (free dofs), the chains C_c built on ``k`` and ``m`` (scipy, free dofs).

    ``exact_noise``: whether the Gaussian's white noise is exact, so that Sigma is also the covariance of its sampler
    (up to the solvers' and rational approximation's tolerances); ``label`` says what Sigma is."""

    k: sp.csr_matrix
    m: sp.csr_matrix
    scale2: float
    chains: list
    exact_noise: bool
    label: str
    _symbolic: object = field(default=None, repr=False)

    @property
    def symbolic(self) -> "Symbolic":
        if self._symbolic is None:
            self._symbolic = symbolic(self.k, self.m)
        return self._symbolic

    def factor_entries(self) -> int:
        """Entries of the largest chain's factor (float64 values held at once)."""
        return self.symbolic.entries * max(c.p for c in self.chains) ** 2

    def flops(self) -> float:
        """Floating-point operations of the factorisations and selected inversions of all chains (estimate)."""
        return self.symbolic.flops * sum(c.p**3 for c in self.chains)

    def fits(self) -> bool:
        """Whether "auto" takes the selected inversion: its factor within ``SELINV_LIMIT`` entries."""
        return self.factor_entries() <= SELINV_LIMIT


def sparse_structure(source):
    """The :class:`SparseCovariance` of a Gaussian prior, or (None, reason) when its covariance is not a rational
    function of sparse matrices that ngsrng knows: conditioned Gaussians (their prior has one), apply-only
    precisions, and objects other than ``ngsrng.Gaussian``. Returns (structure, reason)."""
    from .gaussian import Gaussian
    from .solvers import RationalSolver
    from .specs import AssembledPrecision, PDEPrecision

    if not isinstance(source, Gaussian):
        return None, f"a {type(source).__name__} is not a Gaussian with a sparse precision"
    if source._maps or source._post_maps:
        return None, "a conditioned Gaussian (its prior's part is)"
    s, spec = source.space, source.spec
    scale2 = float(source.scale) ** 2
    exact_noise = bool(getattr(source.noise, "exact", False))
    if isinstance(spec, AssembledPrecision):
        return SparseCovariance(s.assemble_free(spec.form), s.mass_free, scale2, [chain(1)], exact_noise,
                                "Sigma = scale^2 Q^-1"), ""
    if not isinstance(spec, PDEPrecision):
        return None, f"a {type(spec).__name__} has no assembled sparse matrix"
    k = s.assemble_free(spec.form)
    if spec.is_integer:
        return SparseCovariance(k, s.mass_free, scale2, [chain(spec.power)], exact_noise,
                                f"C = A^-{spec.power}"), ""
    first = getattr(source, "first", None)
    if not isinstance(first, RationalSolver):
        return None, "a fractional power without its rational approximation"
    r = first.rational
    return SparseCovariance(k, s.mass_free, scale2, rational_chains(r, source.n_mass_steps), exact_noise,
                            f"C = A^-{spec.power:g} by its rational approximation ({r.degree} poles, relative "
                            f"accuracy {r.rel_error:.0e})"), ""


# ------------------------------------------------------------------ ordering and symbolic analysis


@dataclass
class Symbolic:
    """The fronts of a nested-dissection elimination of the graph of K + M, in postorder (children first).

    Positions: ``perm[pos]`` is the vertex (free dof) at elimination position pos; node j holds positions
    ``start[j]:end[j]`` and its front rows are those plus ``struct[j]`` (positions after end[j], all in ancestors).
    ``rel[j]``: struct[j] within the parent's front rows. ``entries[j]``: (indices into the union pattern's data, front
    row, front column) of the matrix entries in node j's columns; ``outputs[j]``: (indices into M's CSR data, front
    row, front column) of the local-covariance entries read at node j. ``entries`` and ``flops`` count one scalar per
    vertex pair (times p^2 and p^3 for a chain of p stages)."""

    n: int
    perm: np.ndarray
    start: np.ndarray
    end: np.ndarray
    parent: np.ndarray
    children: list
    struct: list
    rel: list
    union: sp.csr_matrix  # the union pattern of K and M (free dofs), whose data order the values follow
    entries_of: list
    outputs_of: list
    entries: int
    flops: float
    _device: dict = field(default_factory=dict, repr=False)

    @property
    def nodes(self) -> int:
        return len(self.start)

    def on(self, device, p):
        """Index tensors on ``device`` for chains of p stages (cached)."""
        key = (str(device), p)
        if key not in self._device:
            ar = np.arange(p)

            def kunits(rel):
                return torch.from_numpy((rel[:, None] * p + ar).ravel()).to(device)

            def t(a):
                return torch.from_numpy(np.ascontiguousarray(a)).to(device)

            self._device[key] = (
                [kunits(r) if r is not None else None for r in self.rel],
                [tuple(t(a) for a in e) for e in self.entries_of],
                [(t(o), t(r * p + p - 1), t(c * p + p - 1)) for o, r, c in self.outputs_of],
            )
        return self._device[key]


def _digest(*arrays) -> str:
    h = hashlib.blake2b(digest_size=20)
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _stored(a) -> sp.csr_matrix:
    """The stored pattern of ``a`` with ones as values: also its explicit zeros (high-order mass matrices store exact
    zeros, which the local covariance's pattern keeps), which sparse sums of the values would drop."""
    a = sp.csr_matrix(a)
    return sp.csr_matrix((np.ones(a.nnz), a.indices, a.indptr), shape=a.shape)


def union_pattern(k, m) -> sp.csr_matrix:
    """The symmetric union of the stored patterns of K and M (free dofs), sorted, with the entry numbers as data."""
    u = _stored(k) + _stored(m)
    u = (u + u.T).tocsr()
    u.sum_duplicates()
    u.sort_indices()
    u.data = np.arange(u.nnz, dtype=np.float64)
    return u


def values_on(u, a) -> np.ndarray:
    """The values of the sparse matrix ``a`` at the entries of the union pattern ``u`` (zero where a has none)."""
    a = sp.coo_matrix(a)
    n = u.shape[0]
    keys = np.repeat(np.arange(n, dtype=np.int64), np.diff(u.indptr)) * n + u.indices
    pos = np.searchsorted(keys, a.row.astype(np.int64) * n + a.col)
    out = np.zeros(u.nnz)
    np.add.at(out, pos, a.data)
    return out


def symbolic(k, m, leaf: int = LEAF) -> Symbolic:
    """The :class:`Symbolic` analysis of the pattern of K + M (cached by pattern)."""
    u = union_pattern(k, m)
    mm = sp.csr_matrix(m, copy=True)  # sorted below: the caller's matrix stays as it is
    mm.sort_indices()
    key = (u.shape[0], _digest(u.indptr, u.indices), _digest(mm.indptr, mm.indices), leaf)
    if key in _SYMBOLIC:
        _SYMBOLIC.move_to_end(key)
        return _SYMBOLIC[key]
    out = _symbolic(u, mm, leaf)
    _SYMBOLIC[key] = out
    while len(_SYMBOLIC) > _SYMBOLIC_SIZE:
        _SYMBOLIC.popitem(last=False)
    return out


def _symbolic(u, m, leaf) -> Symbolic:
    n = u.shape[0]
    graph = u.copy()
    graph.data = np.ones(graph.nnz)
    graph.setdiag(0)
    graph.eliminate_zeros()
    parts, children = _nested_dissection(graph.tocsr(), leaf)
    sizes = np.array([len(v) for v in parts], dtype=np.int64)
    perm = np.concatenate(parts) if parts else np.zeros(0, np.int64)
    pos = np.empty(n, dtype=np.int64)
    pos[perm] = np.arange(n)
    end = np.cumsum(sizes)
    start = end - sizes
    nn = len(parts)
    parent = np.full(nn, -1, dtype=np.int64)
    for j, ch in enumerate(children):
        parent[ch] = j
    # the matrix in elimination positions, with the union pattern's entry numbers as data
    up = u[perm][:, perm].tocsc()
    up.sort_indices()
    node_of = np.repeat(np.arange(nn), sizes)
    struct, rows_of = [None] * nn, [None] * nn
    for j in range(nn):  # children first: the struct of a node includes its children's
        s, e = start[j], end[j]
        nb = up.indices[up.indptr[s]:up.indptr[e]]
        merged = [nb[nb >= e]] + [struct[c][struct[c] >= e] for c in children[j]]
        struct[j] = np.unique(np.concatenate(merged)).astype(np.int64)
        rows_of[j] = np.concatenate([np.arange(s, e), struct[j]])
    rel = [None] * nn
    for j in range(nn):
        if parent[j] >= 0:
            rel[j] = np.searchsorted(rows_of[parent[j]], struct[j])
    entries_of = []
    for j in range(nn):
        s, e = start[j], end[j]
        lo, hi = up.indptr[s], up.indptr[e]
        rows = up.indices[lo:hi]
        cols = np.repeat(np.arange(s, e), np.diff(up.indptr[s:e + 1]))
        keep = rows >= s
        rows, cols, idx = rows[keep], cols[keep], up.data[lo:hi][keep].astype(np.int64)
        entries_of.append((idx, np.searchsorted(rows_of[j], rows), cols - s))
    # the local-covariance entries (M's pattern, both triangles), each read at the node of its earlier position
    mc = m.tocoo()
    pi, pj = pos[mc.row], pos[mc.col]
    col, row = np.minimum(pi, pj), np.maximum(pi, pj)
    owner = node_of[col]
    order = np.argsort(owner, kind="stable")
    bounds = np.searchsorted(owner[order], np.arange(nn + 1))
    outputs_of = []
    for j in range(nn):
        sel = order[bounds[j]:bounds[j + 1]]
        r = np.searchsorted(rows_of[j], row[sel])
        if sel.size and not np.array_equal(rows_of[j][np.minimum(r, len(rows_of[j]) - 1)], row[sel]):
            raise RuntimeError("selected inversion: an entry of M lies outside the factor's pattern")
        outputs_of.append((sel.astype(np.int64), r, col[sel] - start[j]))
    nj = sizes.astype(float)
    ns = np.array([len(x) for x in struct], dtype=float)
    entries = int(np.sum(nj * nj + nj * ns))
    flops = float(np.sum(2 * nj**3 + 4 * ns * nj**2 + 4 * ns**2 * nj))
    return Symbolic(n, perm, start, end, parent, children, struct, rel, u, entries_of, outputs_of, entries, flops)


def _nested_dissection(graph, leaf):
    """Nested dissection of a symmetric adjacency (no diagonal): the tree nodes' vertex sets in postorder (children
    before their parent, every subtree contiguous) and each node's children.

    A subgraph of at most ``leaf`` vertices is a leaf; small components of one subgraph share leaves (DG spaces
    without facet terms: one per element). A larger connected subgraph is split by a breadth-first level separator
    (:func:`_separators`), or is one dense front if it has fewer than three levels. The subgraphs of one depth of the
    tree are split together: their breadth-first searches run at once, as vectorised sweeps over the graph's edges
    within subgraphs, so the Python-level work is per depth and per level, not per subgraph."""
    n = graph.shape[0]
    indptr, indices = graph.indptr.astype(np.int64), graph.indices.astype(np.int64)
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    verts, parents = [], []  # the nodes' vertices and parent nodes, in creation order

    def add(vertices, parent):
        verts.append(vertices)
        parents.append(parent)
        return len(verts) - 1

    label = np.zeros(n, dtype=np.int64)  # the subgraph of each unplaced vertex (-1: placed)
    owner = np.array([-1], dtype=np.int64)  # each subgraph's parent node (-1: a root)
    while True:
        # the connected components of the subgraphs: small ones are packed into leaves, large ones split below
        comp, ncomp = _components(rows, indices, label, n)
        live = np.flatnonzero(comp >= 0)
        size = np.bincount(comp[live], minlength=ncomp)
        first = np.full(ncomp, n, dtype=np.int64)
        np.minimum.at(first, comp[live], live)
        cparent = owner[label[first]] if ncomp else np.zeros(0, np.int64)
        small = np.flatnonzero(size <= leaf)
        if small.size:
            leaf_of = np.full(ncomp, -1, dtype=np.int64)
            cp, sz = cparent.tolist(), size.tolist()
            total, prev = 0, None
            for c in small[np.lexsort((small, cparent[small]))].tolist():  # by parent, then component
                if cp[c] != prev or total + sz[c] > leaf:
                    total, prev = 0, cp[c]
                    add(None, prev)  # its vertices are filled in below
                leaf_of[c] = len(verts) - 1
                total += sz[c]
            v = live[leaf_of[comp[live]] >= 0]
            node = leaf_of[comp[v]]
            order = np.argsort(node, kind="stable")
            v, node = v[order], node[order]
            bounds = np.flatnonzero(np.diff(node)) + 1
            for nd, vs in zip(node[np.r_[0, bounds]].tolist(), np.split(v, bounds)):
                verts[nd] = vs
        big = np.flatnonzero(size > leaf)
        if not big.size:
            break
        new = np.full(ncomp, -1, dtype=np.int64)
        new[big] = np.arange(big.size)
        label = np.full(n, -1, dtype=np.int64)
        label[live] = new[comp[live]]
        sep, k = _separators(rows, indices, label, big.size, n)
        owner = np.full(big.size, -1, dtype=np.int64)
        v = np.flatnonzero(label >= 0)
        order = np.argsort(label[v], kind="stable")
        v = v[order]
        bounds = np.searchsorted(label[v], np.arange(big.size + 1))
        for g in range(big.size):
            vs = v[bounds[g]:bounds[g + 1]]
            if k[g] < 0:  # no separating level (a small-diameter subgraph): one dense front
                add(vs, int(cparent[big[g]]))
                label[vs] = -1
            else:
                s = sep[vs]
                owner[g] = add(vs[s], int(cparent[big[g]]))
                label[vs[s]] = -1
    return _postorder(verts, parents)


def _components(rows, indices, label, n):
    """Connected components of the subgraphs (edges within one label; label -1: not in any): a component per vertex
    (-1 for unlabelled ones), numbered by smallest vertex, and their number."""
    keep = (label[rows] >= 0) & (label[rows] == label[indices])
    g = sp.csr_matrix((np.ones(int(keep.sum()), dtype=np.int8), (rows[keep], indices[keep])), shape=(n, n))
    _, lab = csgraph.connected_components(g, directed=False)
    live = np.flatnonzero(label >= 0)
    uniq, first, inv = np.unique(lab[live], return_index=True, return_inverse=True)
    rank = np.empty(uniq.size, dtype=np.int64)
    rank[np.argsort(first)] = np.arange(uniq.size)
    out = np.full(n, -1, dtype=np.int64)
    out[live] = rank[inv]
    return out, uniq.size


def _separators(rows, indices, label, count, n):
    """A vertex separator of each of ``count`` connected subgraphs (label 0..count-1), all at once: the vertices of
    one breadth-first level (from a pseudo-peripheral vertex) that have a neighbour on the next level, the level the
    smallest of the balanced ones (at least a quarter of the rest on either side). Returns the separator mask and each
    subgraph's level (-1: fewer than three levels, no separator)."""
    keep = (label[rows] >= 0) & (label[rows] == label[indices])
    r, c = rows[keep], indices[keep]
    ip = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(r, minlength=n), out=ip[1:])
    deg = np.diff(ip)
    v = np.flatnonzero(label >= 0)
    v = v[np.argsort(label[v], kind="stable")]  # by subgraph, then vertex
    seg = np.searchsorted(label[v], np.arange(count + 1))
    nv = np.diff(seg)

    def lowest_degree(cand):  # per subgraph, the candidate of least degree (then smallest vertex)
        w = v[cand[v]]
        w = w[np.lexsort((w, deg[w], label[w]))]
        _, at = np.unique(label[w], return_index=True)
        return w[at]

    start = lowest_degree(np.ones(n, dtype=bool))
    lev = _bfs(ip, c, start, n)
    for _ in range(2):  # towards a pseudo-peripheral vertex
        top = np.maximum.reduceat(lev[v], seg[:-1])
        far = np.zeros(n, dtype=bool)
        far[v] = lev[v] == top[label[v]]
        nxt = lowest_degree(far)
        if np.array_equal(nxt, start):
            break
        start = nxt  # where it is unchanged, the search from it gives the same levels again
        lev = _bfs(ip, c, start, n)
    nl = np.maximum.reduceat(lev[v], seg[:-1]) + 1
    off = np.zeros(count + 1, dtype=np.int64)
    np.cumsum(nl, out=off[1:])
    cnt = np.bincount(off[label[v]] + lev[v], minlength=int(off[-1]))
    sg = np.repeat(np.arange(count), nl)
    idx = np.arange(cnt.size) - off[sg]
    incl = np.cumsum(cnt)
    incl -= np.r_[0, incl][off[:-1]][sg]  # vertices up to each level, within its subgraph
    below = incl - cnt
    above = nv[sg] - incl
    inner = (idx >= 1) & (idx <= nl[sg] - 2)
    ok = inner & (np.minimum(below, above) >= 0.25 * (nv[sg] - cnt))
    big = np.iinfo(np.int64).max
    val = np.where(ok, cnt, big)
    least = np.minimum.reduceat(val, off[:-1])
    k = np.full(count, -1, dtype=np.int64)
    pick = np.flatnonzero(ok & (val == least[sg]))
    g, at = np.unique(sg[pick], return_index=True)
    k[g] = idx[pick[at]]  # the least populated balanced level (the first of equals)
    rest = np.flatnonzero((least == big) & (nl >= 3))
    if rest.size:  # no balanced level: the median level
        half = np.flatnonzero(incl >= 0.5 * nv[sg])
        g, at = np.unique(sg[half], return_index=True)
        med = np.full(count, 0, dtype=np.int64)
        med[g] = idx[half[at]]
        k[rest] = np.clip(med[rest], 1, nl[rest] - 2)
    kr = np.where(k[label[r]] >= 0, k[label[r]], -2)
    sep = np.zeros(n, dtype=bool)
    sep[r[(lev[r] == kr) & (lev[c] == kr + 1)]] = True
    return sep, k


def _bfs(ip, ind, start, n):
    """Breadth-first levels from one start vertex per subgraph (the adjacency ``ip``, ``ind`` has edges within
    subgraphs only): all subgraphs at once, one vectorised sweep per level. -1 where not reached."""
    lev = np.full(n, -1, dtype=np.int64)
    lev[start] = 0
    front, d = np.asarray(start, dtype=np.int64), 0
    while front.size:
        d += 1
        cnt = ip[front + 1] - ip[front]
        tot = int(cnt.sum())
        if not tot:
            break
        at = np.repeat(ip[front] - (np.cumsum(cnt) - cnt), cnt) + np.arange(tot)
        nb = ind[at]
        front = np.unique(nb[lev[nb] < 0])
        lev[front] = d
    return lev


def _postorder(verts, parents):
    """The nodes in postorder (children before their parent, every subtree contiguous; roots and siblings in creation
    order): their vertex sets and children, renumbered."""
    kids = [[] for _ in verts]
    roots = []
    for j, p in enumerate(parents):
        (kids[p] if p >= 0 else roots).append(j)
    order, stack = [], [(j, False) for j in reversed(roots)]
    while stack:
        j, done = stack.pop()
        if done:
            order.append(j)
            continue
        stack.append((j, True))
        stack.extend((c, False) for c in reversed(kids[j]))
    new = np.empty(len(verts), dtype=np.int64)
    new[order] = np.arange(len(order))
    return [verts[j] for j in order], [[int(new[c]) for c in kids[j]] for j in order]


# ------------------------------------------------------------------ numeric factorisation and selected inversion


def chain_entries(sym: Symbolic, ch: Chain, kvals, mvals, device) -> torch.Tensor:
    """C on M's pattern (in M's CSR data order) for one chain: the multifrontal factorisation of B and the selected
    inversion of its last block, in float64 on ``device``."""
    p = ch.p
    kidx, ents, outs = sym.on(device, p)
    ck = torch.from_numpy(ch.ck).to(device)
    cm = torch.from_numpy(ch.cm).to(device)
    nn = sym.nodes
    pinv, w = [None] * nn, [None] * nn
    updates = {}
    for j in range(nn):
        nj = int(sym.end[j] - sym.start[j])
        f = nj + len(sym.struct[j])
        idx, fr, fc = ents[j]
        front = torch.zeros((f, f, p, p), dtype=torch.float64, device=device)
        front[fr, fc] = kvals[idx, None, None] * ck + mvals[idx, None, None] * cm
        front = front.permute(0, 2, 1, 3).reshape(f * p, f * p)
        for c in sym.children[j]:
            u = updates.pop(c, None)
            if u is not None:
                ki = kidx[c]
                front[ki[:, None], ki[None, :]] += u
        q = nj * p
        piv = torch.linalg.inv(front[:q, :q])
        piv = 0.5 * (piv + piv.T)
        b = front[q:, :q]
        wj = b @ piv
        if b.shape[0]:
            upd = front[q:, q:] - wj @ b.T
            updates[j] = 0.5 * (upd + upd.T)
        pinv[j], w[j] = piv, wj
        del front, b
    out = torch.empty(sum(len(o[0]) for o in sym.outputs_of), dtype=torch.float64, device=device)
    fronts, pending = {}, [len(c) for c in sym.children]
    for j in reversed(range(nn)):  # parents before their children
        piv, wj = pinv[j], w[j]
        pinv[j] = w[j] = None
        par = int(sym.parent[j])
        if par < 0:
            z = piv
        else:
            ki = kidx[j]
            zss = fronts[par][ki[:, None], ki[None, :]]
            zsj = -(zss @ wj)
            zjj = piv - wj.T @ zsj
            zjj = 0.5 * (zjj + zjj.T)
            z = torch.cat([torch.cat([zjj, zsj.T], dim=1), torch.cat([zsj, zss], dim=1)], dim=0)
            pending[par] -= 1
            if pending[par] == 0:
                del fronts[par]
        oi, orow, ocol = outs[j]
        if oi.numel():
            out[oi] = z[orow, ocol]
        if pending[j]:
            fronts[j] = z
    return -out


def local_entries(cov: SparseCovariance, device=None) -> np.ndarray:
    """Sigma on M's pattern (M's CSR data order), all chains summed, as NumPy on the host. ``device``: a torch
    device for the numeric work (default the CPU); a GPU that runs out of memory falls back to the CPU."""
    from .backend import is_allocation_failure

    device = torch.device("cpu") if device is None else torch.device(device)
    sym = cov.symbolic
    try:
        kv = torch.from_numpy(values_on(sym.union, cov.k)).to(device)
        mv = torch.from_numpy(values_on(sym.union, cov.m)).to(device)
        total = torch.zeros(cov.m.nnz, dtype=torch.float64, device=device)
        for ch in cov.chains:
            total += ch.weight * chain_entries(sym, ch, kv, mv, device)
        return cov.scale2 * total.cpu().numpy()
    except Exception as err:
        if device.type == "cpu" or not is_allocation_failure(err):
            raise
        import warnings

        torch.cuda.empty_cache()
        warnings.warn(f"the selected inversion ran out of memory on {device}: on the CPU instead", RuntimeWarning,
                      stacklevel=3)
        return local_entries(cov, "cpu")
    finally:
        sym._device.clear()  # the index tensors: rebuilt in a fraction of a factorisation's time
