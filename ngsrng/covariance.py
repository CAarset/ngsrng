"""Covariance operators as data: pointwise variance k(x, x), traces, covariance functions and sample (Wishart)
covariances, for any Gaussian (prior, posterior, finite rank) or any covariance given as an operator.

A random function f in V_h with coefficient covariance Sigma (free dofs) has the covariance kernel
k_h(x, y) = phi(x)^T Sigma phi(y). Two facts make its diagonal cheap to represent exactly:

- k_h(x, x) on an element T involves Sigma_ij only for dofs i, j of T: the *local covariance*, i.e. the entries of
  Sigma in the sparsity pattern of the mass matrix. On T it is a polynomial of degree 2p in reference coordinates,
  so the variance is an FE function of L2(order 2p), exactly (also on curved elements, quads and hexes).
- The L2 trace is its integral: tr(C_h) = tr(Sigma M) = sum_ij Sigma_ij M_ij = int k_h(x, x) dx.

So variance maps and traces need Sigma only on local pairs, not samples. How those entries are obtained depends on
what is known about Sigma (:func:`local_covariance`):

- finite rank, Sigma = W W^T (LowRankGaussian: KL expansions, sample covariances, operator covariances and their
  posteriors): exact, r products per entry;
- a prior plus a low-rank update (posteriors, downdates, Matheron posteriors): the prior's local covariance (computed
  once, cached) plus the exact update (as in Bui-Thanh, Ghattas, Martin & Stadler 2013);
- a prior whose covariance is a rational function of sparse matrices (integer and fractional Matern powers, assembled
  precisions): "selinv", a sparse factorisation and selected inversion (:mod:`ngsrng.selinv`), exact at the cost of
  a factorisation;
- otherwise "exact" from the n_free columns Sigma e_j (batched), "lowrank" (the exact local covariance of a randomised
  low-rank part plus a Monte Carlo estimate of the residual only: the pointwise analogue of Hutch++ / Diag++), or
  "mc" (Monte Carlo).

Traces (:func:`covariance_trace`) are available from the same data or by stochastic trace estimators that use only
applications of the covariance: Hutchinson, Hutch++ (Meyer, Musco, Musco & Woodruff 2021) and XNysTrace (Epperly,
Tropp & Webber 2024). The trace of a prior plus a low-rank update is the prior's trace (by any of these, computed once
and cached on the prior) plus the exact trace of the update.
"""

import warnings
from dataclasses import dataclass, field

import ngsolve as ngs
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from .backend import compute_device, numpy_blas_threads, owned_cache, sparse_to_torch
from .randomized import euclidean_orth, gram_orth, randomized_svd
from .space import SpaceInfo, coefficient_vector

# "auto" takes the exact method while it costs at most AUTO_RATIO times the applications (of L, L^T or Sigma) of the
# estimate it would otherwise use: counted, not timed, so the choice (and the law of what depends on it, e.g. the
# standardisation of pointwise families) is the same on every machine.
AUTO_RATIO = 10
CHUNK = 256
# Values per dense temporary when Sigma is applied to many columns (256 MB in float64). Applying Sigma = L L^T to
# CHUNK columns at once made noise-space blocks of nrand x 256 values, several GB for 1e5-1e6 dofs.
BLOCK_VALUES = 2**25


def exact_applications(src, points=None) -> int:
    """Applications of L, L^T or Sigma the exact pointwise variances take: at ``points`` points when fewer than the free
    dofs (one application of L^T, or of Sigma, per point), otherwise from all columns of Sigma (one application of
    Sigma per free dof)."""
    n = src.space.nfree
    if points is not None and points < n:
        return int(points)
    return n * (2 if src.has_factor else 1)


def lowrank_applications(src, rank, samples, power_iterations) -> int:
    """Applications of L, L^T or Sigma of the "lowrank" local covariance (:func:`_basis`, plus the samples)."""
    k = min(rank, src.space.nfree)
    if src.has_factor and (src.nrand or 0) <= src.space.nfree:
        return (2 * power_iterations + 3) * k + samples
    return (2 if src.has_factor else 1) * (power_iterations + 2) * k + samples


def auto_exact(exact, estimate) -> bool:
    """Whether "auto" takes the exact method: its applications at most AUTO_RATIO times the estimate's."""
    return exact <= AUTO_RATIO * estimate


def block_columns(*rows) -> int:
    """Columns per block when applying Sigma (or L, L^T) to many vectors: at most CHUNK and at most BLOCK_VALUES
    values in the tallest (rows x columns) temporary, but at least 32, so that threaded solves stay busy."""
    return int(max(32, min(CHUNK, BLOCK_VALUES // max(1, *rows))))


def _np(x) -> np.ndarray:
    return x.detach().cpu().double().numpy() if isinstance(x, torch.Tensor) else np.asarray(x, dtype=float)


def _t(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x))


def _up(x: np.ndarray, device) -> torch.Tensor:
    """A NumPy block on a torch device (float64)."""
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64)).to(device)


# ------------------------------------------------------------------ sources


class CovarianceSource:
    """What is known about a covariance Sigma (dual -> primal, free dofs), with NumPy maps on (nfree x k) blocks.

    ``sigma``: y -> Sigma y. Optional structure: a factor Sigma = L L^T (``l``: (nrand x k) -> (nfree x k), ``lt``
    its transpose), an exact finite-rank factor ``lowrank`` (W, nfree x r, Sigma = W W^T), or ``update``: a function
    returning (prior source, U, D) with Sigma = Sigma_prior + U D U^T.

    ``device``: a torch device when the source computes on one and the set-ups should run there (``compute``); then
    ``tl``, ``tlt`` and ``tsigma`` are the same maps on float64 tensors on that device (the NumPy maps stay
    available for everything else).
    """

    def __init__(self, space, sigma, *, l=None, lt=None, nrand=None, lowrank=None, update=None, mean=None,
                 owner=None, label="", device=None, tl=None, tlt=None, tsigma=None):
        self.space, self.sigma = space, sigma
        self.l, self.lt, self.nrand = l, lt, nrand
        self.lowrank, self.update, self.label = lowrank, update, label
        self.device, self.tl, self.tlt, self.tsigma = device, tl, tlt, tsigma
        self.mean = np.zeros(space.ndof) if mean is None else mean
        self.owner = owner
        self.cache = _cache_of(owner)
        # NumPy BLAS threads during the computation: limited for the NGSolve engine, whose solves they would slow
        # down by busy-waiting between dense steps; None leaves them unchanged
        self.blas = _blas_threads(owner)

    @property
    def has_factor(self) -> bool:
        return self.l is not None

    def _sparse(self):
        if "sparse structure" not in self.cache:
            from .selinv import sparse_structure

            self.cache["sparse structure"] = (sparse_structure(self.owner) if self.owner is not None
                                              else (None, "a covariance given without its owner"))
        return self.cache["sparse structure"]

    @property
    def sparse(self):
        """Sigma as a rational function of sparse matrices (:class:`ngsrng.selinv.SparseCovariance`; a prior
        Gaussian with a PDE or assembled precision), or None. Assembled on first access, cached on the owner."""
        return self._sparse()[0]

    @property
    def sparse_reason(self) -> str:
        """Why :attr:`sparse` is None ("" otherwise)."""
        return self._sparse()[1]

    def samples(self, n, rng):
        """n zero-mean samples (nfree x n); needs a factor. On the device (torch) when the source has one; the white
        noise comes from ``rng`` (NumPy) either way. Sample j is made from the j-th run of nrand consecutive draws,
        a block of columns at a time: the noise is never formed for all n samples at once (nrand x n values), and
        the samples do not depend on the block size."""
        step = block_columns(self.nrand, self.space.nfree)
        out = None
        for i in range(0, n, step):
            noise = rng.standard_normal((min(step, n - i), self.nrand)).T
            f = self.tl(_up(noise, self.device)) if self.device is not None else self.l(noise)
            if out is None:
                out = (torch.empty((f.shape[0], n), dtype=f.dtype, device=f.device) if isinstance(f, torch.Tensor)
                       else np.empty((f.shape[0], n)))
            out[:, i:i + f.shape[1]] = f
        return out


def _blas_threads(owner):
    from .specs import OperatorCovariance

    pipeline = getattr(owner, "prior", owner)  # a MatheronPosterior runs its prior's pipeline
    if getattr(pipeline, "engine", None) == "ngsolve":
        return getattr(pipeline, "_cpu_blas_threads", 1)
    if isinstance(owner, OperatorCovariance) and isinstance(owner.apply, (ngs.BaseMatrix, ngs.BilinearForm)):
        return 1
    return None


def _cache_of(owner) -> dict:
    """A cache dict on ``owner`` for ``owner`` alone: shallow copies (e.g. posteriors derived from a prior by
    ``copy.copy``) must not share their original's results; an unpickled owner keeps its own
    (:func:`ngsrng.backend.owned_cache`)."""
    if owner is None:
        return {}
    return owned_cache(owner, "_ngsrng_covariance_cache")


def as_covariance(source, fes=None, convention=None, compute="auto") -> CovarianceSource:
    """A :class:`CovarianceSource` from a Gaussian, LowRankGaussian, MatheronPosterior, :class:`OperatorCovariance`,
    NGSolve ``BaseMatrix`` or ``BilinearForm``, or a callable (the last four need ``fes``; ``convention`` as in
    OperatorCovariance). ``compute`` (see :func:`ngsrng.backend.compute_device`): whether set-ups run on the source's
    torch device ("auto": if it is a GPU) or with NumPy on the host."""
    from .lowrank import LowRankGaussian
    from .posterior import MatheronPosterior
    from .specs import OperatorCovariance

    if isinstance(source, CovarianceSource):
        return source
    if isinstance(source, LowRankGaussian):
        s = source.space
        ops = _FiniteRank(source.b[s.free] @ source.rinv)
        dev = compute_device(compute, source, "a covariance set-up")  # a LowRankGaussian on a GPU, or None
        tops = _FiniteRank(source._factor(True)) if dev is not None else None
        return CovarianceSource(s, ops.sigma, l=ops.factor, lt=ops.factor_t, nrand=ops.w.shape[1], lowrank=ops.w,
                                mean=source.mean, owner=source, label=f"finite rank {ops.w.shape[1]}",
                                **_torch_maps(dev, tops))
    if hasattr(source, "apply") and hasattr(source, "apply_t") and hasattr(source, "space"):
        s = source.space
        step = block_columns(source.nrand, s.nfree)
        ops = _Factored(source, step)
        dev = compute_device(compute, source, "a covariance set-up")
        update = None
        if isinstance(source, MatheronPosterior):
            update = _MatheronUpdate(source, compute)
        elif getattr(source, "_exact_update", None) is not None:  # a posterior of LinearObservations
            update = _FactorisedUpdate(*source._exact_update, compute)
        elif getattr(source, "_prior", None) is not None and hasattr(source, "_maps"):
            update = _derived_update(source, compute)
        return CovarianceSource(s, ops.sigma, l=ops.factor, lt=ops.factor_t, nrand=source.nrand,
                                update=update,
                                mean=source.mean, owner=source, label=type(source).__name__,
                                **_torch_maps(dev, _TorchFactored(source, step, dev) if dev is not None else None))
    if fes is None:
        raise ValueError("a covariance given as an operator needs its space: pass fes=")
    if not isinstance(source, OperatorCovariance):
        source = OperatorCovariance(source, convention=convention)
    compute_device(compute, source, "a covariance set-up")  # "device" raises: an operator acts on NumPy blocks
    s = SpaceInfo(fes)
    return CovarianceSource(s, source.sigma(s), owner=source, label=f"operator ({source.convention})")


def _torch_maps(dev, ops) -> dict:
    if dev is None:
        return {}
    return dict(device=dev, tl=ops.factor, tlt=ops.factor_t, tsigma=ops.sigma)


class _FiniteRank:
    """Sigma = W W^T with an explicit W (nfree x r)."""

    def __init__(self, w):
        self.w = w

    def sigma(self, y):
        return self.w @ (self.w.T @ y)

    def factor(self, e):
        return self.w @ e

    def factor_t(self, y):
        return self.w.T @ y


class _Factored:
    """Sigma = L L^T through a sampler's ``apply`` (L) and ``apply_t`` (L^T), ``step`` columns at a time."""

    def __init__(self, source, step):
        self.source, self.step = source, step

    def factor(self, e):
        st = self.step
        return np.hstack([_np(self.source.apply(_t(e[:, i:i + st]))) for i in range(0, e.shape[1], st)])

    def factor_t(self, y):
        st = self.step
        return np.hstack([_np(self.source.apply_t(_t(y[:, i:i + st]))) for i in range(0, y.shape[1], st)])

    def sigma(self, y):  # block by block: never the whole nrand x k noise-space intermediate
        st = self.step
        return np.hstack([self.factor(self.factor_t(y[:, i:i + st])) for i in range(0, y.shape[1], st)])


class _TorchFactored:
    """Sigma = L L^T through a sampler's ``apply`` and ``apply_t`` on float64 tensors on its device, ``step`` columns
    at a time."""

    def __init__(self, source, step, device):
        self.source, self.step, self.device = source, step, device

    def _blocks(self, op, x):
        out = None
        for i in range(0, x.shape[1], self.step):
            col = op(x[:, i:i + self.step].contiguous()).to(torch.float64)
            if out is None:
                out = torch.empty((col.shape[0], x.shape[1]), dtype=torch.float64, device=col.device)
            out[:, i:i + col.shape[1]] = col
        return out

    def factor(self, e):
        return self._blocks(self.source.apply, e)

    def factor_t(self, y):
        return self._blocks(self.source.apply_t, y)

    def sigma(self, y):  # block by block: never the whole nrand x k noise-space intermediate
        return self._blocks(lambda b: self.factor(self.factor_t(b)), y)


class Update:
    """Sigma = Sigma_prior + U D U^T (free dofs): the prior's source, D (r x r), U (nfree x r) and its Gram matrix
    U^T M U (r x r; computed from U unless given, or made by ``gram`` on demand: e.g. on a device, without U on the
    host). ``applications``: what computing the update cost (of L, L^T or Sigma)."""

    def __init__(self, prior, u, d, gram=None, applications=0):
        self.prior, self.d, self.applications = prior, d, applications
        self._u, self._gram = u, gram

    @property
    def u(self) -> np.ndarray:
        if callable(self._u):
            self._u = self._u()
        return self._u

    @property
    def gram(self) -> np.ndarray:
        if callable(self._gram):
            self._gram = self._gram()
        if self._gram is None:
            u = self.u
            g = u.T @ (self.prior.space.mass_free @ u)
            self._gram = 0.5 * (g + g.T)
        return self._gram

    @property
    def rank(self) -> int:
        return self.d.shape[0]


def update_of(src) -> Update:
    """The :class:`Update` of a prior-plus-update source (computed once, cached on the source)."""
    if "update" not in src.cache:
        res = src.update()
        if not isinstance(res, Update):  # (prior, U, D) of a sketched update
            prior, u, d = res
            res = Update(prior, u, d, applications=2 * u.shape[1] + 20)
        src.cache["update"] = res
    return src.cache["update"]


class _MatheronUpdate:
    """Sigma = Sigma_prior - B K_d^-1 B^T of a Matheron posterior."""

    def __init__(self, source, compute="auto"):
        self.source, self.compute = source, compute
        self.prior = source.prior

    def __call__(self):
        src = self.source
        w = src.w
        return Update(as_covariance(src.prior, compute=self.compute), w, -np.eye(w.shape[1]))  # Sigma0 - W W^T


class _FactorisedUpdate:
    """Sigma = Sigma_obs.prior + (L Q) D (L Q)^T of a posterior from :class:`ngsrng.LinearObservations`, read from the
    factorisation (no sketch): D = (I + R S R^T)^-1 - I for the noise scaling S, and the Gram matrix (L Q)^T M (L Q)
    computed once per observations object (on its device after a GPU set-up)."""

    def __init__(self, obs, scaling, compute="auto"):
        self.obs, self.scaling, self.compute = obs, scaling, compute
        self.prior = obs.prior

    def __call__(self):
        obs = self.obs
        return Update(as_covariance(obs.prior, compute=self.compute), obs.lq, obs._update_matrix(self.scaling),
                      gram=obs._gram)


class _DerivedUpdate:
    """Sigma - Sigma_prior = Q D Q^T for a Gaussian derived by low-rank maps (see :func:`_derived_update`)."""

    def __init__(self, g, ranks, compute="auto"):
        self.g, self.ranks, self.compute = g, ranks, compute
        self.prior = g._prior

    def __call__(self):
        g = self.g
        prior = as_covariance(g._prior, compute=self.compute)
        n = g.space.nfree
        ell = min(int(sum(self.ranks)) + 10, n)
        y0 = np.random.default_rng(0).standard_normal((n, ell))
        if prior.device is not None:  # on the prior's device: only Q and D come back
            mine = _TorchFactored(g, block_columns(g.nrand, n), prior.device)

            def diff_t(y):
                return mine.sigma(y) - prior.tsigma(y)

            y = diff_t(_up(y0, prior.device))
            u, sv, _ = torch.linalg.svd(y, full_matrices=False)
            q = u[:, sv > (sv[0] * 1e-11 if sv.numel() else 0.0)]
            d = q.T @ diff_t(q)
            return prior, _np(q), _np(0.5 * (d + d.T))

        def diff(y):
            return _sigma(g, y) - prior.sigma(y)

        y = diff(y0)
        u, sv, _ = np.linalg.svd(y, full_matrices=False)
        q = u[:, sv > (sv[0] * 1e-11 if sv.size else 0.0)]
        d = q.T @ diff(q)
        return prior, q, 0.5 * (d + d.T)


def _derived_update(g, compute="auto"):
    """Sigma - Sigma_prior = Q D Q^T for a Gaussian derived from a prior by low-rank maps (posteriors, downdates).

    The difference has rank at most r = sum of the noise-map ranks + 2 x the FE-update ranks, so a sketch with
    r + 10 columns captures its range exactly (with probability one); D = Q^T (Sigma - Sigma_prior) Q. Cost: 2 (r + 10)
    applications of each covariance.
    """
    ranks = [getattr(m, "rank", None) for m in g._maps] + [2 * getattr(m, "rank", np.nan) for m in g._post_maps]
    if any(r is None or not np.isfinite(r) for r in ranks):
        return None
    return _DerivedUpdate(g, ranks, compute)


def _sigma(g, y):
    step = block_columns(g.nrand, g.space.nfree)
    return np.hstack([_np(g.apply(g.apply_t(_t(y[:, i:i + step])).to(torch.float64)))
                      for i in range(0, y.shape[1], step)])


# ------------------------------------------------------------------ local covariance


def _variance_projection(space: SpaceInfo):
    """L2(order 2p) space, and the same-rule projection of point values into it (exact for functions in it): the rule
    of degree 4p integrates the products of its functions exactly on affine elements (the variance is of degree 2p)."""
    from .quadrature import QuadratureRule

    p = space.order
    target = SpaceInfo(ngs.L2(space.mesh, order=2 * p))
    order = max(2 * p, 1)  # QuadratureRule's order: a rule of degree 2 order
    src = QuadratureRule(space, order)
    dst = QuadratureRule(target, order)
    e_dst = dst.evaluation_full
    lu = spla.splu((e_dst.T @ sp.diags(dst.weights) @ e_dst).tocsc())

    def project(values):
        return lu.solve(e_dst.T @ (dst.weights[:, None] * values.reshape(len(dst.weights), -1)))

    return target.fes, src.evaluation, project


@dataclass
class LocalCovariance:
    """Sigma on element-local dof pairs (free dofs): Sigma_loc = S + sum_k U_k D_k U_k^T + (Monte Carlo part).

    ``pattern``: sparse S on the pattern of M (or None); ``terms``: (U, D) pairs (D None for the identity);
    ``mc``: (A, B) with the estimate (1/s) sum_j a_j b_j^T (B is A for samples), carrying a standard error.
    ``method`` and ``applications`` (applications of Sigma, L or L^T) describe how it was computed. ``grams``: the
    terms' Gram matrices U^T M U where known (None otherwise), which make :meth:`trace` cost O(r^2) per term.
    ``sampler``: False when the entries are those of the specified law rather than of the sampler, which only
    approximates it (a selected inversion for approximate white noise: "chebyshev" or "lumped").
    """

    space: SpaceInfo
    pattern: sp.csr_matrix | None = None
    terms: list = field(default_factory=list)
    mc: tuple | None = None
    method: str = ""
    applications: int = 0
    grams: list = field(default_factory=list)
    sampler: bool = True

    def plus(self, terms, method=None, applications=0, grams=None) -> "LocalCovariance":
        """The local covariance of Sigma + sum_k U_k D_k U_k^T: ``terms`` are (U, D) pairs, U (nfree x r) and D
        (r x r, or None for the identity), e.g. a posterior update (:meth:`ngsrng.LinearObservations.posterior_update`).
        ``method`` and ``applications`` record how the terms were computed (applications of Sigma, L or L^T);
        ``grams`` optionally their U^T M U (a list like ``terms``, None where unknown)."""
        method = f"{self.method} + {len(terms)} low-rank term(s)" if method is None else method
        terms = list(terms)
        grams = list(grams) if grams is not None else [None] * len(terms)
        if len(grams) != len(terms):
            raise ValueError("grams must have one entry per term")
        return LocalCovariance(self.space, self.pattern, self.terms + terms, self.mc, method,
                               self.applications + applications, self._grams() + grams, self.sampler)

    def _grams(self) -> list:
        return list(self.grams) + [None] * (len(self.terms) - len(self.grams))

    @property
    def exact(self) -> bool:
        return self.mc is None

    def values(self, e, stderr=False):
        """Variance k_h(x, x) at points, from their evaluation matrix e (npoints x nfree); with ``stderr`` also the
        standard error of the Monte Carlo part (zero where exact)."""
        e = sp.csr_matrix(e)
        v, se = np.zeros(e.shape[0]), np.zeros(e.shape[0])
        # blocks of points: the products below have a row per point (sparse ones a local patch long, dense ones as long
        # as the low-rank terms and samples), so they are bounded by BLOCK_VALUES, not by the number of points
        width = max([1] + [u.shape[1] for u, _ in self.terms] + ([self.mc[0].shape[1]] if self.mc else []))
        patch = int(np.diff(self.pattern.indptr).max()) if self.pattern is not None and self.pattern.nnz else 1
        step = max(1, BLOCK_VALUES // (4 * max(width, patch * max(1, int(np.diff(e.indptr).max(initial=1))))))
        for i0 in range(0, e.shape[0], step):
            eb = e[i0:i0 + step]
            vb = v[i0:i0 + step]
            if self.pattern is not None:
                vb += np.asarray(eb.multiply(eb @ self.pattern).sum(axis=1)).ravel()
            for u, d in self.terms:
                eu = eb @ u
                vb += np.einsum("ij,ij->i", eu if d is None else eu @ d, eu)
            if self.mc is not None:
                a, b = self.mc
                ea = eb @ a
                t = ea * (ea if b is a else eb @ b)
                vb += t.mean(axis=1)
                se[i0:i0 + step] = t.std(axis=1, ddof=1) / np.sqrt(t.shape[1])
        return (v, se) if stderr else v

    def trace(self):
        """(tr(Sigma M), standard error): the L2 trace of the covariance operator, int k_h(x, x) dx."""
        m = self.space.mass_free
        t = 0.0
        if self.pattern is not None:
            t += float(self.pattern.multiply(m).sum())
        for (u, d), g in zip(self.terms, self._grams()):
            if g is None:
                mu = m @ u
                t += float(np.sum(u * mu)) if d is None else float(np.sum((u.T @ mu) * d))
            else:
                t += float(np.trace(g)) if d is None else float(np.sum(g * d))
        se = 0.0
        if self.mc is not None:
            a, b = self.mc
            per = np.sum(a * (m @ b), axis=0)
            t += float(per.mean())
            se = float(per.std(ddof=1) / np.sqrt(len(per)))
        return t, se

    def variance(self, stderr=False):
        """The variance k_h(x, x) as a GridFunction of L2(order 2p): exact (the FE variance is in that space). With
        ``stderr``, also the standard error of the Monte Carlo part (projected; zero for exact methods)."""
        if not hasattr(self, "_projection"):
            self._projection = _variance_projection(self.space)
        fes, e, project = self._projection
        v, se = self.values(e, stderr=True)
        out = []
        for vals in (v, se) if stderr else (v,):
            gf = ngs.GridFunction(fes)
            gf.vec.FV().NumPy()[:] = project(vals)[:, 0]
            out.append(gf)
        return tuple(out) if stderr else out[0]

    def std(self) -> ngs.CoefficientFunction:
        """Pointwise standard deviation sqrt(k_h(x, x)) (a CoefficientFunction)."""
        v = self.variance()
        return ngs.sqrt(ngs.IfPos(v, v, 0.0))


def _check_method_arg(method):
    if not isinstance(method, str):  # e.g. a space passed positionally: NGSolve's __eq__ would raise a TypeError
        raise TypeError(f"method must be a string, not {type(method).__name__} (pass a space as fes=...)")


def local_covariance(source, method="auto", *, fes=None, convention=None, rank=100, samples=None,
                     power_iterations=2, seed=0, compute="auto") -> LocalCovariance:
    """The covariance on element-local dof pairs, from which pointwise variances and traces follow.

    ``method``:

    - "auto": exact when that is cheap: finite rank; prior plus low-rank update, with the prior by "auto"; "selinv"
      for a prior with exact white noise whose factor is at most ``ngsrng.selinv.SELINV_LIMIT`` entries (a fixed
      count, so the choice is the same on every machine); "exact" at most ``AUTO_RATIO`` times the applications of
      "lowrank". "lowrank" otherwise;
    - "selinv": exact, by a sparse factorisation and selected inversion (:mod:`ngsrng.selinv`; no applications of
      Sigma), for a prior Gaussian with an integer-power PDE precision (Matern; volume, Robin and DG forms), an
      assembled precision, or a fractional power (the covariance of the rational approximation it samples, relative
      accuracy 1e-7). It gives the specified law's covariance: with exact white noise (the default) that is the
      sampler's, to the solvers' tolerance; with approximate noise ("chebyshev", "lumped") the sampler only
      approximates it (the result's ``sampler`` is False). Prior plus update: the prior's part by "selinv". Finite
      rank: as "exact". Other covariances (apply-only precisions or covariances, stationary fields) fall back to
      "exact", with a warning. In 3D its memory grows like n^(4/3) (the method string gives the factor's size);
      beyond direct factorisations, use "lowrank";
    - "exact": exact. Finite rank: from the factor. Prior plus update: the prior's local covariance (exact, cached on
      the prior) plus the exact update. Otherwise all columns Sigma e_j: n_free applications of Sigma, batched (the
      sampler's covariance);
    - "lowrank": a randomised basis Q of the dominant range (``rank`` columns, ``power_iterations`` subspace
      iterations), the exact local covariance of the part of Sigma it captures (Sigma - (I-P) Sigma (I-P)^T,
      P = Q Q^T M), and Monte Carlo with ``samples`` (default 32) samples for the residual (I-P) Sigma (I-P)^T only
      (white-noise probes for apply-only covariances). Unbiased; the error shrinks with the residual's variance, so
      it pays off for fast spectral decay (smooth fields, long correlation lengths). The basis is computed in the
      smaller of the noise space and FE space (FE space for element-local white noise: less memory and time; the
      result's ``method`` says which). For a prior plus low-rank update, applied to the prior;
    - "mc": Monte Carlo with ``samples`` (default 1000) samples (needs a sampler: not for operator covariances).

    ``compute``: where the set-up runs: "auto" (on the source's GPU, if it has one: the applications of L, L^T or
    Sigma and the dense algebra stay there, only the final blocks come to the host), "device" (the source's torch
    device, also a CPU one), "host" (NumPy on the CPU). The result is the same to rounding (the random probes come
    from NumPy either way) and is cached on the source object.
    """
    _check_method_arg(method)
    src = as_covariance(source, fes, convention, compute)
    requested = method
    if method == "auto":
        if src.lowrank is None and src.update is None and selinv_auto(src):
            method = "selinv"
        else:
            cheap = src.lowrank is not None or src.update is not None or auto_exact(
                exact_applications(src), lowrank_applications(src, rank, 32 if samples is None else samples,
                                                              power_iterations))
            method = "exact" if cheap else "lowrank"
    if method not in ("exact", "lowrank", "mc", "selinv"):
        raise ValueError("method must be 'auto', 'exact', 'selinv', 'lowrank' or 'mc'")
    if method == "selinv" and src.update is None:
        if src.lowrank is not None:  # finite rank: exact from the factor, at no cost
            method = "exact"
        elif src.sparse is None:
            warnings.warn(f"no selected inversion for this covariance ({src.label}: {src.sparse_reason}): "
                          f"method='exact' instead (all columns, {exact_applications(src)} applications)",
                          stacklevel=2)
            method = "exact"
    if samples is None:
        samples = 1000 if method == "mc" else 32
    # a prior plus update: the prior part by the requested method ("auto" stays "auto" for the prior)
    prior_method = ("auto" if requested == "auto" else method) if (
        src.update is not None and src.lowrank is None and method != "mc") else None
    if prior_method is not None:
        key = ("update", prior_method, rank, samples, power_iterations, seed)
    else:
        key = (method,) if method in ("exact", "selinv") else (method, rank, samples, power_iterations, seed)
    key += (str(src.device) if src.device is not None else "host",)
    if key in src.cache:
        return src.cache[key]
    with numpy_blas_threads(src.blas):
        lc = _local_covariance(src, method, prior_method, rank, samples, power_iterations, seed)
    src.cache[key] = lc
    return lc


def selinv_auto(src) -> bool:
    """Whether "auto" computes the exact local covariance by selected inversion: a prior with a sparse covariance
    (:attr:`CovarianceSource.sparse`), exact white noise (so that it is the sampler's covariance) and a factor of at
    most ``SELINV_LIMIT`` entries; for a prior plus update, whether its prior's is. Depends only on the Gaussian's
    specification and the mesh, never on the machine."""
    if src.lowrank is not None:
        return False
    if src.update is not None:
        return selinv_auto(as_covariance(src.update.prior))
    sc = src.sparse
    return sc is not None and sc.exact_noise and sc.fits()


def exact_method(src) -> str:
    """The method of an exact local covariance: "selinv" where "auto" would take it, else "exact"."""
    return "selinv" if selinv_auto(src) else "exact"


def _local_covariance(src, method, prior_method, rank, samples, power_iterations, seed):
    rng = np.random.default_rng(seed)
    if method == "exact" and src.lowrank is not None:
        lc = LocalCovariance(src.space, terms=[(src.lowrank, None)], method=f"exact ({src.label})")
    elif prior_method is not None:
        upd = update_of(src)
        base = local_covariance(upd.prior, prior_method, rank=rank, samples=samples, power_iterations=power_iterations,
                                seed=seed)
        lc = base.plus([(upd.u, upd.d)], f"prior ({base.method}) + exact rank-{upd.rank} update", upd.applications,
                       grams=[upd.gram])
    elif method == "exact":
        lc = _columns(src)
    elif method == "selinv":
        lc = _selinv(src)
    elif method == "lowrank":
        lc = _lowrank(src, rank, samples, power_iterations, rng)
    else:
        lc = _monte_carlo(src, samples, rng)
    return lc


def _selinv(src) -> LocalCovariance:
    """The local covariance of a prior by selected inversion (:mod:`ngsrng.selinv`), on the source's device."""
    from .selinv import local_entries

    sc = src.sparse
    pattern = sp.csr_matrix(src.space.mass_free, copy=True)
    pattern.sort_indices()
    pattern.data = local_entries(sc, src.device)
    sym = sc.symbolic
    what = "" if sc.exact_noise else "; the specified law's, which the approximate white noise only approximates"
    return LocalCovariance(src.space, pattern=pattern, applications=0, sampler=sc.exact_noise,
                           method=f"exact (selected inversion: {sc.label}; {len(sc.chains)} chain(s), factor "
                                  f"{sc.factor_entries():.2e} entries, {sym.nodes} fronts{what})")


@dataclass
class PointVariances:
    """Exact variances (E Sigma E^T)_ii at m points (see :func:`variance_at_points`), and how they were obtained."""

    values: np.ndarray
    method: str
    applications: int


def variance_at_points(source, e, *, fes=None, convention=None, compute="auto") -> PointVariances:
    """The exact variances k_h(x_i, x_i) = (E Sigma E^T)_ii at m points, from their evaluation matrix ``e`` (m x
    nfree, on the free dofs), at the cost of the points rather than of the space:

    - finite rank, or an exact local covariance already computed (cached on the source): from it, no applications;
    - fewer points than free dofs: with a factor Sigma = L L^T, the squared norms of the columns of L^T E^T (one
      application of L^T per point); otherwise the columns Sigma E^T (one application of Sigma per point). Batched,
      and on the source's device with ``compute`` as in :func:`local_covariance` (only the m values come back);
    - otherwise the exact local covariance (n_free applications, cached on the source, so other point sets of the
      same source reuse it).

    The routes agree to rounding. Results are cached on the source per evaluation matrix."""
    src = as_covariance(source, fes, convention, compute)
    e = sp.csr_matrix(e, dtype=np.float64, copy=True)  # canonicalised below, in place
    if e.shape[1] != src.space.nfree:
        raise ValueError(f"the evaluation matrix has {e.shape[1]} columns, the source {src.space.nfree} free dofs")
    e.sum_duplicates()
    e.sort_indices()
    key = ("at points", e.shape, _digest(e), str(src.device) if src.device is not None else "host")
    if key in src.cache:
        return src.cache[key]
    m, n = e.shape
    known = _cached_exact(src)
    if known is None and (src.lowrank is not None or m >= n or _selinv_cheaper(src, m)):
        known = local_covariance(src, exact_method(src))
    if known is not None:
        out = PointVariances(known.values(e), known.method, 0)
    else:
        with numpy_blas_threads(src.blas):
            out = PointVariances(_columns_at(src, e), f"exact ({'L^T' if src.has_factor else 'Sigma'} E^T at {m} "
                                 "points)", m)
    src.cache[key] = out
    return out


def _digest(e: sp.csr_matrix) -> str:
    import hashlib

    h = hashlib.blake2b(digest_size=20)
    for a in (e.indptr, e.indices, e.data):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _cached_exact(src):
    """An exact local covariance of ``src`` (of its sampler) that is already computed (any device, any exact method),
    or None."""
    for lc in src.cache.values():
        if isinstance(lc, LocalCovariance) and lc.exact and lc.sampler:
            return lc
    return None


def _selinv_cheaper(src, m) -> bool:
    """Whether the selected inversion (all of the local covariance) costs fewer flops than the variances at m points
    by one application of L^T each (estimated from the same symbolic factorisation: one solve with K's factor per
    chain stage pair). Either way the variances are exact; only the cost differs."""
    if src.update is not None or not selinv_auto(src):
        return False
    sc = src.sparse
    solves = sum((c.p + 1) // 2 for c in sc.chains)
    return sc.flops() <= m * 4.0 * sc.symbolic.entries * solves


def _columns_at(src, e) -> np.ndarray:
    """diag(E Sigma E^T), a block of points at a time: with a factor Sigma = L L^T the squared column norms of
    L^T E^T (one application of L^T per point, sums of squares); otherwise from the columns Sigma E^T, of which only
    the rows the block's points read are kept (and, on a device, come back)."""
    m, n = e.shape
    et = e.T.tocsc()
    v = np.empty(m)
    dev = src.device
    step = block_columns(n, src.nrand or 0)
    for i0 in range(0, m, step):
        i1 = min(i0 + step, m)
        blk = et[:, i0:i1].toarray()
        if src.has_factor:
            y = src.tlt(_up(blk, dev)) if dev is not None else src.lt(blk)
            v[i0:i1] = _np((y * y).sum(0)) if dev is not None else np.einsum("ij,ij->j", y, y)
            continue
        rows = e[i0:i1]
        read = np.unique(rows.indices)
        cols = np.asarray(src.sigma(blk))[read]  # operator covariances act on NumPy blocks (no device)
        v[i0:i1] = np.asarray(rows[:, read].multiply(cols.T).sum(axis=1)).ravel()
    return v


def pointwise_variance(source, method="auto", **kwargs) -> ngs.GridFunction:
    """The pointwise variance k_h(x, x) of a random function as a GridFunction of L2(order 2p) (exact for the
    exact methods; see :func:`local_covariance` for the methods and options)."""
    return local_covariance(source, method, **kwargs).variance()


def _columns(src) -> LocalCovariance:
    s = src.space
    pattern = s.mass_free.tocsc()
    rows, ptr = pattern.indices, pattern.indptr
    vals = np.empty(len(rows))
    n = s.nfree
    if src.device is not None:  # unit blocks on the device; only the pattern's entries come back
        dev = src.device
        step = block_columns(n, src.nrand or 0)
        for j0 in range(0, n, step):
            j1 = min(j0 + step, n)
            unit = torch.zeros((n, j1 - j0), dtype=torch.float64, device=dev)
            unit[torch.arange(j0, j1, device=dev), torch.arange(j1 - j0, device=dev)] = 1.0
            cols = src.tsigma(unit)
            lo, hi = ptr[j0], ptr[j1]
            col_of = np.repeat(np.arange(j1 - j0), np.diff(ptr[j0:j1 + 1]))
            vals[lo:hi] = _np(cols[torch.from_numpy(rows[lo:hi]).to(dev), torch.from_numpy(col_of).to(dev)])
        sigma = pattern.copy()
        sigma.data = vals
        return LocalCovariance(s, pattern=sigma.tocsr(), method="exact (all columns)",
                               applications=n * (2 if src.has_factor else 1))
    for j0 in range(0, n, CHUNK):
        j1 = min(j0 + CHUNK, n)
        unit = np.zeros((n, j1 - j0))
        unit[np.arange(j0, j1), np.arange(j1 - j0)] = 1.0
        cols = src.sigma(unit)
        for k, j in enumerate(range(j0, j1)):
            vals[ptr[j]:ptr[j + 1]] = cols[rows[ptr[j]:ptr[j + 1]], k]
    sigma = pattern.copy()
    sigma.data = vals
    return LocalCovariance(s, pattern=sigma.tocsr(), method="exact (all columns)",
                           applications=n * (2 if src.has_factor else 1))


def _white_noise(space):
    """White-noise sampler z = H omega ~ N(0, M) (free dofs), with H^T; and the M^-1 solve."""
    from .noise import DiagonalNoise, LocalGramNoise

    noise = DiagonalNoise(space.mass_free) if space.mass_is_diagonal else LocalGramNoise(space).explicit()
    noise.setup(torch.device("cpu"), torch.float64)
    if space.mass_is_diagonal:
        dm = space.mass_free.diagonal()[:, None]
        minv = lambda y: y / dm  # noqa: E731
    else:
        from .distributions.bernstein import SymmetricFactor  # sparse Cholesky: SuperLU was 3-100x slower

        minv = SymmetricFactor(space.mass_free).solve
    return noise, minv


def _stable_orth(mass):
    """M-orthonormaliser for powered FE-space blocks: a Euclidean QR first, then Cholesky QR in the M inner product.
    The columns of (Sigma M)^q Y spread over the eigenvalues of Sigma M to the power q, and Cholesky QR alone squares
    that spread (its Gram matrix), so it would fail or drop the small directions; after the Euclidean QR the M-Gram
    matrix is as well conditioned as M."""
    orth = gram_orth(mass)
    return lambda y: orth(euclidean_orth(y))


def _subspace_iteration(y, sigma, mass_op, orth, power_iterations):
    """M-orthonormal basis of the range of (Sigma M)^q y, re-orthonormalised after every application of Sigma."""
    for _ in range(power_iterations):
        y = sigma(mass_op @ orth(y))
    return orth(y)


def _fe_start(src, k, rng):
    """Start block of the FE-space subspace iteration, Sigma D^(1/2) Omega (D = diag M, Omega nfree x k standard
    normal), on the source's device if it has one; and its cost in applications of L, L^T or Sigma. D^(1/2) Omega is
    white noise (covariance M) up to the spectral equivalence of diag M and M, which holds uniformly in the mesh size,
    also on graded meshes (M Omega, covariance M^2, would weight the large elements); it is drawn in FE space, not in
    the noise space, where nrand x k draws would cost more than the iteration."""
    z = np.sqrt(src.space.mass_free.diagonal())[:, None] * rng.standard_normal((src.space.nfree, k))
    if src.device is not None:
        return src.tsigma(_up(z, src.device)), 2 * k
    return src.sigma(z), (2 if src.has_factor else 1) * k


def _basis(src, rank, power_iterations, rng):
    """M-orthonormal Q (nfree x k) of the dominant range, and the exact captured part as a term [Q, Y] D [Q, Y]^T
    = Q Y^T + Y Q^T - Q B Q^T (Y = Sigma M Q, B = Q^T M Y); returns (Q, term, applications, where). With a device
    source the basis is computed there and Q is returned there (the term on the host). The captured part is exact
    and the Monte Carlo residual unbiased for any Q; Q only decides how much variance is left to Monte Carlo.

    With a factor Sigma = L L^T and no more noise than free dofs (nrand <= nfree), Q is the randomised SVD of L in
    the noise space: the range of (Sigma M)^q L Omega (q = ``power_iterations``), (2q + 3) k applications of L or
    L^T. Otherwise (more noise than free dofs: element-local or stiffness-shaped white noise; or an operator
    covariance) Q comes from subspace iteration on Sigma M in FE space, on nfree x k blocks: the range of
    (Sigma M)^q Sigma D^(1/2) Omega (:func:`_fe_start`), 2 (q + 2) k applications of L or L^T, or (q + 2) k of Sigma.
    Note: the FE-space form and its analysis (half a power iteration further than the noise-space start, for one more
    application per column; the start white noise up to a mesh-independent factor) are recent and still to be
    double-checked; the measurements agree with them (same errors and standard errors as the noise-space form, less
    memory and time where nrand is several times nfree).
    """
    s = src.space
    n = s.nfree
    if src.has_factor and src.nrand <= n:
        return _noise_basis(src, rank, power_iterations, rng) + ("noise space",)
    dev = src.device  # a factor on the device (operators have no device)
    mass = s.mass_free
    mass_op = sparse_to_torch(mass, dev, torch.float64) if dev is not None else mass
    sigma = src.tsigma if dev is not None else src.sigma
    per = 2 if src.has_factor else 1  # applications of L, L^T or Sigma per application of Sigma
    k = min(rank, n)
    y, apps = _fe_start(src, k, rng)
    q = _subspace_iteration(y, sigma, mass_op, _stable_orth(mass), power_iterations)
    y = sigma(mass_op @ q)
    apps += per * (power_iterations + 1) * k
    b = _np(q.T @ (mass_op @ y))
    b = 0.5 * (b + b.T)
    r = q.shape[1]
    d = np.block([[-b, np.eye(r)], [np.eye(r), np.zeros((r, r))]])
    qy = _np(torch.cat([q, y], dim=1)) if dev is not None else np.hstack([q, y])
    return q, (qy, d), apps, "FE space"


def _noise_basis(src, rank, power_iterations, rng):
    """_basis by the randomised SVD of the factor L, in the noise space (nrand <= nfree)."""
    s = src.space
    mass = s.mass_free
    n = s.nfree
    if src.device is not None:
        mass_t = sparse_to_torch(mass, src.device, torch.float64)
        k = min(rank, n, src.nrand)
        q, sv, v = randomized_svd(src.tl, lambda y: src.tlt(mass_t @ y), src.nrand, k, oversampling=0,
                                  power_iterations=power_iterations, seed=int(rng.integers(2**31)),
                                  orth=gram_orth(mass), device=src.device)
        y = src.tl(v * sv)  # Sigma M Q = L (L^T M Q) = L V S
        b = np.diag(_np(sv) ** 2)
        apps = (2 * power_iterations + 2) * k + q.shape[1]
        r = q.shape[1]
        d = np.block([[-b, np.eye(r)], [np.eye(r), np.zeros((r, r))]])
        return q, (_np(torch.cat([q, y], dim=1)), d), apps
    k = min(rank, n, src.nrand)
    q, sv, v = randomized_svd(src.l, lambda y: src.lt(mass @ y), src.nrand, k, oversampling=0,
                              power_iterations=power_iterations, seed=int(rng.integers(2**31)),
                              orth=gram_orth(mass))
    y = src.l(v * sv)  # Sigma M Q = L (L^T M Q) = L V S
    b = np.diag(sv**2)
    apps = (2 * power_iterations + 2) * k + q.shape[1]
    r = q.shape[1]
    d = np.block([[-b, np.eye(r)], [np.eye(r), np.zeros((r, r))]])
    return q, (np.hstack([q, y]), d), apps


def _lowrank(src, rank, samples, power_iterations, rng) -> LocalCovariance:
    s = src.space
    mass = s.mass_free
    q, term, apps, where = _basis(src, rank, power_iterations, rng)
    if src.device is not None:  # residual samples on the device too; only they come back
        mass_t = sparse_to_torch(mass, src.device, torch.float64)
        f = src.samples(samples, rng)
        g = _np(f - q @ (q.T @ (mass_t @ f)))
        mc = (g, g)
        apps += samples
    elif src.has_factor:
        f = src.samples(samples, rng)
        g = f - q @ (q.T @ (mass @ f))  # residual samples (I - P) f ~ N(0, (I-P) Sigma (I-P)^T)
        mc = (g, g)
        apps += samples
    else:
        noise, minv = _white_noise(s)
        w = _np(noise.apply(_t(rng.standard_normal((noise.nrand, samples)))))
        a = src.sigma(w - mass @ (q @ (q.T @ w)))  # Sigma (I - P)^T w
        a = a - q @ (q.T @ (mass @ a))  # (I - P) Sigma (I - P)^T w;  E[a (M^-1 w)^T] = residual covariance
        mc = (a, minv(w))
        apps += samples
    return LocalCovariance(s, terms=[term], mc=mc, applications=apps,
                           method=f"low rank {q.shape[1]} (exact, basis in {where}) + Monte Carlo residual "
                                  f"({samples} samples)")


def _monte_carlo(src, samples, rng) -> LocalCovariance:
    if not src.has_factor:
        # Without a square root of Sigma, the only unbiased pointwise estimators are cross products such as
        # (Sigma w)(x) (M^-1 w)(x), whose relative variance grows like the number of dofs per correlation volume
        # (mesh dependent). They are fine for the small, rough residual in "lowrank", not on their own.
        raise ValueError("Monte Carlo variances need samples, i.e. a Gaussian with a sampler; for a covariance given "
                         "as an operator use method='exact' or 'lowrank'")
    f = _np(src.samples(samples, rng))
    return LocalCovariance(src.space, mc=(f, f), applications=samples, method=f"Monte Carlo ({samples} samples)")


# ------------------------------------------------------------------ traces


@dataclass
class TraceEstimate:
    """tr(C) = tr(Sigma M) = int k(x, x) dx (or tr(Sigma W) for a weight W), with a standard error (0 when exact) and
    the cost in applications of Sigma, L or L^T."""

    value: float
    stderr: float
    method: str
    applications: int

    def __float__(self):
        return float(self.value)


def covariance_trace(source, method="auto", *, fes=None, convention=None, probes=60, seed=0,
                     variance_method="auto", weight=None, **local_options) -> TraceEstimate:
    """The L2 trace tr(C) = tr(Sigma M) = int k(x, x) dx of a covariance, or with ``weight`` W the weighted trace
    tr(Sigma W) = E ||f - m||_W^2.

    ``weight``: a symmetric positive semidefinite map W on free-dof coefficient blocks (NumPy (nfree x k) -> (nfree x
    k), or a matrix), default the mass matrix M. For a linear image B f of the field, e.g. a PDE solution driven by f,
    W = B^T M_B B gives the mean energy E ||B (f - m)||^2 of the image in the image space's mass matrix M_B. With a
    weight, the source needs a factor Sigma = L L^T (Gaussians, low-rank models, posteriors) and the method is one of
    the randomised estimators ("auto": "xnystrace"), on A = L^T W L.

    ``method``:

    - "auto": exact when cheap (as in :func:`local_covariance`: "selinv" or "exact"), "xnystrace" otherwise;
    - "exact": from the exact local covariance (all columns, as in :func:`local_covariance`);
    - "selinv": from the local covariance by selected inversion (:func:`local_covariance`; exact, without
      applications of Sigma, for priors with sparse precisions);
    - "variance": int k(x, x) dx from :func:`local_covariance` with method ``variance_method`` and ``local_options``
      (e.g. rank, samples);
    - "hutchinson": mean of z^T Sigma z over ``probes`` white-noise probes z ~ N(0, M), or of ||f||^2 over samples
      f ~ N(0, C) when a sampler is known (same estimator law, half the cost). Error ~ sqrt(2 tr(C^2) / probes);
    - "hutch++": Hutch++ (Meyer, Musco, Musco & Woodruff 2021): the exact trace on a randomised dominant subspace
      plus Hutchinson on the rest; error ~ 1/probes for fast spectral decay;
    - "xnystrace": XNysTrace (Epperly, Tropp & Webber 2024): a Nystrom approximation with leave-one-out
      ("exchangeable") correction, using every probe for both; the most accurate per application for PSD operators.

    The randomised estimators work on the Euclidean PSD operator A = L^T M L (when a factor Sigma = L L^T is known)
    or A = H^T Sigma H (white-noise factor M = H H^T), both with tr(A) = tr(Sigma M).

    A prior plus a low-rank update U D U^T (posteriors, downdates; not with ``weight`` or "variance") has the trace
    tr(prior) + tr(D U^T M U): the update's part exact, the prior's by ``method``, computed once and cached on the
    prior (another method computes it again, except that an exact prior trace, once known, is kept for every method).
    Posteriors of :class:`ngsrng.LinearObservations` read U and D from its factorisation, so each further noise
    scaling costs O(rank^2).
    """
    _check_method_arg(method)
    src = as_covariance(source, fes, convention)
    if weight is not None:
        if method == "auto":
            method = "xnystrace"
        if method not in ("hutchinson", "hutch++", "xnystrace"):
            raise ValueError("a weighted trace needs a randomised method: 'xnystrace', 'hutch++' or 'hutchinson'")
        if not src.has_factor:
            raise ValueError("a weighted trace needs a source with a factor Sigma = L L^T (a Gaussian, a low-rank "
                             "model or a posterior), not an apply-only covariance")
    elif src.update is not None and src.lowrank is None and method in TRACE_METHODS:
        return _update_trace(src, method, probes, seed, local_options)
    if method == "auto":  # exact when the local covariance would be (it costs the same: the trace integrates it)
        if src.lowrank is not None:
            method = "exact"
        elif src.update is None and selinv_auto(src):
            method = "selinv"
        else:
            cheap = src.update is not None or auto_exact(
                exact_applications(src), lowrank_applications(src, rank=100, samples=32, power_iterations=2))
            method = "exact" if cheap else "xnystrace"
    if method in ("exact", "selinv", "variance"):
        lc = local_covariance(src, variance_method if method == "variance" else method, seed=seed, **local_options)
        value, se = lc.trace()
        return TraceEstimate(value, se, f"{method}: {lc.method}", lc.applications)
    if method not in TRACE_METHODS:
        raise ValueError("method must be 'auto', 'exact', 'selinv', 'variance', 'hutchinson', 'hutch++' or "
                         "'xnystrace'")
    with numpy_blas_threads(src.blas):
        return _randomized_trace(src, method, probes, seed, weight)


TRACE_METHODS = ("auto", "exact", "selinv", "hutchinson", "hutch++", "xnystrace")


def _update_trace(src, method, probes, seed, local_options) -> TraceEstimate:
    """tr(prior) + tr(D U^T M U) for a prior-plus-update source."""
    upd = update_of(src)
    prior = _prior_trace(upd.prior, method, probes, seed, local_options)
    value = prior.value + float(np.sum(upd.gram * upd.d))
    return TraceEstimate(value, prior.stderr, f"prior ({prior.method}) + exact rank-{upd.rank} update",
                         prior.applications + upd.applications)


def _prior_trace(prior, method, probes, seed, local_options) -> TraceEstimate:
    """The trace of a posterior's prior by ``method``, cached on the prior; an exact one (cached, or the trace of a
    cached exact local covariance) is returned for every method."""
    if ("prior trace", "exact") in prior.cache:
        return prior.cache[("prior trace", "exact")]
    known = _cached_exact(prior)
    if known is not None:
        out = TraceEstimate(known.trace()[0], 0.0, f"exact: {known.method}", known.applications)
        prior.cache[("prior trace", "exact")] = out
        return out
    key = ("prior trace", method, probes, seed, tuple(sorted(local_options.items())))
    if key not in prior.cache:
        out = covariance_trace(prior, method, probes=probes, seed=seed, **local_options)
        exact = out.stderr == 0.0 and out.method.split(":")[0] in ("exact", "selinv")
        prior.cache[("prior trace", "exact") if exact else key] = out
        return out
    return prior.cache[key]


def _randomized_trace(src, method, probes, seed, weight=None):
    rng = np.random.default_rng(seed)
    mass = src.space.mass_free
    if weight is None:
        def apply_w(y):
            return mass @ y
    elif callable(weight):
        def apply_w(y):
            return np.asarray(weight(y), dtype=float)
    else:
        def apply_w(y):
            return np.asarray(weight @ y, dtype=float)
    if src.has_factor:
        n, cost_apply, cost_quad = src.nrand, 2, 1

        def apply_a(x):
            return src.lt(apply_w(src.l(x)))

        def quad(x):
            lx = src.l(x)
            return np.sum(lx * apply_w(lx), axis=0)
    else:
        noise, _ = _white_noise(src.space)
        n, cost_apply, cost_quad = noise.nrand, 1, 1

        def apply_a(x):
            return _np(noise.apply_t(_t(src.sigma(_np(noise.apply(_t(x)))))))

        def quad(x):
            hx = _np(noise.apply(_t(x)))
            return np.sum(hx * src.sigma(hx), axis=0)

    if method == "hutchinson":
        t = quad(rng.standard_normal((n, probes)))
        return TraceEstimate(float(t.mean()), float(t.std(ddof=1) / np.sqrt(probes)), "hutchinson",
                             probes * cost_quad)
    if method == "hutch++":
        k = max(probes // 3, 1)
        q, _ = np.linalg.qr(apply_a(rng.standard_normal((n, k))))
        exact = float(np.trace(q.T @ apply_a(q)))
        g = rng.standard_normal((n, k))
        t = quad(g - q @ (q.T @ g))
        return TraceEstimate(exact + float(t.mean()), float(t.std(ddof=1) / np.sqrt(k)), "hutch++",
                             2 * k * cost_apply + k * cost_quad)
    value, se = xnystrace(apply_a, n, probes, rng)
    return TraceEstimate(value, se, "xnystrace", probes * cost_apply)


def xnystrace(apply_a, n, m, rng):
    """XNysTrace (Epperly, Tropp & Webber 2024) for a PSD operator on R^n with m probes: (estimate, standard error).

    ``apply_a``: NumPy (n x k) -> (n x k), any symmetric positive semidefinite operator (matrix-free); ``rng``: a
    ``numpy.random.Generator`` for the Gaussian probes. Public: :func:`covariance_trace` uses it for covariances.

    With Y = A Omega, G = Omega^T Y = C^T C and Z = Y C^-1 (the Nystrom approximation is Z Z^T), the leave-one-out
    estimate for probe i is tr(Z Z^T) - (||Z v_i||^2 - 1) / ||v_i||^2, v_i = C^-T e_i: the trace of the Nystrom
    approximation without probe i plus the Hutchinson correction omega_i^T (A - A_(i)) omega_i = 1 / X_ii
    (X = G^-1). A shift nu = eps ||Y||_F keeps G positive definite and is subtracted again.
    """
    om = rng.standard_normal((n, m))
    y = apply_a(om)
    nu = np.finfo(float).eps * np.linalg.norm(y)
    y = y + nu * om
    g = om.T @ y
    g = 0.5 * (g + g.T)
    for _ in range(8):
        try:
            c = np.linalg.cholesky(g).T
            break
        except np.linalg.LinAlgError:  # numerically indefinite: shift further
            extra = 10 * nu + np.finfo(float).eps * np.abs(g).max()
            y, g, nu = y + extra * om, g + extra * (om.T @ om), nu + extra
    ci = sla.solve_triangular(c, np.eye(m))  # C^-1 (upper)
    z = y @ ci
    tz = z.T @ z
    v = ci.T  # v[:, i] = C^-T e_i
    xdiag = np.sum(v * v, axis=0)
    xtx = np.einsum("ki,kl,li->i", v, tz, v)
    est = np.trace(tz) - (xtx - 1.0) / xdiag - nu * n
    return float(est.mean()), float(est.std(ddof=1) / np.sqrt(m))


# ------------------------------------------------------------------ covariance functions and sample covariances


def covariance_function(source, point, *, correlation=False, fes=None, convention=None):
    """The covariance k_h(x0, .) = Sigma phi(x0) of the value at ``point`` with the whole field, as a GridFunction
    (one application of Sigma). ``correlation=True`` divides by sqrt(k(x0, x0) k(x, x)) (exact variance by
    :func:`local_covariance`; a CoefficientFunction)."""
    from .observations import observation_operator

    src = as_covariance(source, fes, convention)
    s = src.space
    row = observation_operator(s.fes, points=np.atleast_2d(np.asarray(point, dtype=float)))
    col = src.sigma(row[:, s.free].toarray().T)
    gf = ngs.GridFunction(s.fes)
    gf.vec.FV().NumPy()[s.free] = col[:, 0]
    if not correlation:
        return gf
    v0 = float((row[:, s.free] @ col)[0, 0])
    exact = _cached_exact(src)  # an exact local covariance if already computed
    var = (exact if exact is not None else local_covariance(src)).variance()
    return gf / ngs.sqrt(v0 * ngs.IfPos(var, var, 1e-300))


def functional_covariance(source, operator=None, *, fes=None, convention=None, **observations) -> np.ndarray:
    """The covariance matrix G Sigma G^T of finitely many linear functionals of the field: point values, local
    averages, LinearForms, matrices or matrix-free maps (``operator`` and ``observations`` as in
    :func:`ngsrng.observation_operator`). Exact. With a factor Sigma = L L^T (Gaussians, low-rank models, posteriors,
    stationary fields): Y^T Y with Y = L^T G^T, one application of L^T per functional, on the field's device
    (:func:`ngsrng.observed.operator_covariance`; m applications of Sigma when Y does not fit in memory). For a
    covariance given as an operator: one application of Sigma per functional. Its diagonal is the exact variance at
    points; for a posterior it is the predictive covariance of noise-free observations."""
    from .observations import dense_if_full, observation_operator

    src = as_covariance(source, fes, convention)
    s = src.space
    g = dense_if_full(observation_operator(s.fes, operator, **observations))[:, s.free]
    if src.has_factor and hasattr(source, "apply_t") and hasattr(source, "nrand"):
        from .observed import operator_covariance

        with numpy_blas_threads(src.blas):
            k, _ = operator_covariance(source, g, s)
        return k.cpu().numpy()
    gt = g.T.tocsc() if sp.issparse(g) else g.T
    out = np.empty((g.shape[0], g.shape[0]))
    with numpy_blas_threads(src.blas):
        for i in range(0, g.shape[0], CHUNK):  # nfree x CHUNK at a time, not nfree x m
            blk = gt[:, i:i + CHUNK]
            blk = blk.toarray() if sp.issparse(blk) else np.ascontiguousarray(blk)
            out[:, i:i + CHUNK] = np.asarray(g @ src.sigma(blk))
    return 0.5 * (out + out.T)


def sample_covariance(source, n=None, *, fes=None, mean=None, seed=None, device=None):
    """The sample covariance of n samples as a finite-rank Gaussian N(m, C_n) (an ensemble model).

    ``source``: a Gaussian (or any object with ``sample``) from which n samples are drawn, or the samples themselves
    (an (n x ndof) array as returned by ``rng.normal(size=n)``, or a list of GridFunctions; then ``fes`` is needed).
    With the known mean m (default for Gaussians), C_n = (1/n) sum_j (f_j - m)(f_j - m)*, and n C_n ~ W_n(C), a
    Wishart operator with n degrees of freedom. With ``mean="sample"`` (default for given samples) the sample mean
    and 1/(n - 1): (n - 1) C_n ~ W_{n-1}(C). In both cases E[C_n] = C and
    E ||C_n - C||_HS^2 = (tr(C)^2 + ||C||_HS^2) / df, so the ensemble size needed grows with the effective rank
    tr(C)^2 / ||C||_HS^2; with few samples, long-range correlations are spurious. The result has rank <= n and
    supports everything a LowRankGaussian does (conditioning: an ensemble Kalman analysis; exact pointwise variance).
    ``device``: where the result samples (default: the source's GPU if it has one, or that of GPU samples; else the
    CPU).
    """
    from .lowrank import LowRankGaussian
    from .seeding import inherit

    if device is None:
        if hasattr(source, "sample") and hasattr(source, "space"):
            device = compute_device("auto", source) or "cpu"
        else:
            device = source.device if isinstance(source, torch.Tensor) and source.device.type != "cpu" else "cpu"
    if hasattr(source, "sample") and hasattr(source, "space"):
        space = source.space
        if n is None:
            raise ValueError("give the number of samples n")
        x = _np(source.sample(int(n)))  # ndof x n
        m = source.mean if mean is None else mean
    else:
        if fes is None:
            raise ValueError("samples need their space: pass fes=")
        space = SpaceInfo(fes)
        if isinstance(source, (list, tuple)):
            x = np.column_stack([_np(g.vec.FV().NumPy()) if hasattr(g, "vec") else _np(g) for g in source])
        else:
            x = _np(source).T
        m = "sample" if mean is None else mean
    k = x.shape[1]
    if isinstance(m, str):
        if m != "sample":
            raise ValueError("mean must be None, 'sample', or a mean function/vector")
        m, df = x.mean(axis=1), k - 1
    else:
        m, df = coefficient_vector(m, space), k
    if df < 1:
        raise ValueError("need at least two samples with the sample mean")
    b = (x - m[:, None]) / np.sqrt(df)
    out = LowRankGaussian(space.fes, b, np.eye(k), mean=m, seed=inherit(seed, source), device=device)  # seeding
    out.df = df
    out.plan["structure"] = f"sample covariance of {k} samples (Wishart, {df} degrees of freedom)"
    return out
