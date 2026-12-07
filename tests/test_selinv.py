"""Selected inversion (ngsrng.selinv): the exact local covariance of priors with sparse precisions from sparse
factorisations; when "auto" takes it; and traces of posteriors as the prior's trace (cached) plus the exact update."""

import pickle
import warnings

import ngsolve as ngs
import numpy as np
import pytest
import torch
from conftest import cuda_usable
from ngsolve.meshes import Make1DMesh, MakeStructured2DMesh, MakeStructured3DMesh

import ngsrng
import ngsrng.covariance as cv
import ngsrng.selinv as si
from ngsrng.covariance import as_covariance, local_covariance
from ngsrng.reference import exact_covariance, sampler_covariance

SPACES = {
    "1D-P3": lambda: ngs.H1(Make1DMesh(10), order=3),
    "2D-P1": lambda: ngs.H1(MakeStructured2DMesh(quads=False, nx=8, ny=8), order=1),
    "2D-P2-dirichlet": lambda: ngs.H1(ngs.Mesh(ngs.unit_square.GenerateMesh(maxh=0.3)), order=2, dirichlet="left"),
    "2D-quads-P2": lambda: ngs.H1(MakeStructured2DMesh(quads=True, nx=5, ny=5), order=2),
    "3D-P1": lambda: ngs.H1(MakeStructured3DMesh(hexes=False, nx=4, ny=4, nz=4), order=1),
    "3D-hexes-P2": lambda: ngs.H1(MakeStructured3DMesh(hexes=True, nx=3, ny=3, nz=3), order=2),
    "3D-P3": lambda: ngs.H1(MakeStructured3DMesh(hexes=False, nx=2, ny=2, nz=2), order=3),
}


def _gaussian(fes, spec, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # power 1 in 2D/3D is not trace class: irrelevant for these identities
        return ngsrng.Gaussian(fes, spec, dtype="float64", seed=0, **kw)


def _on_pattern(g, sigma):
    """Dense Sigma (free dofs) read on M's pattern, in sorted CSR order (the order of LocalCovariance.pattern)."""
    m = g.space.mass_free.tocsr().copy()
    m.sort_indices()
    rows = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
    return sigma[rows, m.indices]


def _assert_entries(lc, ref, rtol):
    pat = lc.pattern.tocsr().copy()
    pat.sort_indices()
    np.testing.assert_allclose(pat.data, ref, rtol=rtol, atol=rtol * np.abs(ref).max())


def test_chains_are_blocks_of_the_inverse():
    """-(B^-1)_{p-1,p-1} is the chain (K^-1 M)^q A^-1 (M K^-1)^q (odd p) or with A^-1 M A^-1 (even p)."""
    rng = np.random.default_rng(0)
    n = 7

    def spd():
        x = rng.standard_normal((n, n))
        return x @ x.T + n * np.eye(n)

    k, m = spd(), spd()
    ki = np.linalg.inv(k)
    for p in range(1, 6):
        for shift, mass in [(0.0, False), (0.7, False)] + ([(0.0, True)] if p == 1 else []):
            ch = si.chain(p, shift, mass)
            b = np.kron(ch.ck, k) + np.kron(ch.cm, m)
            c = -np.linalg.inv(b)[(p - 1) * n:, (p - 1) * n:]
            ai = np.linalg.inv(m if mass else k + shift * m)
            mid, q = (ai, (p - 1) // 2) if p % 2 else (ai @ m @ ai, (p - 2) // 2)
            outer = np.linalg.matrix_power(ki @ m, q)
            ref = outer @ mid @ outer.T
            assert np.abs(c - ref).max() < 1e-12 * np.abs(ref).max(), (p, shift, mass)


@pytest.mark.parametrize("robin", [None, 1.5])
@pytest.mark.parametrize("power", [1, 2, 3])
@pytest.mark.parametrize("name", SPACES)
def test_integer_powers_are_exact(name, power, robin):
    fes = SPACES[name]()
    g = _gaussian(fes, ngsrng.matern(4.0, power, scale=1.3, robin=robin))
    lc = local_covariance(g, "selinv")
    assert lc.exact and lc.sampler and lc.applications == 0 and "selected inversion" in lc.method
    _assert_entries(lc, _on_pattern(g, exact_covariance(g)), 1e-10)


def test_agrees_with_the_columns_method():
    fes = SPACES["2D-P2-dirichlet"]()
    g = _gaussian(fes, ngsrng.matern(4.0, 2, robin=2.0))
    a, b = local_covariance(g, "selinv"), local_covariance(g, "exact")
    assert "all columns" in b.method
    np.testing.assert_allclose(a.pattern.toarray(), b.pattern.toarray(), atol=1e-12 * abs(b.pattern).max())
    assert abs(a.trace()[0] / b.trace()[0] - 1) < 1e-12


@pytest.mark.parametrize("power", [1, 2])
def test_dg_forms(power):
    """SIPG forms couple neighbouring elements: K's pattern is larger than M's. Power 1 is sampled by the rational
    route (odd power, facet terms); the selected inversion gives the exact law."""
    fes = ngs.L2(MakeStructured2DMesh(quads=False, nx=5, ny=5), order=1, dgjumps=True)
    g = _gaussian(fes, ngsrng.matern_dg(fes, 4.0, power, robin=1.0))
    _assert_entries(local_covariance(g, "selinv"), _on_pattern(g, exact_covariance(g)), 1e-10)


def test_assembled_precision():
    fes = SPACES["2D-P1"]()

    def form(u, v):
        return (ngs.grad(u) * ngs.grad(v) + 9 * u * v) * ngs.dx + 0.5 * u * v * ngs.ds

    g = _gaussian(fes, ngsrng.AssembledPrecision(form, scale=0.7))
    _assert_entries(local_covariance(g, "selinv"), _on_pattern(g, exact_covariance(g)), 1e-10)


@pytest.mark.parametrize("power", [1.5, 2.5])
def test_fractional_powers_are_the_rational_samplers_covariance(power):
    """The sampler's covariance (K^-1 M)^n R M R (M K^-1)^n, by partial fractions: to rounding against its dense
    L L^T, and to the rational approximation's accuracy against the fractional law."""
    fes = ngs.H1(MakeStructured2DMesh(quads=False, nx=6, ny=6), order=2)
    g = _gaussian(fes, ngsrng.matern(4.0, power))
    lc = local_covariance(g, "selinv")
    assert "rational approximation" in lc.method
    _assert_entries(lc, _on_pattern(g, sampler_covariance(g)), 1e-9)
    _assert_entries(lc, _on_pattern(g, exact_covariance(g)), 1e-6)


def test_auto_takes_the_selected_inversion_by_a_fixed_rule(monkeypatch):
    fes = SPACES["2D-P1"]()
    g = _gaussian(fes, ngsrng.matern(4.0, 2))
    assert local_covariance(g) is local_covariance(g, "selinv")
    assert ngsrng.covariance_trace(g).method.startswith("selinv")
    # beyond the fixed factor size: the previous rule (here: exact by columns, the space is small)
    monkeypatch.setattr(si, "SELINV_LIMIT", 0)
    h = _gaussian(fes, ngsrng.matern(4.0, 2))
    assert "all columns" in local_covariance(h).method
    monkeypatch.setattr(cv, "AUTO_RATIO", 1e-9)
    assert not local_covariance(_gaussian(fes, ngsrng.matern(4.0, 2))).exact


def test_approximate_white_noise():
    """Chebyshev noise: the sampler only approximates the law. "auto" keeps the columns (the sampler's covariance);
    an explicit "selinv" gives the law's and says so, and is not reused as the sampler's."""
    fes = SPACES["2D-P1"]()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = ngsrng.Gaussian(fes, ngsrng.matern(4.0, 2), dtype="float64", method={"noise": "chebyshev"})
    law = local_covariance(g, "selinv")
    assert not law.sampler and "approximate white noise" in law.method
    _assert_entries(law, _on_pattern(g, exact_covariance(g)), 1e-10)
    assert cv._cached_exact(as_covariance(g)) is None
    assert "all columns" in local_covariance(g).method


def test_other_covariances_fall_back_with_a_warning():
    fes = SPACES["2D-P1"]()
    g = _gaussian(fes, ngsrng.matern(4.0, 2))
    kl = ngsrng.karhunen_loeve(g, 10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert local_covariance(kl, "selinv").applications == 0  # finite rank: exact from the factor, no warning
    u, v = fes.TnT()
    a = ngs.BilinearForm((ngs.grad(u) * ngs.grad(v) + 16 * u * v) * ngs.dx).Assemble()
    with pytest.warns(UserWarning, match="no selected inversion"):
        lc = local_covariance(a.mat.Inverse(fes.FreeDofs()), "selinv", fes=fes)
    assert "all columns" in lc.method


def test_symbolic_analysis_is_shared_by_pattern():
    fes = SPACES["3D-P1"]()
    a, b = _gaussian(fes, ngsrng.matern(4.0, 2)), _gaussian(fes, ngsrng.matern(7.0, 1, robin=1.0))
    assert as_covariance(a).sparse.symbolic is as_covariance(b).sparse.symbolic
    sym = as_covariance(a).sparse.symbolic
    assert sorted(sym.perm.tolist()) == list(range(sym.n))  # a permutation of the free dofs
    assert np.all(sym.parent[sym.parent >= 0] > np.flatnonzero(sym.parent >= 0))  # postorder: parents after children


def _posterior_setup():
    fes = ngs.H1(ngs.Mesh(ngs.unit_square.GenerateMesh(maxh=0.25)), order=2, dirichlet="bottom")
    prior = _gaussian(fes, ngsrng.matern(4.0, 2))
    pts = np.random.default_rng(3).uniform(0.1, 0.9, (8, 2))
    obs = ngsrng.LinearObservations(prior, points=pts, noise=np.linspace(0.01, 0.05, 8))
    return fes, prior, obs


def test_posteriors_use_the_priors_selected_inversion():
    fes, prior, obs = _posterior_setup()
    w = np.random.default_rng(4).uniform(0, 2, obs.m)
    lc = obs.local_covariance(w, prior_method="selinv")
    sigma = exact_covariance(obs.posterior(noise_scaling=w))
    pts = np.random.default_rng(5).uniform(0.05, 0.95, (30, 2))
    e = ngsrng.observation_operator(fes, points=pts)[:, prior.space.free]
    np.testing.assert_allclose(lc.values(e), np.einsum("ij,jk,ik->i", e.toarray(), sigma, e.toarray()), rtol=1e-9)
    assert abs(lc.trace()[0] / np.trace(sigma @ prior.space.mass_free.toarray()) - 1) < 1e-11
    assert "selected inversion" in lc.method


def test_posterior_traces_are_the_priors_plus_the_exact_update(monkeypatch):
    fes, prior, obs = _posterior_setup()
    m = prior.space.mass_free.toarray()
    scalings = [None] + [np.random.default_rng(s).uniform(0, 2, obs.m) for s in range(3)]
    for w in scalings:
        post = obs.posterior(noise_scaling=w)
        assert isinstance(as_covariance(post).update, cv._FactorisedUpdate)  # read from the factorisation
        t = ngsrng.covariance_trace(post)
        assert t.stderr == 0 and "update" in t.method
        assert abs(t.value / np.trace(exact_covariance(post) @ m) - 1) < 1e-11
    # further scalings need no applications of L or L^T: the prior's trace and (L Q)^T M (L Q) are cached
    calls = []
    for name in ("apply", "apply_t"):
        monkeypatch.setattr(prior, name, lambda *a, _f=getattr(prior, name), **k: calls.append(1) or _f(*a, **k))
    t = ngsrng.covariance_trace(obs.posterior(noise_scaling=np.full(obs.m, 0.5)))
    assert not calls and t.stderr == 0


def test_the_priors_trace_is_cached_and_an_exact_one_kept():
    fes, prior, obs = _posterior_setup()
    m = prior.space.mass_free.toarray()
    p1, p2 = obs.posterior(), obs.posterior(noise_scaling=np.full(obs.m, 3.0))
    upd = [float(np.sum(cv.update_of(as_covariance(p)).gram * cv.update_of(as_covariance(p)).d)) for p in (p1, p2)]
    a = ngsrng.covariance_trace(p1, "xnystrace", probes=20, seed=1)
    b = ngsrng.covariance_trace(p2, "xnystrace", probes=20, seed=1)
    assert a.stderr > 0 and abs((a.value - upd[0]) - (b.value - upd[1])) < 1e-12 * a.value  # one estimate
    exact = ngsrng.covariance_trace(p1, "exact")
    assert exact.stderr == 0 and abs(exact.value / np.trace(exact_covariance(p1) @ m) - 1) < 1e-11
    again = ngsrng.covariance_trace(p2, "xnystrace", probes=20, seed=1)  # the exact prior trace is kept
    assert again.stderr == 0 and abs(again.value / np.trace(exact_covariance(p2) @ m) - 1) < 1e-11


def test_traces_of_sketched_and_unpickled_posteriors():
    fes, prior, obs = _posterior_setup()
    m = prior.space.mass_free.toarray()
    post = obs.posterior(noise_scaling=np.full(obs.m, 2.0))
    twin = pickle.loads(pickle.dumps(post))
    assert getattr(twin, "_exact_update", None) is None  # the observations' factors are not pickled with it
    chain = prior.condition(points=[(0.3, 0.4)], noise=0.01).condition(points=[(0.7, 0.6)], noise=0.02)
    matheron = ngsrng.MatheronPosterior(ngsrng.LinearObservations(prior, points=[(0.5, 0.5)], noise=0.01,
                                                                  factorize=False))
    for g in (twin, chain, matheron):
        t = ngsrng.covariance_trace(g)
        assert abs(t.value / np.trace(exact_covariance(g) @ m) - 1) < 1e-8, type(g).__name__


@pytest.mark.parametrize("form", ["noise", "fe"])
def test_what_refers_to_the_observations_pickles_with_them(form):
    """A posterior's covariance source (and the update cached on the posterior) refer to the observations: they pickle
    with them, without the NGSolve copies the posteriors' maps share, and the update stays exact."""
    fes, prior, obs = _posterior_setup()
    m = prior.space.mass_free.toarray()
    post = obs.posterior(noise_scaling=np.full(obs.m, 2.0), form=form)
    post.sample(2)  # the maps now share an NGSolve copy of Q or L Q, which does not pickle
    src = as_covariance(post)
    value = ngsrng.covariance_trace(src).value  # caches the update; its U is still the observations' to make
    for twin in (pickle.loads(pickle.dumps(src)), as_covariance(pickle.loads(pickle.dumps(post)))):
        t = ngsrng.covariance_trace(twin)
        assert t.stderr == 0 and t.value == pytest.approx(value, rel=1e-13)
        np.testing.assert_allclose(cv.update_of(twin).u, obs.lq(), rtol=1e-13, atol=1e-13 * np.abs(obs.lq()).max())
    assert abs(value / np.trace(exact_covariance(post) @ m) - 1) < 1e-11
    assert obs.posterior(noise_scaling=np.full(obs.m, 2.0), form=form).sample(2).shape[1] == 2  # copies made again


def test_pointwise_families_standardise_exactly_by_selected_inversion(monkeypatch):
    monkeypatch.setattr(cv, "AUTO_RATIO", 1e-9)  # columns are "expensive" now: only the selected inversion is exact
    fes = SPACES["2D-P1"]()
    rng = ngsrng.default_rng(fes, seed=1, dtype="float64", precision=ngsrng.matern(4.0, 2))
    assert rng.info("uniform")["standardisation"] == "exact"


@pytest.mark.skipif(not cuda_usable(), reason="needs a CUDA device")
def test_on_the_device():
    fes = SPACES["3D-P1"]()
    g = ngsrng.Gaussian(fes, ngsrng.matern(4.0, 2), dtype="float64", device="cuda", method={"engine": "torch"})
    lc = local_covariance(g, "selinv", compute="device")
    _assert_entries(lc, _on_pattern(g, exact_covariance(g)), 1e-10)
    obs = ngsrng.LinearObservations(g, points=[(0.3, 0.3, 0.3), (0.6, 0.5, 0.4)], noise=0.01)
    lq = obs.lq()
    assert isinstance(obs._get_lq(), torch.Tensor)
    np.testing.assert_allclose(obs._gram(), lq.T @ (g.space.mass_free @ lq), rtol=1e-10)
