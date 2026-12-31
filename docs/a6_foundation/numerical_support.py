"""Numerical support, separate from the proofs and the interval certificates.

radial   Radial minimization on growing balls at A=4, b=0.1. Fields u = w/r lie in H^2_0 of the ball,
         so negative values of E = F + qM are variational upper bounds up to quadrature error.
axisym   Axisymmetric states computed with the solver of Mass #34. Give the path of its
         validation/scale_winding_mass/source/closure.py at commit f967cbe:
         python numerical_support.py axisym PATH CASE     (CASE indexes AXISYM below)
"""
import importlib.util
import sys

import numpy as np
from scipy.optimize import brentq, minimize

A, B = 4., .1
Q = 1 / (1 + A)
MC = 4 / (np.sqrt(Q) * (A * Q * Q - B / 2))


class Ball:
    def __init__(s, L, kmax):
        n = int(kmax * L / np.pi)
        p = 4 * n
        s.L, s.r, s.dr = L, (np.arange(p) + .5) * L / p, L / p
        kh = (np.arange(n + 1) + .5) * np.pi / L
        S = np.sin(np.outer(s.r, kh))
        s.W = (S[:, 1:] + S[:, :-1]) / 2
        s.V = -(S[:, 1:] * kh[1:]**2 + S[:, :-1] * kh[:-1]**2) / 2
        s.k = np.arange(1, n + 1) * np.pi / L

    def value(s, a):
        w, v, r, W = s.W @ a, s.V @ a, s.r, 4 * np.pi * s.dr
        n = (w / r)**2
        c, cp = 1 + A / (1 + n), -A / (1 + n)**2
        E = W * np.sum(c * v * v + 2 * w * v + Q * w * w + B * n * w * w / 2)
        g = s.W.T @ (W * (2 * cp * w / r**2 * v * v + 2 * v + 2 * Q * w + 2 * B * n * w)) + s.V.T @ (W * (2 * c * v + 2 * w))
        return E, g, W * np.sum(w * w), s.W.T @ (2 * W * w)

    def solve(s, m, a):
        d = 1 / np.sqrt((s.k**2 - Q)**2 + Q / s.L**2 + 1e-6)

        def fun(y):
            M0 = 4 * np.pi * s.dr * np.sum((s.W @ (d * y))**2)
            t = np.sqrt(m / M0)
            E, g, _, gm = s.value(t * d * y)
            x = t * d * y
            return 1e3 * E / m, 1e3 / m * d * t * (g - (g @ x) / (gm @ x) * gm)
        o = minimize(fun, a / d / np.linalg.norm(a / d), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=1500, maxfun=3000, ftol=1e-15, gtol=1e-10, maxcor=30))
        x = d * o.x
        return x * np.sqrt(m / (4 * np.pi * s.dr * np.sum((s.W @ x)**2))), o.fun * m / 1e3


def radial():
    print(f"small-amplitude onset 4/(sqrt(q) gamma) = {MC:.4f}")
    for L, kmax in ((60, 4), (120, 3), (240, 2)):
        s = Ball(L, kmax)
        a = [np.exp(-30 * (s.k - np.sqrt(Q))**2)]

        def E(f):
            a[0], e = s.solve(f * MC, a[0])
            return e
        f = brentq(E, 1.9, 1.0, xtol=2e-3)
        w = s.W @ a[0]
        below = [E(x) for x in (.98, .9, .7)]
        print(f"ball {L:4d}: binding starts at {f:.3f} x that value, central density {(w[0] / s.r[0])**2:.4f}; E>0 at 0.98, 0.9, 0.7: {all(x > 0 for x in below)}", flush=True)
    s = Ball(32, 6)
    for m in (600., 1200.):
        best = min(s.solve(m, np.linalg.lstsq(s.W, np.sin(.6 * s.r) * np.exp(-s.r**2 / 2 / d**2), rcond=None)[0])[1] for d in (3, 5, 7))
        print(f"radial mass {m:.0f}: F/M = {best / m - Q:.5f}", flush=True)


# mass, winding, Rmax, Zmax, spacing, seed: (envelope radius, envelope height, axial phase) or ring radius
AXISYM = [(1200, 0, 14, 28, .3, (4, 6, 0)), (1200, 0, 14, 28, .2, (4, 6, 0)),
          (2400, 0, 15, 34, .3, (5, 8, 1)), (4800, 0, 16, 34, .3, (7, 7, 1)),
          (12000, 0, 18, 36, .4, (9, 9, 1)), (12000, 0, 18, 36, .3, (9, 9, 1)),
          (18000, 0, 20, 40, .4, (10, 12, 1)), (18000, 0, 20, 34, .3, (10, 12, 1)),
          (11976, 12, 40, 12, .4, 22.1), (18000, 16, 44, 14, .4, 28.)]


def axisym(path, case):
    spec = importlib.util.spec_from_file_location("closure", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m, n, R, Z, h, seed = AXISYM[case]
    s = mod.Wound(n, A, B, R, Z, h)
    if n:
        u = s.ring(seed, 10.)
    else:
        env = np.exp(-(s.R / seed[0])**4 / 2 - (s.Z / seed[1])**4 / 2)
        u = env * (np.exp(.72j * s.Z) if seed[2] else np.cos(.72 * s.Z)) + 0j
    o = s.minimise(u, float(m), 900, 5e-7)
    v = np.abs(s.v.reshape(s.Nr, s.Nz))
    print(f"mass {m} winding {n} spacing {h}: F/M={o['e']:.5f} nu={o['nu']:.5f} residual={o['res']:.1e} edge={max(v[-1].max(), v[:, 0].max(), v[:, -1].max()) / v.max():.1e}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["axisym"]:
        axisym(sys.argv[2], int(sys.argv[3]))
    else:
        radial()
