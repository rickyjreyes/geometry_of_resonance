"""Interval-arithmetic certificates for the mass threshold and the radial splitting example.

Arithmetic is Arb ball arithmetic (python-flint). Trial fields have rational coefficients in
trials.json. A trial is u = w/r on r < L and zero outside, with
    w = sum_j a_j [sin((j+1/2) pi r/L) + sin((j-1/2) pi r/L)]/2 .
Each term has a double zero at r = L, so u belongs to H^2(R^3) and every energy below is a
rigorous upper bound for the infimum at its own mass.
Run: python threshold_certificate.py   (a few seconds)
"""
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from flint import acb, arb, ctx, fmpq

ctx.prec = 80
HERE = Path(__file__).resolve().parent


def rat(s):
    s = Fraction(s)
    return fmpq(s.numerator, s.denominator)


def phi(t):
    s = (1 + t * t).sqrt()
    return (1 - ((1 - 1 / s) / 2).sqrt()) / s.sqrt()


def excludes(A, b, m):
    """True certifies E(u) > 0 for every nonzero u of mass at most m."""
    A, b, m = arb(rat(A)), arb(rat(b)), arb(rat(m))
    q = 1 / (1 + A)
    K, g = 1 / (4 * q.sqrt()), A * q * q - b / 2
    af, bf, qf = float(A.mid()), float(b.mid()), float(q.mid())
    alphas = np.concatenate([[1.], 1 + af * np.geomspace(1e-4, .5, 400), 1 + af * (1 - np.geomspace(1e-6, .5, 400))])
    sup = lambda t: m * q * q.sqrt() / (2 * arb.pi()) * t * ((1 + (1 + t * t).sqrt()) / 2).sqrt()
    grid = np.concatenate([np.geomspace(1e-9, 1e-3, 400), np.geomspace(1e-3, 1e3, 14000)[1:], np.geomspace(1e3, 1e5, 200)[1:]])
    edges = [arb(0)] + [arb(float(x)) for x in grid]
    for lo, hi in zip(edges[:-1], edges[1:]):
        Rm = sup(hi)            # sup |u|^2 increases with t, phi decreases
        rf = float(Rm.mid())
        dd = af + 1 - alphas - (alphas - 1) * rf
        val = np.where(dd > 0, (af * qf**2 * (af + 1 - alphas) / np.where(dd > 0, dd, 1) - bf / 2) / alphas, np.inf)
        a = arb(float(alphas[int(np.argmin(val))]))
        d = A + 1 - a - (a - 1) * Rm
        G = A * q * q * (A + 1 - a) / d - b / 2
        if not (d > 0 and a > G * K * m * phi(lo)):
            return False
    return bool(1 > g * K * m * phi(edges[-1]))


def energy(d):
    A, b, L, S = acb(rat(d["A"])), acb(rat(d["b"])), d["L"], d["scale"]
    n = len(d["numerators"])
    k = [acb(2 * j + 1) / 2 * acb.pi() / L for j in range(n + 1)]
    c = [acb(0)] * (n + 1)
    for j, a in enumerate(d["numerators"], 1):
        c[j] += acb(fmpq(a, 2 * S))
        c[j - 1] += acb(fmpq(a, 2 * S))

    def jet(r):
        u = l = acb(0)
        for cj, kj in zip(c, k):
            s = cj * kj * (kj * r).sinc()
            u += s
            l -= kj * kj * s
        return u, l

    def fF(r, _):
        u, l = jet(r)
        h = u * u
        return 4 * acb.pi() * r * r * ((1 + A / (1 + h)) * l * l + 2 * u * l + b * h * h / 2)

    def fM(r, _):
        return 4 * acb.pi() * r * r * jet(r)[0]**2

    F = M = acb(0)
    for i in range(2 * L):
        x, y = acb(i) / 2, acb(i + 1) / 2
        F += acb.integral(fF, x, y, rel_tol=arb(2)**-40, abs_tol=arb(2)**-30)
        M += acb.integral(fM, x, y, rel_tol=arb(2)**-40, abs_tol=arb(2)**-30)
    return F.real, M.real


def need(cond, text):
    if not cond:
        raise SystemExit("FAILED " + text)
    print("certified", text)


print("Lower bounds: no nonzero field of mass <= m beats or ties dilution")
for A, b, m in (("4", "1/10", "42"), ("13/2", "171/2000", "71"), ("5/2", "1/5", "34"), ("1", "1/10", "18"), ("20", "1/100", "228")):
    q = 1 / (1 + arb(rat(A)))
    g = arb(rat(A)) * q * q - arb(rat(b)) / 2
    need(excludes(A, b, m), f"m_* > {m} at A={A}, b={b}; unimproved {(4 * q.sqrt() / g).str(6, radius=False)}, upper {(4 / q.sqrt() / g).str(7, radius=False)}")

T = json.loads((HERE / "trials.json").read_text())
print("Radial splitting at A=4, b=1/10")
F6, M6 = energy(T["radial_600"])
F12, M12 = energy(T["radial_1200"])
print("  T:", F6, M6)
print("  V:", F12, M12)
rest = M12 - 2 * M6
need(rest > 0, "mass(V) > 2 mass(T)")
split = 2 * F6 - rest / 5
need(split < F12, f"two copies of T plus dilute remainder reach {split.str(8, radius=False)} < F(V) = {F12.str(8, radius=False)} at equal mass")

print("Finite-amplitude binding below the small-amplitude value 4/(sqrt(q) gamma)")
for name in ("threshold_A300", "threshold_A1000_b1e-5", "threshold_A1000_b1e-4"):
    d = T[name]
    F, M = energy(d)
    A, b = arb(rat(d["A"])), arb(rat(d["b"]))
    q = 1 / (1 + A)
    mc = 4 / (q.sqrt() * (A * q * q - b / 2))
    need(F + q * M < 0 and M < mc, f"A={d['A']}, b={d['b']}: E={(F + q * M).str(6, radius=False)} < 0 at m={M.str(7, radius=False)} = {(M / mc).str(4, radius=False)} of {mc.str(7, radius=False)}")
