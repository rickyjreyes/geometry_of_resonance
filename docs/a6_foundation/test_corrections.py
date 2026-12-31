"""Regression tests for the two corrections recorded in INVENTORY.md.

1. Of the two complex-response additions, f1(rho)|Im conj(u) grad u|^2 changes the energy of a plane
   wave and f2(rho)(Im conj(u) Lap u)^2 does not. The complex response stays non-unique.
2. h >= -e_s is the condition for nonnegative energy of ALL admissible fields. It is not a condition
   on the energy of one state.

Run from this directory: python -m unittest test_corrections
"""
import re
import shutil
import subprocess
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp

from strict_checks import certify
from strict_continuation import Basis

ROOT = Path(__file__).resolve().parent
MANUSCRIPT = ROOT / "manuscript" / "A6_ADMISSIBLE_THEORY"
A, B, Q = 4., .1, .2
ALL_FIELDS = 1 - np.sqrt(2 * A * B) + B * (1 + A) / 2  # -e_s


class ComplexResponse(unittest.TestCase):
    def test_symbolic_plane_wave(self):
        x = sp.symbols("x1:4", real=True)
        k = sp.symbols("k1:4", real=True)
        p, r = sp.symbols("p r", real=True)
        u = (p + sp.I * r) * sp.exp(sp.I * sum(a * b for a, b in zip(k, x)))
        ubar = (p - sp.I * r) * sp.exp(-sp.I * sum(a * b for a, b in zip(k, x)))
        rho, k2 = p**2 + r**2, sum(a * a for a in k)
        current = [sp.im(sp.expand(sp.simplify(ubar * sp.diff(u, a)))) for a in x]
        lap = sp.im(sp.expand(sp.simplify(ubar * sum(sp.diff(u, a, 2) for a in x))))
        self.assertEqual(sp.expand(sum(j**2 for j in current) - rho**2 * k2), 0)
        self.assertEqual(sp.simplify(lap), 0)

    def test_symbolic_nonuniqueness_survives(self):
        x, a = sp.symbols("x a", real=True)
        u = sp.exp(sp.I * a * sp.sin(x))
        n = sp.im(sp.expand(sp.simplify(sp.diff(u, x, 2) / u)))  # |u| = 1
        self.assertEqual(sp.simplify(n + a * sp.sin(x)), 0)
        mean = sp.integrate(n**2, (x, 0, 2 * sp.pi)) / (2 * sp.pi) / 8  # f2 = (1 + rho)^-3
        self.assertEqual(sp.simplify(mean - a**2 / 16), 0)
        v0, v1, v2 = sp.symbols("v0:3", real=True)  # a real field and its derivatives
        self.assertEqual((sp.im(v0 * v1), sp.im(v0 * v2)), (0, 0))

    def test_spectral_energies(self):
        n = 24
        g = 2 * np.pi * np.arange(n) / n
        X = np.meshgrid(g, g, g, indexing="ij")
        f = np.fft.fftfreq(n, 1 / n)
        K = np.meshgrid(f, f, f, indexing="ij")

        def added(u):
            """Mean densities of the current term and the phase-Laplacian term, f1 = f2 = (1 + rho)^-3."""
            hat, w = np.fft.fftn(u), (1 + abs(u)**2)**-3.
            j2 = sum(np.imag(u.conj() * np.fft.ifftn(1j * k * hat))**2 for k in K)
            lap = np.fft.ifftn(-sum(k * k for k in K) * hat)
            return np.mean(w * j2), np.mean(w * np.imag(u.conj() * lap)**2)

        for amp in (.4, 1.7 * np.exp(.8j)):
            for k in ((1, 0, 0), (2, -1, 3), (0, 4, 1)):
                rho, k2 = abs(amp)**2, sum(c * c for c in k)
                current, lap = added(amp * np.exp(1j * sum(c * x for c, x in zip(k, X))))
                self.assertAlmostEqual(current, rho**2 * k2 / (1 + rho)**3, places=11)
                self.assertGreater(current, 1e-3)
                self.assertLess(lap, 1e-20)
        current, lap = added(np.exp(.7j * np.sin(X[0])))
        self.assertAlmostEqual(lap, .7**2 / 16, places=11)
        self.assertGreater(current, 1e-3)
        self.assertLess(max(added(np.cos(X[0]) + .3 * np.sin(2 * X[1]) + 0j)), 1e-20)


def packet(L):
    """(norm, F) for a plane wave at the bulk density with a C^2 edge of width L/10, by exact angular average."""
    R, s = np.sqrt(80) - 5, 1 - np.sqrt(.2)
    t, w = np.polynomial.legendre.leggauss(200)
    t, w, d = (t + 1) / 2, w / 2, L / 10
    x = L + d * t
    f = 1 - 10 * t**3 + 15 * t**4 - 6 * t**5
    df, ddf = -30 * t**2 * (1 - t)**2 / d, -60 * t * (1 - t) * (1 - 2 * t) / d**2
    rho = R * f**2
    lap2 = R * ((ddf + 2 * df / x - s * f)**2 + 4 * s * df**2 / 3)
    density = (1 + A / (1 + rho)) * lap2 - 2 * R * (df**2 + s * f**2) + B * rho**2 / 2
    core = (1 + A / (1 + R)) * R * s**2 - 2 * R * s + B * R**2 / 2
    return (4 * np.pi * (R * L**3 / 3 + d * w @ (x * x * rho)),
            4 * np.pi * (core * L**3 / 3 + d * w @ (x * x * density)))


class OffsetCondition(unittest.TestCase):
    def test_symbolic_all_field_threshold(self):
        r, h, c, ur, ui, pr, pi, a, b = sp.symbols("r h c u_r u_i p_r p_i A b", real=True)
        u2, p2, cross = ur**2 + ui**2, pr**2 + pi**2, ur * pr + ui * pi
        square = c * ((pr + ur / c)**2 + (pi + ui / c)**2)
        self.assertEqual(sp.simplify(c * p2 + 2 * cross - square + u2 / c), 0)
        # h + e(r) = -(1+r)/(1+r+A) + b r/2 + h is a square plus h + e_s
        t = sp.symbols("t", positive=True)  # t^2 = 2 A b
        e = -(1 + r) / (1 + r + a) + b * r / 2
        es = -1 + t - b * (1 + a) / 2
        gap = sp.together((e - es).subs(b, t**2 / (2 * a)))
        self.assertEqual(sp.simplify(gap - (t * (1 + r + a) - 2 * a)**2 / (4 * a * (1 + r + a))), 0)

    def test_every_field_nonnegative_at_threshold(self):
        rng = np.random.default_rng(63)
        n = 16
        f = np.fft.fftfreq(n, 1 / n)
        K2 = sum(k * k for k in np.meshgrid(f, f, f, indexing="ij"))
        low = np.inf
        for trial in range(200):
            scale = rng.uniform(.15, 1.)  # squared wavenumber unit
            hat = (rng.normal(size=(n,) * 3) + 1j * rng.normal(size=(n,) * 3)) * (K2 <= rng.integers(1, 7))
            u = np.fft.ifftn(hat)
            u *= np.sqrt(rng.uniform(.01, 20) / np.mean(abs(u)**2))
            p, rho = np.fft.ifftn(-scale * K2 * np.fft.fftn(u)), abs(u)**2
            F = np.mean((1 + A / (1 + rho)) * abs(p)**2 + 2 * (u.conj() * p).real + B * rho**2 / 2)
            low = min(low, F / np.mean(rho) + ALL_FIELDS)
        self.assertGreaterEqual(low, -1e-12)

    def test_one_field_positive_while_another_is_negative(self):
        """At h = 3/10, between the vacuum gap 1/5 and -e_s, the sign depends on the field."""
        h = Fraction(3, 10)
        self.assertTrue(Q < h < ALL_FIELDS)
        self.assertGreater(certify(600)[0] + h, Fraction(3, 50))  # rational enclosure of F/M for one trial
        for L in (300., 600.):
            m, F = packet(L)
            self.assertLess(F / m + float(h), -.03)
        ratio = [packet(L)[1] + float(h) * packet(L)[0] for L in (300., 600.)]
        self.assertAlmostEqual(ratio[1] / ratio[0], 8, delta=.5)  # volume growth: unbounded below
        m, F = packet(600.)
        self.assertGreater(F / m + ALL_FIELDS, 0)

    def test_neutral_stationary_states_of_both_signs(self):
        """Both states have q < -nu < -e_s. One has positive energy at its own offset, one negative."""
        basis = Basis(True, 80, 256)
        start, own = basis.seed, {}
        for m in (400, 600, 1200):
            start, e, nu, residual = basis.solve(m, start)
            self.assertLess(residual, 2e-10)
            self.assertTrue(Q < -nu < ALL_FIELDS)
            v, p = basis.S @ start, basis.W @ start
            rho = v**2 * basis.d
            formula = basis.dr * np.sum(A * rho * p**2 / (1 + rho)**2 - B * rho * v**2 / 2)
            self.assertAlmostEqual((e - nu), formula / m, places=9)
            own[m] = e - nu
        self.assertAlmostEqual(own[600], .0030212, places=6)
        self.assertAlmostEqual(own[1200], -.0094991, places=6)

    def test_mass_34_states(self):
        """Recorded (F/M, nu) on the finer grid of each PR 34 state, commit f967cbe, A = 4, b = 0.1."""
        states = {"M18000 n12": (-.311243, -.321116), "M18000 n15": (-.307591, -.349348),
                  "M18000 n16": (-.304964, -.356375), "M18000 n17": (-.301868, -.362212),
                  "M18000 n19": (-.294689, -.370480), "M18000 n20": (-.290776, -.373008),
                  "m1100 n12": (-.301905, -.353742), "m1100 n16": (-.303773, -.358346),
                  "m1100 n20": (-.304729, -.360805)}
        self.assertTrue(all(e - nu > 0 for e, nu in states.values()))
        below = {name for name, (_, nu) in states.items() if -nu < ALL_FIELDS}
        self.assertEqual(below, {"M18000 n12", "M18000 n15", "m1100 n12"})


# Withdrawn wording. The first group is error 1, the second error 2.
WITHDRAWN = [r"it changes carriers, currents and winding states",
             r"Adding them changes the energy of a carrier",
             r"they do not vanish on a carrier",
             r"premise about currents, not only real fields",
             r"static state with nonnegative total energy",
             r"positive-energy neutral state",
             r"fail the positive-energy condition",
             r"so its neutral states have positive energy",
             r"has positive energy when \$?h ?> ?q",
             r"neutral window"]


def flat(text):
    return re.sub(r"\s+", " ", text)


class Wording(unittest.TestCase):
    def test_withdrawn_statements_do_not_return(self):
        files = [p for p in ROOT.rglob("*") if p.suffix in {".md", ".tex", ".lean", ".py", ".txt"}
                 and p.name != Path(__file__).name]
        self.assertGreater(len(files), 30)
        for path in files:
            text = flat(path.read_text(encoding="utf-8"))
            for pattern in WITHDRAWN:
                self.assertIsNone(re.search(pattern, text), f"{path.name}: {pattern}")

    def test_nonuniqueness_and_s004_are_kept(self):
        history = flat((ROOT / "HISTORICAL_DERIVATION.md").read_text())
        self.assertIn("The complex extension is therefore not unique", history)
        self.assertIn("S004_SCOPED_NO_GO_PROVED is unchanged", history)
        self.assertIn("| Complex extension of that response | Underdetermined |", (ROOT / "INVENTORY.md").read_text())
        self.assertIn("infinite-dimensional family", flat(MANUSCRIPT.with_suffix(".tex").read_text()))

    @unittest.skipUnless(shutil.which("pdftotext"), "pdftotext is not installed")
    def test_pdf_matches_corrected_source(self):
        text = flat(subprocess.run(["pdftotext", str(MANUSCRIPT.with_suffix(".pdf")), "-"],
                                   capture_output=True, text=True, check=True).stdout)
        self.assertIn("leaves the energy of every plane wave unchanged", text)
        self.assertIn("It is not a test of one state", text)
        for old in ("Adding them changes the energy of a carrier", "neutral states have positive energy"):
            self.assertNotIn(old, text)


if __name__ == "__main__":
    unittest.main()
