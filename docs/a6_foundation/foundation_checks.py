"""Symbolic and numerical checks for the A6 foundation closure.

Each check states the claim it tests. They support the written proofs and replace none of them.
Run: python foundation_checks.py   (SymPy, NumPy, SciPy, mpmath; under a minute)
"""
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.integrate import quad
from scipy.special import spherical_jn

done = []


def ok(name, cond):
    if not cond:
        raise SystemExit("FAILED " + name)
    done.append(name)
    print("ok ", name)


# ---------------------------------------------------------------- April 2025 manuscript
x, y, e, al = sp.symbols("x y epsilon alpha", real=True)
f = sp.Function("f")(x, y)
L2 = lambda g: sp.diff(g, x, 2) + sp.diff(g, y, 2)
dot = lambda g, h: sp.diff(g, x) * sp.diff(h, x) + sp.diff(g, y) * sp.diff(h, y)
D = f**2 + e
lap = L2(f)

ok("Eq. (88): the curvature term alpha*W*psi equals -alpha*Laplacian(psi), so (88) is linear",
   sp.simplify(al * (-lap / f) * f + al * lap) == 0)

# variation of the curvature density of Eq. (99) by direct Euler-Lagrange over the two-jet
sy = sp.symbols("s sxx syy", real=True)
dens = al * (sy[1] + sy[2])**2 / (sy[0]**2 + e)
sub = {sy[0]: f, sy[1]: sp.diff(f, x, 2), sy[2]: sp.diff(f, y, 2)}
EL = sp.diff(dens, sy[0]).subs(sub) + sp.diff(sp.diff(dens, sy[1]).subs(sub), x, 2) + sp.diff(sp.diff(dens, sy[2]).subs(sub), y, 2)
compact = 2 * al * L2(lap / D) - 2 * al * f * lap**2 / D**2
expanded = al * (2 * L2(lap) / D - 6 * f * lap**2 / D**2 - 8 * f * dot(f, lap) / D**2
                 - 4 * dot(f, f) * lap / D**2 + 16 * f**2 * dot(f, f) * lap / D**3)
printed = al * (2 * L2(lap) / D - 4 * lap**2 * f / D**2)
ok("corrected Euler-Lagrange term of Eq. (99), compact form", sp.simplify(sp.expand(EL - compact)) == 0)
ok("corrected Euler-Lagrange term of Eq. (99), all product-rule terms", sp.simplify(sp.expand(EL - expanded)) == 0)
missing = al * (-2 * f * lap**2 / D**2 - 8 * f * dot(f, lap) / D**2 - 4 * dot(f, f) * lap / D**2 + 16 * f**2 * dot(f, f) * lap / D**3)
ok("printed Eq. (103) omits exactly the listed terms", sp.simplify(sp.expand(EL - printed - missing)) == 0)
point = {f: 1 + x**2 / 2 + y / 3}
ok("the omitted terms do not vanish identically", sp.simplify(missing.subs(point).doit().subs({x: 0, y: 0, e: 1, al: 1})) != 0)

# complex extensions agreeing on real fields
a, b_, a1, b1, a2, b2 = sp.symbols("a b a1 b1 a2 b2", real=True)
u, du, lu = a + sp.I * b_, a1 + sp.I * b1, a2 + sp.I * b2
rho = a**2 + b_**2
imL = sp.im(sp.expand(sp.conjugate(u) * lu))
imG = sp.im(sp.expand(sp.conjugate(u) * du))
real_slice = {b_: 0, b1: 0, b2: 0}
ok("phase-invariant additions vanish on real fields",
   sp.simplify(imL.subs(real_slice)) == 0 and sp.simplify(imG.subs(real_slice)) == 0)
k_, X_ = sp.symbols("k X", real=True)
carrier = {a1: -k_ * b_, b1: k_ * a, a2: -k_**2 * a, b2: -k_**2 * b_}
ok("on a plane wave the current term is k |u|^2 and changes the energy", sp.expand(imG.subs(carrier) - k_ * rho) == 0)
ok("on a plane wave the phase-Laplacian term Im conj(u) Lap u vanishes", sp.expand(imL.subs(carrier)) == 0)
wave = sp.exp(sp.I * k_ * sp.sin(X_))
ok("it does not vanish on exp(i k sin x), so the complex response stays non-unique",
   sp.simplify(sp.diff(wave, X_, 2) / wave - (-sp.I * k_ * sp.sin(X_) - k_**2 * sp.cos(X_)**2)) == 0)
ok("|Lap u|^2 and (Re conj(u) Lap u)^2/|u|^2 agree on real fields only",
   sp.simplify((sp.Abs(lu)**2 - sp.re(sp.expand(sp.conjugate(u) * lu))**2 / rho).subs(real_slice)) == 0)

# ---------------------------------------------------------------- residual identities
A, q, z, U, b, t, al_ = sp.symbols("A q z U b t a", real=True)
rr = U**2
c = 1 + A / (1 + rr)
Lu = z - q * U
excess = c * Lu**2 + 2 * U * Lu + q * rr + b * rr**2 / 2
ok("excess over dilution in residual form",
   sp.simplify((excess - (z**2 + A * (z + q * rr * U)**2 / (1 + rr) - (A * q**2 - b / 2) * rr**2)).subs(q, 1 / (1 + A))) == 0)
d = A + 1 - al_ - (al_ - 1) * rr
Ga = A * q**2 * (A + 1 - al_) / d - b / 2
ok("interpolated residual: the remainder is one square",
   sp.simplify((excess - al_ * z**2 + Ga * rr**2 - (d * z + q * A * rr * U)**2 / ((1 + rr) * d)).subs(q, 1 / (1 + A))) == 0)
R = sp.symbols("R", positive=True)
ok("G_a(0) = gamma for every a", sp.simplify(Ga.subs(U, 0) - (A * q**2 - b / 2)) == 0)

# second variation on shell waves
p = lambda s: s / (1 + s)
Ur, Ui, Lr, Li, pr, pi_ = sp.symbols("Ur Ui Lr Li pr pi", real=True)
def N(tt, wr, wi):
    ur, ui, lr, li = Ur + tt * wr, Ui + tt * wi, Lr - tt * q * wr, Li - tt * q * wi
    n = ur**2 + ui**2
    return -A * p(n) * (lr**2 + li**2) + b * n**2 / 2
sec = lambda wr, wi: sp.diff(N(t, wr, wi), t, 2).subs(t, 0) / 2
avg = (sec(pr, pi_) + sec(-pi_, pr)) / 2
n0 = Ur**2 + Ui**2
P1 = 1 / (1 + n0)**2
P2 = (1 - n0) / (1 + n0)**3
W = -A * (p(n0) * q**2 - 2 * q * P1 * (Ur * Lr + Ui * Li) + P2 * (Lr**2 + Li**2)) + 2 * b * n0
ok("phase-averaged second variation on a shell wave is |phi|^2 W", sp.simplify(avg - (pr**2 + pi_**2) * W) == 0)
tail = W.subs({Lr: -q * Ur, Li: -q * Ui})
ok("on-shell tail: W = -4 gamma rho + O(rho^2)",
   sp.simplify(sp.diff(tail.subs({Ui: 0, Ur: sp.sqrt(R)}), R).subs(R, 0) + 4 * (A * q**2 - b / 2)) == 0)

# ---------------------------------------------------------------- critical Fourier constant
mp.mp.dps = 25
I4 = mp.quad(lambda s: mp.sin(s)**4 / s**2, mp.linspace(0, 40 * mp.pi, 41)) + mp.mpf(3) / 8 / (40 * mp.pi)
ok("sphere constant: integral sin^4/s^2 = pi/4, hence C_E = 2 pi", abs(I4 - mp.pi / 4) < 1e-4)
for q0, a0 in ((mp.mpf(1) / 5, mp.mpf("0.07")), (mp.mpf(1) / 2, mp.mpf(2))):
    num = mp.quad(lambda v: v**(-mp.mpf(1) / 4) / ((v - q0)**2 + a0**2), [0, q0 / 2, q0, 2 * q0, 5, 100, mp.inf])
    tau = a0 / q0
    phi = (1 + tau**2)**(-mp.mpf(1) / 4) * (1 - mp.sqrt((1 - 1 / mp.sqrt(1 + tau**2)) / 2))
    # ||u||_4^4 <= (1/4) m ||z||^2 g^2 with (pi/2) g/a the halved integral
    g = num * a0 / mp.pi
    ok(f"radial integral and phi(tau) at q={mp.nstr(q0, 3)}, a={mp.nstr(a0, 3)}", abs(mp.sqrt(q0) * g**2 - phi) < 1e-8)
    num2 = mp.quad(lambda v: mp.sqrt(v) / ((v - q0)**2 + a0**2), [0, q0 / 2, q0, 2 * q0, 5, 100, mp.inf])
    ok("sup-norm integral", abs(num2 - mp.pi * mp.sqrt((mp.sqrt(q0**2 + a0**2) + q0) / 2) / a0) < 1e-8)

A0, b0 = 4., .1
q0 = 1 / (1 + A0)
g0 = A0 * q0**2 - b0 / 2
k0 = np.sqrt(q0)
def shell_trial(ep, mass):
    amp2 = mass / (4 * np.pi * quad(lambda s: np.exp(-2 * ep * s) * np.sin(k0 * s)**2, 0, 40 / ep, limit=4000)[0])
    def dens(s):
        w = np.sqrt(amp2) * np.exp(-ep * s) * np.sin(k0 * s)
        w2 = np.sqrt(amp2) * np.exp(-ep * s) * ((ep**2 - q0) * np.sin(k0 * s) - 2 * ep * k0 * np.cos(k0 * s))
        n = (w / s)**2
        return 4 * np.pi * ((1 + A0 / (1 + n)) * w2**2 + 2 * w * w2 + q0 * w * w + b0 * n * w * w / 2)
    xs = (np.arange(400000) + .5) * (25 / ep) / 400000
    return np.sum(dens(xs)) * (25 / ep) / 400000
hi = 4 / (np.sqrt(q0) * g0)
ok("shell packets beat dilution just above 4/(sqrt(q) gamma)", shell_trial(2e-4, 1.02 * hi) < 0)
ok("and do not beat it just below", shell_trial(2e-4, .98 * hi) > 0)

# ---------------------------------------------------------------- shell weights
kap, alp = .45, .3
rs = np.linspace(.5, 60, 400)
for Nl in (10, 25):
    ls = np.arange(0, 2 * Nl + 60)
    beta = np.exp(alp * np.minimum(ls, 2 * Nl - ls))
    J = np.array([spherical_jn(l, kap * rs) for l in ls])
    Jp = np.array([spherical_jn(l, kap * rs, derivative=True) for l in ls])
    w = ((2 * ls + 1) * beta) @ J**2
    wp = 2 * kap * ((2 * ls + 1) * beta) @ (J * Jp)
    wp2 = 2 * kap * (ls[1:] * (beta[1:] - beta[:-1])) @ (J[1:] * J[:-1])
    ok(f"shell weight derivative identity, N={Nl}", np.max(np.abs(wp - wp2)) < 1e-9 * np.max(np.abs(wp)))
    ok(f"shell weight bound |w'| <= 2 kappa sinh(alpha/2) w, N={Nl}", np.all(np.abs(wp) <= 2 * kap * np.sinh(alp / 2) * w * (1 + 1e-9)))
ls = np.arange(0, 90)
val = np.array([sum((2 * l + 1) * float(mp.legendre(l, mp.cosh(alp))) * float(spherical_jn(l, kap * s))**2 for l in ls) for s in (3., 20., 40.)])
ref = np.array([np.sinh(2 * kap * s * np.sinh(alp / 2)) / (2 * kap * s * np.sinh(alp / 2)) for s in (3., 20., 40.)])
ok("addition theorem at imaginary angle: exponential growth of the limiting weight", np.allclose(val, ref, rtol=1e-8))

# ---------------------------------------------------------------- stationary identities
Dc, C1, K, B, mu, M_ = sp.symbols("D C1 K B nu M")
nehari = sp.Eq(mu * M_, Dc - C1 - 2 * K + 2 * B)
poho = sp.Eq(4 * Dc - 3 * C1 - 4 * K + 3 * B, 0)
sol = sp.solve([nehari, poho], [mu, K], dict=True)[0]
F = Dc - 2 * K + B
ok("nu M - F = B - C1 = (4/3)(K - D)",
   sp.simplify(sol[mu] * M_ - F.subs(K, sol[K]) - (B - C1)) == 0 and sp.simplify((B - C1) - sp.Rational(4, 3) * (sol[K] - Dc)) == 0)
rg = np.linspace(0, 50, 2000001)
window = np.max((1 + rg)**2 / ((1 + rg)**2 + A0) - b0 * rg)
es = 1 - np.sqrt(2 * A0 * b0) + b0 * (1 + A0) / 2
print(f"    A=4, b=0.1: energy nonnegative for all fields iff h >= {es:.6f}; any neutral state has h <= {window:.6f}")
ok("Mass #34 offset is above the all-field threshold and below the neutral-state bound", es < .3627705683884937 < window)

# ---------------------------------------------------------------- clocks
S, h, v2, mu2 = sp.symbols("S h v2 mu2", positive=True)
Dv = h - 2 * S + (1 + A) * S**2
ok("nonlocal inertia gives Klein-Gordon dispersion exactly", sp.simplify(Dv / (Dv / (v2 * (S + mu2))) - v2 * (S + mu2)) == 0)
rng = np.random.default_rng(7)
for _ in range(200):
    n = rng.integers(2, 6)
    X, Y = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    Kq, Mq = X @ X.T + .1 * np.eye(n), Y @ Y.T + .1 * np.eye(n)
    top = np.max(np.linalg.eigvals(np.linalg.solve(Mq, Kq)).real)
    Dr, Zr = 1 / np.linalg.inv(Kq)[0, 0], 1 / np.linalg.inv(Mq)[0, 0]
    good = Zr >= Dr / top * (1 - 1e-9) and Dr <= Kq[0, 0] * (1 + 1e-9)
    if not good:
        raise SystemExit("FAILED random pair")
ok("200 random positive pairs: reduced inertia >= reduced stiffness / top frequency^2", True)

print(f"{len(done)} checks passed")
