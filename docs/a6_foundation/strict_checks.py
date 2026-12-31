"""Independent checks for A6_STRICT_BINDING.tex. No optimizer enters the certificate."""
from fractions import Fraction as Q
import json
from math import sqrt
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parent


def product(a, b):
    out = [0]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i+j] += x*y
    return out


def integral(a):
    return sum(Q(c, j+1) for j, c in enumerate(a))


def pi_bounds():
    # Machin's identity. Even term counts give lower partial sums.
    def atan(n):
        p = sum(Q((-1)**j, (2*j+1)*n**(2*j+1)) for j in range(20))
        return p, p+Q(1, 41*n**41)
    a, b = atan(5)
    c, d = atan(239)
    lo, hi = 16*a-4*d, 16*b-4*c
    assert 3 < lo < hi < 4 and hi-lo < Q(1, 10**24)
    return lo, hi


def cell(j, a, b, c, d):
    # P interpolates values 8a,8c and derivatives b,d on 0<=t<=1.
    P = [8*a, b, 24*(c-a)-2*b-d, 16*(a-c)+b+d]
    B = product([j, 1], P)
    p = [i*(i-1)*B[i] for i in range(2, len(B))]  # B'' = (j+t)P'' + 2P'
    assert sum(P) == 8*c and sum(i*v for i, v in enumerate(P)) == d
    controls = [8*a, 8*a+Q(b, 3), 8*c-Q(d, 3), 8*c]
    lo = 0 if min(controls) <= 0 <= max(controls) else min(x*x for x in controls)
    hi = max(x*x for x in controls)
    U, V, W = product(B, B), product(P, P), product(p, p)
    WV = product(W, V)
    return (integral(U), integral(product(B, p)), integral(product(U, V)),
            integral(W), integral(WV), integral(product(WV, V)), lo, hi)


def reciprocal(row, s, sign):
    # Enclose integral p^2/(1+sP^2). Exact signed Taylor remainder
    # at the midpoint of the Bernstein interval, not a point quadrature.
    I0, I1, I2, low, high = row[3:]
    x, r = s*(high+low)/2, s*(high-low)/2
    part = (I0/(1+x) - (s*I1-x*I0)/(1+x)**2
            + (s*s*I2-2*x*s*I1+x*x*I0)/(1+x)**3)
    return part + sign*I0*r**3/((1+x)**3*(1+s*low))


def outward(q, sign, n=16):
    # round down at sign=-1, up at sign=+1
    return Q(-sign*((-sign*q*10**n)//1), 10**n)


def certify(m):
    jets = json.loads((ROOT/f"radial_{m}.json").read_text())
    assert len(jets) == 481 and jets[0][1] == 0 and jets[-1] == [0, 0]
    assert all(len(p) == 2 and all(type(x) is int for x in p) for p in jets)
    rows = [cell(j, *a, *b) for j, (a, b) in enumerate(zip(jets, jets[1:]))]
    J, cross, quart, lap = [sum(t[i] for t in rows) for i in range(4)]
    assert J > 0
    pl, ph = pi_bounds()
    sl, sh = 128*m/(ph*J), 128*m/(pl*J)
    base = (4096*lap+128*cross)/J

    def bound(s, other, sign):
        W = sum(outward(16384*reciprocal(row, other, sign)/J, sign) for row in rows)
        return outward(base+s*quart/(20*J)+W, sign, 9)

    lo, hi = bound(sl, sh, -1), bound(sh, sl, 1)
    assert lo <= hi and hi-lo < Q(1, 10000)
    print(f"exact mass {m}: F/M in [{float(lo):.9f}, {float(hi):.9f}]")
    return lo, hi


def symbolic():
    A, b, r, t, s, q, z, v, y, j, k, x = sp.symbols("A b r t s q z v y j k x", real=True)
    # Scalar real coordinates. Apply the jet identity to both components,
    # using their common r and integrating y*v = -|grad|^2.
    c = 1+A/(1+r)
    rhs = ((y+s*v)**2 + A*(y+t*(1+r)*v)**2/(1+r)
           + 2*(1-s-A*t)*(s*v**2+y*v)+(b/2-A*t*t)*r*v**2)
    e = 2*s-s**2-2*A*s*t+A*t**2
    assert sp.cancel(rhs-(c*y*y+2*y*v+b*r*v**2/2+e*v**2)) == 0
    # Neutral wave at density 3, squared frequency 1.
    B = 3*t*(1+4/(1+3*t)-2+sp.Rational(9, 20))+sp.Rational(9, 20)*t*t
    assert sp.diff(B, t).subs(t, 1) == 0
    assert sp.diff(B, t, 2).subs(t, 1) == -sp.Rational(9, 40)
    # Half Hessian evaluated on shell and mixed Taylor cancellation.
    gamma = A*q*q-b/2
    n = -gamma*r**2+A*q*q*r**3/(1+r)
    assert sp.diff(n, r, 2).subs(r, 0) == -2*gamma
    R = r+2*x*j+x*x*v**2
    f = -A*R*q*q*R/(1+R)+b*R**2/2
    assert sp.cancel(sp.diff(f, x, 2).subs(x, 0)/2
                     - sp.diff(n, r)*v**2-2*sp.diff(n, r, 2)*j**2) == 0
    # Exact auxiliary completion after integration by parts in the cross term.
    sigma = k*(1-y)
    assert sp.expand((k-2)*v**2+k*z**2-2*k*v*z
                     - (k*(z-y*v)**2-2*sigma*z*v)
                     - (k*(1-y*y)-2)*v**2) == 0
    # The sheet at minimal imaginary height has real length l and imaginary height a.
    l, a = sp.symbols("l a", real=True)
    assert sp.expand(((l+sp.I*a)**2-(l*l-a*a))**2+(2*l*a)**2) == 0
    print("symbolic cutoff, neutral Hessian, shell tangent, auxiliary and sheet identities passed")


def medium():
    for eps in [0, .01, .02, .05]:
        sigma = 2/(1+sqrt(1-2*eps))
        floor = sigma**2-sigma*sqrt(.8)+.25
        assert (.3625 >= floor) == (eps <= .01) and .3625 > sigma**2/5
        print(f"eps={eps:.2f}: vacuum floor {sigma**2/5:.10f}, bulk floor {floor:.10f}")
    s, y = Q(3, 5), Q(49, 50)
    for k in [50, 20]:
        cost = Q(29, 80)-2*s+k*(1-y)**2*s+Q(9, 5)*y*y*s*s+Q(1, 5)
        assert cost < 0
        print(f"k={k}: exact plane energy per norm {cost}")


def metric():
    rng = np.random.default_rng(1237)
    for mass in [3., 7., 10., 600.]:
        for _ in range(8):
            u, v = rng.normal(size=(2, 27))+1j*rng.normal(size=(2, 27))
            u *= sqrt(mass)/np.linalg.norm(u)
            du = 1j*u
            s = np.linspace(0, 8, len(u))
            D = np.maximum(s-1, 0)
            eta = np.clip((mass-5)/5, 0, 1)
            def S(z):
                return z-eta*np.vdot(du, z).real/mass*du
            def g(z, y):
                return (np.vdot(z, y)+np.vdot(D*S(z), D*S(y))).real
            T, charge = g(du, du), -2*g(du, v)
            corrected = v+charge*du/(2*T)
            assert np.isclose(T, mass+(1-eta)**2*np.linalg.norm(D*u)**2)
            assert np.isclose(g(v, v), charge**2/(4*T)+g(corrected, corrected))
            assert g(v, v) >= np.linalg.norm(v)**2-1e-9
    print("32 real-metric velocity square checks passed")


def surface():
    # For e(r) = -(1+r)/(1+A+r) + beta*r with beta=A/(1+A+R)^2.
    A, R, r = sp.symbols("A R r", positive=True)
    beta = A/(1+A+R)**2
    def e(t):
        return -(1+t)/(1+A+t)+beta*t
    assert sp.cancel(e(r)-e(R)-beta*(r-R)**2/(1+A+r)) == 0
    # Integrate the exact angular average for the C^2 cutoff plane wave.
    # Only the upper bound uses this trial family.
    R = sqrt(80)-5
    s = 1-4/(5+R)
    def plateau(L, order):
        t, weights = np.polynomial.legendre.leggauss(order)
        t, weights = (t+1)/2, weights/2
        x = L+t
        f = 1-10*t**3+15*t**4-6*t**5
        df = -30*t**2*(1-t)**2
        ddf = -60*t*(1-t)*(1-2*t)
        rho = R*f**2
        c = 1+4/(1+rho)
        V = .05*rho*(rho-R)**2/(5+rho)
        residual = R*c*((ddf+2*df/x+(1/c-s)*f)**2+4*s*df**2/3)
        m = 4*np.pi*(R*L**3/3+weights@(x*x*rho))
        excess = 4*np.pi*(weights@(x*x*(residual+V)))
        return excess/m**(2/3)
    for L in (10, 100, 1000, 10000):
        a, b = plateau(L, 64), plateau(L, 128)
        assert a > 0 and abs(a-b) < 1e-9*a
        print(f"trial radius {L}: excess / M^(2/3) = {b:.7f}")
    assert abs(plateau(1000, 64)/plateau(10000, 64)-1) < .001


def conservative_flow():
    """A mixed-mode Galerkin check, not a simulation of whole-space binding."""
    from scipy.integrate import solve_ivp

    modes = np.arange(-2, 3)
    n = len(modes)
    grid = np.exp(2j*np.pi*np.outer(np.arange(128)/128, modes))
    J = np.kron([[0., -1.], [1., 0.]], np.eye(n))
    I = np.eye(2*n)
    D2 = np.diag(np.tile(np.maximum(modes**2-1, 0)**2, 2))
    offset = .3625

    def potential(u):
        coeff = u[:n]+1j*u[n:]
        a = grid@coeff
        p = grid@(-modes**2*coeff)
        rho = abs(a)**2
        c = 1+4/(1+rho)
        H = np.mean(c*abs(p)**2+2*(a.conj()*p).real+.05*rho**2+offset*rho)
        g = (.1*rho+offset-4*abs(p)**2/(1+rho)**2)*a+2*p
        grad = (grid.conj().T@g-modes**2*(grid.conj().T@(c*p)))/len(grid)
        return H, np.r_[grad.real, grad.imag]

    def metric_jet(u):
        m, b = u@u, J@u
        t = (m-5)/5
        if t <= 0:
            return I+D2, np.zeros((2*n, 2*n, 2*n))
        if t < 1:
            h = np.exp(-1/t)
            eta = h/(h+np.exp(-1/(1-t)))
            deta = eta*(1-eta)*(1/t**2+1/(1-t)**2)/5
        else:
            eta, deta = 1., 0.
        w, dw = eta/m, (deta-eta/m)/m
        S = I-w*np.outer(b, b)
        dS = (-2*dw*u[:, None, None]*np.outer(b, b)
              - w*(J.T[:, :, None]*b[None, None, :]+b[None, :, None]*J.T[:, None, :]))
        return I+S@D2@S, dS@D2@S+S@D2@dS

    def rhs(_, state):
        u, v = np.split(state, 2)
        _, G = potential(u)
        g, dg = metric_jet(u)
        force = -G-np.einsum("i,ijk,k->j", v, dg, v)+.5*np.einsum("j,ijk,k->i", v, dg, v)
        return np.r_[v, np.linalg.solve(g, force)]

    def conserved(state):
        u, v = np.split(state, 2)
        g, _ = metric_jet(u)
        return np.array([potential(u)[0]+v@g@v, -2*(J@u)@g@v])

    rng = np.random.default_rng(4096)
    for mass in (3., 7.5, 14.):
        u, v = rng.normal(size=(2, 2*n))
        u *= sqrt(mass)/np.linalg.norm(u)
        v = .2*v+.35*J@u
        if mass < 5:
            assert np.array_equal(metric_jet(u)[0], I+D2)
        delta = 1e-6
        plus, minus = u+delta*v, u-delta*v
        numeric = (metric_jet(plus)[0]-metric_jet(minus)[0])/(2*delta)
        exact = np.einsum("i,ijk->jk", v, metric_jet(u)[1])
        assert np.max(abs(numeric-exact)) < 1e-7
        assert abs((potential(plus)[0]-potential(minus)[0])/(2*delta)
                   - 2*v@potential(u)[1]) < 1e-6
        path = solve_ivp(rhs, [0, 2], np.r_[u, v], method="DOP853",
                         rtol=2e-11, atol=1e-12, t_eval=np.linspace(0, 2, 81))
        assert path.success
        history = np.array([conserved(y) for y in path.y.T])
        assert np.max(abs((history-history[0])/(1+abs(history[0])))) < 1e-8
    print("3 mixed-mode flows passed derivative checks and energy and charge drift tests (< 1e-8)")


if __name__ == "__main__":
    symbolic()
    medium()
    metric()
    surface()
    conservative_flow()
    gap = 1200*(certify(1200)[0]-certify(600)[1])
    assert gap > 4
    print(f"F(radial_1200) - 2 F(radial_600) >= {gap} > 4")
