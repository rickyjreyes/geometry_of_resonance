"""Run python review_checks.py with SymPy and NumPy. No repository imports."""
import sympy as s
import numpy as np

def check(expr, name):
    if s.factor(expr) != 0:
        raise AssertionError((name, expr))
    print("PASS", name)

def identities():
    r, A, b, a, z, m, Q, T, q, sig = s.symbols(
        "r A b a z m Q T q sig", positive=True)
    c = 1+A/(1+r)
    check((c-1)*c.diff(r, 2)-2*c.diff(r)**2, "affine inverse")
    check((c*r).diff(r, 3)*q**2-6*A*q**2/(1+r)**4, "carrier response")
    check(s.diff(Q**2/(4*T*m), m, 2)-Q**2/(2*T*m**3), "charge Hessian")
    # Nonlinear part of F(sqrt(a)u)/a after removing quadratic terms.
    nonlinear = -A*a*r*z/(1+a*r)+a*b*r**2/2
    check(nonlinear-a*nonlinear.subs(a, 1)
          -(a-1)*A*a*r**2*z/((1+r)*(1+a*r)), "mass comparison")
    x, y, v, p = s.symbols("x y v p", real=True)
    check(T*((v-Q*y/(2*T*m))**2+(p+Q*x/(2*T*m))**2)
          -T*(v**2+p**2)-Q*(x*p-y*v)/m
          -Q**2*(x**2+y**2)/(4*T*m**2), "velocity square")
    # Cartesian jets test all density terms in D^2 H / 2.
    X, Y, V, W, t, h = s.symbols("X Y V W t h", real=True)
    R = (x+t*v)**2+(y+t*p)**2
    D = (X+t*V)**2+(Y+t*W)**2
    R0, D0, dr = R.subs(t, 0), D.subs(t, 0), R.diff(t).subs(t, 0)
    f = c.subs(r, R)*D + b*R**2/2+h*R
    form = (c*(V**2+W**2)+2*c.diff(r)*dr*(X*V+Y*W)
            +(c.diff(r)*(v**2+p**2)+c.diff(r, 2)*dr**2/2)*D0
            +(b*r+h)*(v**2+p**2)+b*dr**2/2)
    check(f.diff(t, 2).subs(t, 0)/2-form.subs(r, R0), "real Hessian")
    # Linearized phase modulation has delta u = i sqrt(r) cos(kx).
    rate = 2*r*(c*q**2-2*q)/sig
    check(s.diff(rate/(r*q), q)-2*c/sig, "flux mismatch slope")
    d = (c*r).diff(r)*q**2-2*q+b*r+h
    at = {A:4, b:s.Rational(1,10), h:s.Rational(9,20), q:1, r:3}
    check(d.subs(at), "neutral equilibrium")
    check((2*r*d.diff(r)).subs(at)+s.Rational(3,20), "neutral saddle")

def grid(n):
    # Real Fourier Galerkin phase and wave top-energy work.
    x = np.arange(n)*2*np.pi/n
    k = np.fft.fftfreq(n, 1/n)
    def op(z, symbol):
        return np.fft.ifft(symbol*np.fft.fft(z))
    def lap(z):
        return op(z,-k*k)
    def project(z):
        return op(z,abs(k)<=5)
    def dot(z,w):
        return np.vdot(z,w).real/n
    def force(u):
        r = abs(u)**2
        y = lap(u)
        return project(lap((1+4/(1+r))*y)+2*y
                      +(.1*r+.45-4*abs(y)**2/(1+r)**2)*u)
    def K(u,v):
        r, y, w = abs(u)**2, lap(u), lap(v)
        dr = 2*(u.conj()*v).real
        c, dc, ddc = 1+4/(1+r), -4/(1+r)**2, 8/(1+r)**3
        return project(lap(c*w+dc*dr*y)+2*w
                       +(.1*r+.45+dc*abs(y)**2)*v
                       +((.1+ddc*abs(y)**2)*dr+2*dc*(y.conj()*w).real)*u)
    u = .7+.12*np.exp(1j*x)+.04j*np.cos(2*x)
    v = .4*np.sin(2*x)+.15j*np.exp(3j*x)
    w = .2j*np.cos(x)-.12*np.exp(-2j*x)
    step = 1e-5
    kv = K(u,v)
    np.testing.assert_allclose(kv,(force(u+step*v)-force(u-step*v))/(2*step),
                               rtol=1e-7,atol=1e-7)
    if abs(dot(kv,w)-dot(v,K(u,w)))>1e-9:
        raise AssertionError("Hessian symmetry")
    # Tangent derivative along the differentiated PDE, no time integrator.
    for phase in (True,False):
        vel = -1j*force(u) if phase else v
        acc = -1j*K(u,vel) if phase else -force(u)
        jerk = -K(u,vel)
        def energy(t, move):
            U = u+t*vel
            V = vel+move*t*acc
            W = acc+move*t*jerk
            return dot(V,K(U,V))+(0 if phase else dot(W,W))
        def diff(dt, move):
            return (energy(dt,move)-energy(-dt,move))/(2*dt)
        def slope(move):
            return (4*diff(1e-6,move)-diff(2e-6,move))/3
        np.testing.assert_allclose(slope(1),slope(0),rtol=2e-6,atol=2e-6)
    print("PASS grid", n, "projected variation, symmetry, phase and wave work")

if __name__ == "__main__":
    identities()
    for n in (64,128,256):
        grid(n)
