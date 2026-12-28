"""Independent algebra and transcript checks. Run with Python and SymPy."""
from pathlib import Path
import hashlib
import sys
import sympy as s


def exact(label, expression):
    residual = s.factor(expression)
    if residual != 0:
        raise AssertionError((label, residual))
    print("PASS", label)


A, b, m, x, y, t, w, d, a, k, h = s.symbols("A b m x y t w d a k h", positive=True)
u, v, f, g = s.symbols("u v f g", real=True)
q = 1/(1+A)
r = u*u + v*v
c = 1 + A/(1+r)
density = c*(f*f+g*g) + 2*(u*f+v*g) + b*r*r/2 + q*r
z2 = (f+q*u)**2+(g+q*v)**2
square = (f+q*(1+r)*u)**2+(g+q*(1+r)*v)**2
exact("two-component coercive identity", density-z2-A*square/(1+r)+(A*q*q-b/2)*r*r)
exact("critical radial weight", s.Rational(5,4)*2-2-s.Rational(1,2))
exact("radial substitution", (s.Rational(1,2)-1)/2+s.Rational(1,4))
exact("velocity square", f*f+g*g-((f-x*v/(2*m))**2+(g+x*u/(2*m))**2
      + x*x/(4*m)).subs(m,r) - (x*(v*f-u*g)-x*x/2)/r)
exact("charged interval", (w*w-d)*m + x*x/(4*m) - w*x
      - m*((x/(2*m)-w)**2-d))
exact("two endpoints", (x-2*m*(w-s.sqrt(d)))*(x-2*m*(w+s.sqrt(d)))
      -4*m*((w*w-d)*m + x*x/(4*m)-w*x))
exact("proportional charge split", (x*t/m)**2/(4*t)+(x-x*t/m)**2/(4*(m-t))-x*x/(4*m))
exact("record slope", ((x+y)**2-x*x)/(4*m)-y*(2*x+y)/(4*m))
V = a*(1+A/(1+a))*k**4-2*k*k*a + h*a + b*a*a/2
exact("carrier force", s.diff(V,a)-(1+A/(1+a)**2)*k**4+2*k*k-h-b*a)
exact("bulk energy", (-1/(1+4/(1+a))+a/20).subs(a,s.sqrt(80)-5)
      -(-1+s.sqrt(s.Rational(4,5))-s.Rational(1,4)))
h0 = s.Rational("0.3627705683884937")
floor = (s.sqrt(h0-s.Rational(1,5))-s.sqrt(s.Rational(21,20)-s.sqrt(s.Rational(4,5))))**2
assert s.Rational("0.00008138") < floor < s.Rational("0.00008139")
assert all(s.Rational(x) > floor for x in ("0.000810017757", "0.000558372739"))
print("NUMERICALLY VERIFIED squared-frequency lower endpoint", s.N(floor, 13))
if len(sys.argv) == 2:
    hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(sys.argv[1]).iterdir()
              if p.suffix in (".pdf", ".tex")}
    for line in Path(__file__).with_name("sources.sha256").read_text().splitlines():
        digest, name = line.split()
        if name in {"P02", "P04", "P08", "P09", "spectral"}:
            assert digest in hashes, name
            print("MATCH", name)
