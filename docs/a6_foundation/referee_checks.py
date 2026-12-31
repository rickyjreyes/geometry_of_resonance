"""Independent A6 checks. No imports from the research calculation."""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import re
import subprocess
import numpy as np
import sympy as s

root = Path(__file__).resolve().parents[2]
def require(ok, label):
    if not ok:
        raise AssertionError(label)
    print("PASS", label)

# Vary a real 2-vector field on a 3-site periodic lattice by automatic
# symbolic differentiation of the full density, then compare exact fractions.
t = s.symbols('t')
U = s.Matrix([[2,-1],[0,3],[1,1]])
V = s.Matrix([[-1,1],[2,0],[4,-2]])
D = s.ones(3)-3*s.eye(3)
A,b = s.Rational(7,3),s.Rational(2,9)
def energy(X):
    W = D*X
    return sum((1+A/(1+u.dot(u)))*w.dot(w)+2*u.dot(w)+b*u.dot(u)**2/2
               for u,w in zip([X.row(i) for i in range(3)],
                              [W.row(i) for i in range(3)]))
W = D*U
Z = D*V
G = 2*W
P = s.zeros(3,2)
H = third = 0
for i in range(3):
    u,v,w,z = [X.row(i) for X in (U,V,W,Z)]
    r = u.dot(u)
    c,cp,cpp = 1+A/(1+r),-A/(1+r)**2,2*A/(1+r)**3
    P[i,:] = c*w
    G[i,:] += (cp*w.dot(w)+b*r)*u
    a = 2*u.dot(v)
    H += (c*z.dot(z)+2*cp*a*w.dot(z)+(cp*v.dot(v)+cpp*a*a/2)*w.dot(w)
          +2*v.dot(z)+b*r*v.dot(v)+b*a*a/2)
    j = v.dot(v)
    c3 = -6*A/(1+r)**4
    third += ((c3*a**3+6*cpp*a*j)*w.dot(w)+6*(cpp*a*a+2*cp*j)*w.dot(z)
              +6*cp*a*z.dot(z)+6*b*a*j)
G += D*P
E = energy(U+t*V)
require(E.diff(t).subs(t,0)==2*sum(G.multiply_elementwise(V)), "exact two-component variation")
require(E.diff(t,2).subs(t,0)==2*H, "exact two-component Hessian")
require(E.diff(t,3).subs(t,0)==third, "exact cubic response")

# Abstract scalar counterexample: shifted infimum min(4m,m+1).
for x in [F(9,10), F(1), F(11,10)]:
    candidates = (x/4,x/2)
    costs = [min(4*m,m+1)+x*x/(4*m) for m in candidates]
    assert min(costs)==min(2*x,x+1) and (costs[0]==costs[1])==(x==1)
require(True, "jump of scalar optimal mass at charge 1")

# The discrepancy stays fixed while the field converges uniformly.
for n in (8,16,32,64):
    j = np.arange(4*n)
    field = 1+np.exp(2j*np.pi*n*j/len(j))/n**2
    lap = np.fft.ifft(-np.fft.fftfreq(len(j),1/len(j))**2*np.fft.fft(field))
    assert np.max(np.abs(abs(lap)**2-1)) < 1e-9
    assert abs(np.mean(-4*field*abs(lap)**2/(1+abs(field)**2)**2)+1)<3/n**2
require(True, "oscillatory defect and limiting feedback on four FFT grids")

# Compare all S004-named tracked inputs, proof files, documents and receipts
# with the merged checkpoint. This is a preservation check only.
def git(*args):
    return subprocess.check_output(["git", *args],cwd=root)
base="b770fd176a8001f9f959c672245dc0e3753f3f2c"
paths=[p for p in git("ls-tree","-r","--name-only",base).decode().splitlines() if "s004" in p.lower()]
require(not git("diff","--name-only",base,"--",*paths),f"{len(paths)} S004 paths unchanged")
names=re.findall(r"^#print axioms\s+(\S+)\s*$",(root/"lean/S004RegularAxiomAudit.lean").read_text(),re.M)
require(len(names)==len(set(names))==136,"136 distinct historical Lean roots")
print("root list SHA256",hashlib.sha256("\n".join(names).encode()).hexdigest())
