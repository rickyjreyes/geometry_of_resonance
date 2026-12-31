"""Run python verify.py. Requires Python 3.10+, numpy and sympy."""
import numpy as np
import sympy as s

def check(test):
    if not test:
        raise AssertionError("verification failed")

def exact():
    A,b,r,t,z,q,k,g,h,a,d,w = s.symbols("A b r t z q k g h a d w", positive=True)
    c = 1+A/(1+r)
    e = -1/c + b*r/2
    R = k*a**2-(2*k+g)*a*d+(k+g+h)*d**2
    tests = [
        s.diff(-w*R,a,2)+2*k*w,
        R-k*(a-(1+g/(2*k))*d)**2-(h-g**2/(4*k))*d**2,
        k*(z-q)**2-g*(z-q)*q+h*q**2-k*(z-q-g*q/(2*k))**2-(h-g**2/(4*k))*q**2,
        c*z**2-2*s.sqrt(r)*z+b*r**2/2-c*(z-s.sqrt(r)/c)**2-b*r**2/2+r/c,
        s.diff(e,r,2)-2*A/(1+A+r)**3,
        s.diff(e,r).subs(r,s.sqrt(2*A/b)-1-A),
        s.diff(t*(1+A/(1+t*r))*z**2+b*t**2*r**2/2,t,2).subs(t,1)
            - b*r**2+2*A*r*z**2/(1+r)**3,
        (1+A)*q**2-2*q-(1+A)*(q-1/(1+A))**2+1/(1+A),
    ]
    for expr in tests:
        check(s.simplify(expr)==0)
    print("exact identities",len(tests))

def numerical(n):
    A,b=4.,0.1
    x=np.arange(n)*2*np.pi/n
    k=np.fft.fftfreq(n,1/n)
    def lap(u):
        return np.fft.ifft(-k*k*np.fft.fft(u))
    def inner(u,v):
        return np.vdot(u,v).real/n
    def evaluate(u):
        r=abs(u)**2
        c=1+A/(1+r)
        y=lap(u)
        F=np.mean(c*abs(y)**2+b*r**2/2)+2*inner(u,y)
        G=lap(c*y)+2*y+(b*r-A*abs(y)**2/(1+r)**2)*u
        square=np.mean(c*abs(y+u/c)**2+r*(-1/c+b*r/2))
        check(abs(F-square)<1e-11)
        return F,G
    u=.8+.3*np.exp(2j*x)+.11j*np.cos(3*x)
    v=.4*np.sin(x)+.7j*np.cos(2*x)+.2*u
    F,G=evaluate(u)
    h=1e-5
    diff=(evaluate(u+h*v)[0]-evaluate(u-h*v)[0])/(2*h)
    err=abs(diff-2*inner(v,G))
    check(err<2e-7 and abs(inner(1j*u,G))<1e-10)
    wrong=G+A*abs(lap(u))**2*u/(1+abs(u)**2)**2
    check(abs(diff-2*inner(v,wrong))>1e-3)
    # Check the wave radial test at a neutral plane-wave equilibrium.
    r=3.
    q=1.
    m2=2*q-(1+A/(1+r)**2)*q*q-b*r
    w=np.sqrt(r)*np.exp(1j*x)
    check(np.max(abs(evaluate(w)[1]+m2*w))<1e-6)
    def H(t):
        return evaluate(np.sqrt(t)*w)[0]+m2*r*t
    step=1e-4
    radial=(H(1+step)+H(1-step)-2*H(1))/step**2
    check(abs(radial-(b*r**2-2*A*r**2/(1+r)**3))<1e-5 and radial<0)
    print(n,"variation error %.3g, radial curvature %.6f"%(err,radial))

if __name__=="__main__":
    exact()
    for n in (32,64,128):
        numerical(n)

