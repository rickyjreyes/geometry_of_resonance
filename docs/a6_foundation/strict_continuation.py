"""Independent stationary continuation. No frozen initial data or prediction inputs.

Run with OPENBLAS_NUM_THREADS=1. Use --write-jets only to make new trial
functions. The exact inequalities in strict_checks.py use the stored integers.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


class Basis:
    """Real even periodic u, or radial v = sqrt(4*pi) r u with Navier boundary."""

    def __init__(self, radial, length, n):
        self.radial = radial
        self.length = length
        self.n = n
        count = 6*n if radial else 8*n
        self.dr = length/count
        if radial:
            self.r = (np.arange(count)+.5)*self.dr
            self.k = np.pi*np.arange(1, n+1)/length
            self.S = np.sqrt(2/length)*np.sin(np.outer(self.r, self.k))
            self.d = 1/(4*np.pi*self.r**2)
            seed = self.r*np.cos(.52*self.r)/np.cosh((self.r-6)/4)
            self.scale = 1/np.sqrt(.07+3*(self.k**2-.4)**2)
        else:
            self.r = np.arange(count)*self.dr-length/2
            self.k = 2*np.pi*np.arange(n+1)/length
            self.S = np.sqrt(2/length)*np.cos(np.outer(self.r, self.k))
            self.S[:, 0] /= np.sqrt(2)
            self.d = np.ones(count)
            seed = np.cos(.55*self.r)/np.cosh(self.r/5)
            self.scale = 1/np.sqrt(.03+5*(self.k**2-.2)**2)
        self.W = -self.S*self.k**2
        self.seed = self.dr*(self.S.T@seed)

    def evaluate(self, a, hessian=False):
        S, W, d = self.S, self.W, self.d
        v, p = S@a, W@a
        rho = v**2*d
        c, cp = 1+4/(1+rho), -4/(1+rho)**2
        energy = self.dr*np.sum((c*p+2*v)*p+.05*rho*v**2)
        G = self.dr*(S.T@(2*p+(.1*rho+cp*d*p**2)*v) + W.T@(c*p))
        if not hessian:
            return energy, G
        T = (W.T*(1+2*cp*d*v*p))@S
        local = (cp+16*rho/(1+rho)**3)*p**2*d+.3*rho
        H = self.dr*((W.T*c)@W + T + T.T + (S.T*local)@S)
        return energy, G, H

    def solve(self, m, start):
        def objective(y):
            t = np.sqrt(m)/np.linalg.norm(self.scale*y)
            a = self.scale*y*t
            energy, G = self.evaluate(a)
            return energy, 2*t*self.scale*(G-a*(a@G/m))

        opt = minimize(objective, start/self.scale, jac=True, method="L-BFGS-B",
                       options=dict(ftol=2e-15, gtol=1e-10, maxiter=1500))
        a = self.scale*opt.x
        a *= np.sqrt(m)/np.linalg.norm(a)
        nu = a@self.evaluate(a)[1]/m
        for _ in range(10):
            E, G, H = self.evaluate(a, True)
            err = np.linalg.norm(G-nu*a)/np.sqrt(m)
            if err < 2e-10 and abs(a@a-m) < 1e-10:
                return a, E/m, nu, err
            border = np.block([[H-nu*np.eye(len(a)), -a[:, None]],
                               [a[None, :], np.zeros((1, 1))]])
            step = np.linalg.solve(border, np.r_[G-nu*a, (a@a-m)/2])
            a -= step[:-1]
            nu -= step[-1]
        raise ArithmeticError((self.length, self.n, m, err))

    def jets(self, a):
        """Compact C1 trial. Sample (u,u') at spacing 1/8 and taper at the edge."""
        assert self.radial and self.length == 80
        r = np.arange(481)/8
        v = np.sin(np.outer(r, self.k))@a
        vp = np.cos(np.outer(r, self.k))@(self.k*a)
        C = np.sqrt(2/self.length/(4*np.pi))
        u = np.r_[C*vp[0], C*v[1:]/r[1:]]
        up = np.r_[0, (C*vp[1:]-u[1:])/r[1:]]
        x = np.clip(r/20-2, 0, 1)
        z, zp = 1-10*x**3+15*x**4-6*x**5, -1.5*x**2*(1-x)**2
        return np.rint(1e9*np.column_stack([z*u, z*up+zp*u])).astype(int).tolist()


def main(save):
    print("class L N M F/M nu residual residual_2N")
    for radial in (False, True):
        if radial:
            grids = [(80, 128), (80, 256), (80, 512), (120, 768)]
            masses = (400, 600, 800, 1000, 1200)
        else:
            grids = [(96, 96), (96, 192), (96, 384), (64, 256), (128, 512)]
            masses = (8, 10, 12, 14, 16)
        for L, n in grids:
            b = Basis(radial, L, n)
            finer = Basis(radial, L, 2*n)
            a = b.seed
            for m in masses:
                a, e, nu, err = b.solve(m, a)
                ext = np.pad(a, (0, n))
                defect = np.linalg.norm(finer.evaluate(ext)[1]-nu*ext)/np.sqrt(m)
                print("radial" if radial else "period", L, n, m,
                      f"{e:.10f} {nu:.10f} {err:.2e} {defect:.2e}", flush=True)
                if save and radial and (L, n) == (80, 256) and m in (600, 1200):
                    path = Path(__file__).with_name(f"radial_{m}.json")
                    path.write_text(json.dumps(b.jets(a), separators=(",", ":"))+"\n")
            del b, finer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-jets", action="store_true")
    main(parser.parse_args().write_jets)
