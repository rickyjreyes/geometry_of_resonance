# Which evolutions are compatible with the static functional

Proofs: [manuscript](manuscript/A6_ADMISSIBLE_THEORY.tex), §8. $D(k^2)=h-2k^2+(1+A)k^4$ is the vacuum stiffness.

## Audit note

The brief cites a global dissipative evolution result and a conservative action with a spatially nonlocal kinetic term. Neither is in PR 63 at `4fe255f`, nor in the LHC 17, CMS 22 or Mass 34 branches searched. Both are derived here, so what follows is a new argument and not a check of an existing one.

## Results

| Law | Global existence | Conserved | Energy nonnegative for every field | Finite speed | Status |
|---|---|---|---|---|---|
| Descent $u_t=-(G-\nu u)$ (P09) | Yes, in $H^2(\mathbb R^3)$, unique | norm | not applicable, $F$ decreases | No | Unconditionally derived, but the law itself is a postulate |
| Phase $iu_t=G$ | Local strong. Global open | norm, $F$, momentum | no, but bounded below at fixed norm | No | Local result unchanged |
| Wave $u_{tt}+G+hu=0$ | Local strong. Global open | charge, energy, momentum | iff $h\ge-e_s$ | No ($\omega^2\sim k^4$) | Local result unchanged |
| Nonlocal inertia $Z=D(-\Delta)/(v^2(\mu^2-\Delta))$ | Local, $H^\sigma\times H^{\sigma-1}$, $\sigma\ge4$ | charge, energy, momentum | iff $h\ge-e_s$ (with $h>q$) | Linear part exactly Klein–Gordon. Full equation: No | Conditionally derived |

The conservative action is **not** uniquely selected by the original theory (falsified as a uniqueness claim). The nonlocal inertia is the only single-field choice, up to $v$ and $\mu$, whose vacuum waves have finite speed. That is a property of the choice and not evidence that WCT implies it.

## Obstructions

1. **Local inertia.** No polynomial inertia turns $D$ into a propagating Klein–Gordon law.
2. **Inertia bound.** In any quadratic theory with positive energy, static response $1/D$ for $u$, and squared frequencies at most $\alpha+v^2k^2$, the effective inertia of $u$ is at least $D/(\alpha+v^2k^2)$. It grows like $k^2$. A canonical local field has constant inertia, so it is excluded. Extra fields do not help.
3. **Two-derivative energies.** A positive energy with at most two spatial derivatives reduces to a static stiffness of at most $C(1+k^2)$. It cannot equal $D$.
4. **Lorentz invariance.** A positive Lorentz-invariant spectral representation has a static response that decreases in $k^2$ and falls no faster than $1/k^2$. A6's rises up to $k^2=q$ and then falls like $1/k^4$. Each fact alone is a contradiction.
5. **Nonlinear causality.** With the nonlocal inertia, compactly supported data spread everywhere at once.

So exact $F$, positive energy and a canonical local causal field are **mutually incompatible**. A completion can keep $F$ exactly by giving up positive energy or the canonical local causal field. Or it can keep both of those and recover $F$ only approximately.

## Gauge symmetry

Covariant derivatives make $F$ gauge invariant. This is compatible with everything above and is not unique, because terms containing the magnetic field vanish without one. With the nonlocal inertia the charge density is nonlocal too.

## Large packets

For $q<h<-e_s$ the vacuum is linearly stable while large packets have energy tending to $-\infty$. At $A=4,b=0.1$ this is $0.2<h<0.35557$. For $h\ge-e_s$ the energy of every field is nonnegative. The energy of one given state can be positive on either side of this value.
