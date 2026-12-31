# A6 after the first-crossing argument

[Manuscript](manuscript/A6_STRICT_BINDING.pdf) · [LaTeX](manuscript/A6_STRICT_BINDING.tex) · [Lean](A6Strict.lean) · [exact checks](strict_receipt.txt) · [continuation](strict_continuation.txt)

## Verdict and scope

The independently specified WCT inputs do **not** single out a unique A6 theory. There is a constructive non-identifiability proof in §1. For the specified complex A6 functional there is a stronger positive mathematical result. The paper proof in `2–4 excludes both the spectral edge and splitting at **every strictly bound mass** in uncut three-dimensional space. It supersedes the more limited range in the [previous manuscript](manuscript/A6_ADMISSIBLE_THEORY.pdf). Review of the analytic argument is requested. The Lean implications do not certify the PDE lemmas.

For $A,b>0$ write $q=(1+A)^{-1}$, $\gamma=Aq^2-b/2$, $I(m)=\inf_{M=m} F$ and $m_*=\inf\{m:I(m)<-qm\}$. Use $H^2(\mathbb R^3;\mathbb C)$, full translations and no symmetry restriction. A stationary point or a finite grid minimum need not be a global minimizer.

| Regime | Conclusion | Reason |
|---|---|---|
| $\gamma\le 0$ | No nonzero minimizer | Completed square and Fourier sphere of measure zero |
| $\gamma>0$, $0<m<m_*$ | No minimizer | An attained mass would strictly improve on dilution after a small amplitude increase |
| $m=m_*$ | Dilute minimizing sequence, no compactness of all minimizing sequences | Attainment may coexist, in particular for the finite-amplitude cases of [the earlier paper](EXISTENCE_AND_BINDING.md) |
| $m>m_*$ | Strict subadditivity for all splits, attainment, strong compactness modulo translations, exponential decay of every minimizer, $\nu<-q$ | Supplement Theorem 1 |
| Positive Fourier radius, fixed ceiling $K$ on squared wavenumber | Some mass beats its own dilution level iff $b/2<A\min(K,q)^2$ | Supplement §6 includes boundary carriers via interior limits and proves open intervals around first crossings |
| $K\to\infty$ | Every compact subinterval of $(m_*,\infty)$ eventually has strict splitting throughout | Sequential compactness and the strict multiplier gap, with no claimed explicit uniform rate |
| Fixed torus | Direct attainment at each norm | Compact embedding. This does not imply a free-space limit |
| Strict charge advantage $|Q|>x_*$, $h>-e_s$ | All scalar optimal masses yield compact optimizer sets modulo translation | §5 and [charge reduction](THREE_DIMENSIONAL_BINDING.md). At the endpoint dilution still rules out full compactness |

At $A=4,b=0.1$ retain $42<m_*\le4/(\sqrt q\,\gamma)<81.312$. Neither exact onset nor strict decrease of $I(m)/m$ follows. The result does not require either claim. For $b=0$ the fixed-mass proof still works but the positive-density bulk optimum moves to infinity. The expression with division by $b$ for the coefficient interval assumes $b>0$. Other signs are treated in §6.

## Geometry selected at large mass

Section 9 gives an additional two-sided result for $A,b,\gamma>0$ in uncut space. For all large $m$ there are coefficient-dependent constants $0<C_1\le C_2$ with

$$
 C_1 m^{2/3}\le I(m)-e_s m\le C_2 m^{2/3}.
$$

Let $R=\sqrt{2A/b}-1-A$ and $s=1-\sqrt{Ab/2}$. At any fixed tolerance, only an $O(m^{-1/3})$ fraction of a minimizer's mass can lie away from density $R$ or, in Fourier space, away from squared wavenumber $s$. Almost all mass is on unit cubes where the field is close in $H^2$ to a constant-modulus plane wave. The orientation can vary. The occupied volume has leading term $m/R$. The proof uses two completed squares, compactness on a fixed cube and the isoperimetric inequality for a union of cubes. A ball is only an upper-bound trial. Neither a common direction nor a limiting shape is assumed or proved.

## Proof dependencies to check

1. The old record argument is valid. A first level $l$ below dilution forces each smaller ratio to exceed $l$, so both pieces would cost too much. The endpoint-split step needs an amplitude derivative, as in [COMPACTNESS_REVIEW](COMPACTNESS_REVIEW.md). In the uncut case local weak convergence of the Laplacians does not give equality of weighted energies. The manuscript uses a one-sided estimate.
2. At a constrained minimum only real tangent directions are allowed. Choose the phase of each truncated spherical wave separately. At the spectral edge the far-field upper bound on the second variation is independent of that phase. The old weighted shell argument then gives exponential decay.
3. Cubic decay of the source permits holomorphic continuation. A removable double sheet, or two removable simple sheets, would force compact support by a quantitative growth recurrence. A slab estimate for $(U,c\Delta U)$ excludes this possibility. Thus $\nu<-q$ and at least one complex characteristic sheet detects the source.
4. If two attained pieces could tie, their multipliers would coincide. Their interaction has leading term given by a source-profile correlation. Normalization costs only second order in the overlap. Optimizing the relative phase would force this correlation to decay fast enough to continue across both sheets. Conjugating one piece when needed gives a contradiction on a connected sheet. Extraction now excludes any remainder. This proof needs the full complex class.
5. A distinct positive kinetic metric gives a global conservative equation on $H^2\times H^2$ and preserves every strict charge minimizer. Its smooth transition, spatial multiplier, preferred frame and dependence on the total norm are new assumptions. There is no finite-speed claim for that model. Global strong continuation for general nearby data of the unit wave and the original phase equation remains open. The [S004 no-go](../s004_closure/S004_FOUNDATIONAL_CLOSURE_REPORT.md) is unchanged.

## Dependency ledger for the two investigations

The versioned sources are [Mass 34](https://github.com/rickyjreyes/mass/pull/34) at [f967cbe](https://github.com/rickyjreyes/mass/tree/f967cbef78cf7de60ec007281905148f828e387c/validation/scale_winding_mass) and [LHC 17](https://github.com/rickyjreyes/LHC/pull/17) at [700b154](https://github.com/rickyjreyes/LHC/tree/700b1542f95cb58471b0ea3e3da276b61eb53cf1/first_principles/relativistic_completion). This ledger is the handoff. Neither repository, gate nor protocol was modified.

| Consumer | May use | Required qualification or missing input |
|---|---|---|
| Mass 34, scale and winding | P09 static identity, [physical units](FOUNDATIONAL_COEFFICIENT_LEDGER.md), $\gamma>0$ and onset bounds, strict compactness for unrestricted minimizers | No theorem selects a ring, integer, norm, conversion to kg, eigenvalue assignment or observed recurrence. Keep V2 and the spectral map distinct |
| Mass 34, local stability | For a pure nonzero azimuthal harmonic with both signs allowed, the exact mass-preserving opposite-harmonic test is twice the radial second derivative. For neutral interpretations test $h=-\nu$ against the [offset bounds](HANDOFFS.md) | The lower offset bound concerns **global** nonnegativity over all masses. It is not necessary for one state's energy to be positive. Positive grid Hessians are evidence on those grids only |
| Mass 34, competing shapes | Equal-mass continuum competitors can disprove optimality, as for the explicit compact radial trials in §8 | The older raw grid comparisons in [HANDOFFS](HANDOFFS.md) motivate competitors. They do not certify continuum metastability or even compare identical masses for 11976 versus 12000. A barrier, convergence and control of all relevant variations would need separate proofs |
| LHC 17, Eq. (5) | For $k=2+\alpha=1/\epsilon$, $\sigma=2/(1+\sqrt{1-2\epsilon})$, the exact vacuum and bulk floors are $\sigma^2 q$ and $\max_{r\ge0}(\sigma^2/c(r)-br/2)$, respectively. §7 sharpens the earlier sufficient estimate | At the target offset $0.3625$, the $\epsilon=0.02,0.05$ cases fail the unrestricted bulk test despite a positive vacuum gap. No claim of finite-time collapse follows |
| LHC 17, clocks | Exact A6 statics with the new nonlocal conservative metric, or a separate finite-speed auxiliary model with modified statics | Neither specifies a collider coupling, pole assignment, linewidth, absolute energy scale or event likelihood. The finite-speed model's bound states require a separate compactness analysis |
| Both | Natural nonzero weak wavenumber and self-localization on free space at prescribed bound mass | Strict binding alone supplies neither a unique physical state nor finite-speed relativistic propagation. Keep the S004 ellipticity, ghost and Sobolev exclusions in their original scope |

In particular the [frozen LHC report](https://github.com/rickyjreyes/LHC/blob/700b1542f95cb58471b0ea3e3da276b61eb53cf1/first_principles/relativistic_completion/REPORT.md) retains N4's confined numerical ring, the failed N3, frozen N5, T1 and T2 tests and the separate larger-box diagnostic. At $A=4,b=0.1$ the exact bulk floors for $\epsilon=0,0.01,0.02,0.05$ are approximately $0.355573,0.361182,0.366959,0.385380$. The explicit density-four negative packets use rational parameters and require no access to experimental samples.

## Verification and adverse examples

Run from this directory with the pinned A6 workflow dependencies.

```sh
python strict_checks.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python strict_continuation.py
(cd ../../lean && lake env lean ../docs/a6_foundation/A6Strict.lean)
pdflatex manuscript/A6_STRICT_BINDING.tex
pdflatex manuscript/A6_STRICT_BINDING.tex
```

* [Exact checker](strict_checks.py) uses the two stored integer jet files, cubic interpolation, exact polynomial integration, rational reciprocal enclosures and a Machin bound on $\pi$. It certifies $F(T_{1200})-2F(T_{600})\ge5732907/1250000$. The fields are explicit trials and are not asserted stationary. Only the optional `--write-jets` flag regenerates trial inputs.
* [Continuation](strict_continuation.py) follows real even periodic and real radial branches by normalized minimization and a bordered stationary Newton solve. The residual is $\|G-\nu u\|_2/\sqrt M$ in the chosen basis. The second residual reevaluates on twice as many modes without solving again. The radial variable is $\sqrt{4\pi}\,r u$ with a sine basis, regular center and Navier outer condition. This is independent of the earlier trials and ball-arithmetic proof.
* At mass 1200 and radius 80 the doubled-mode residual falls from $5.55\,10^{-4}$ at 128 modes to $5.01\,10^{-12}$ at 512. At fixed resolution increasing the radius from 80 to 120 changes $F/M$ by about $4.34\,10^{-7}$. At periodic norm 12, lengths 64 and 128 differ by about $2.18\,10^{-4}$ despite small residuals. Neither check certifies a full-space critical point or minimizer.
* The neutral torus wave $\sqrt3 e^{ix}$ at $h=9/20$ has amplitude curvature $-9/40$ per volume and constrained opposite-harmonic curvature $-9/20$, with amplitude growth squared $3/20$ for the unit wave. It is excluded from the whole-space admissible class.
* The checker compares 64- and 128-point quadrature for a tapered carrier of radii 10 through 10000. The scaled excess approaches about 464.46 for this particular unit-width transition. This is an upper-bound trial, with no claim of an optimal interface coefficient.
* For the new kinetic law the checker differentiates the metric and potential on a five-complex-mode periodic space and integrates the Euler equation from three initial norms. It tests the low-norm metric $I+D_+^2$ at unit penalty, the transition and the projected regime. It checks both finite differences and conservation at 81 times with $|\Delta X|/(1+|X(0)|)<10^{-8}$ for energy and charge. This is a finite-dimensional regression, independent of the global existence proof.
* The six [Lean theorems](A6Strict.lean) check the no-remainder and strict-splitting implications, cutoff algebra, rational negative packet, charge floor and interaction inequality. Their only axioms are `propext`, `Classical.choice` and `Quot.sound`. Extraction, weighted decay, holomorphic continuation, interaction estimates and global PDE dynamics remain paper proofs.
