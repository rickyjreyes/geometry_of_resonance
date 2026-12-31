# A6 continuum transfer and verification scope

## Sources and scope

This successor builds on Geometry PR #63 at `6724b1e5725023086b54cc81f79033b649972344`, including the reviews introduced in `659564d` and subsequent clarification. No additional reviews, inline comments or issue comments appeared on that PR at inspection. The following five author sources matched [the recorded SHA-256 values](sources.sha256) in this review.

* Richard J. Reyes, P02 Phase–Flux Field, §4. The growth polynomial and dissipative premise are distinct from the conservative clocks used here.
* P04 Filament Reduction, normal-frame connection and holonomy. A longitudinal winding requires a specified frame convention and nonvanishing trace.
* P08 Rest Energy (3.1). Weighted loop locking assumes geometric inputs.
* P09 Mathematical Closure, Definitions 3.1–4.1. The regularized reciprocal penalty supplies the variational functional.
* The revised scale–winding paper, *Wave Confinement Theory: Spectral Scale Invariance from Elementary Particles to the Cosmos*, (43)–(45) and the later wave extension. Use its dimensionless coefficients. No empirical ratios determine the variational bounds.

The [chronology](WCT_ACTION_CHRONOLOGY.md), [S004 comparison](S004_A6_RELATIONSHIP.md) and [coefficient ledger](FOUNDATIONAL_COEFFICIENT_LEDGER.md) remain in force. The scoped obstruction and 136 previously audited Lean roots are preserved. We did not re-audit them or add any Lean axioms.

## Sufficient transfer theorem (PROVED)

Let reconstructed fields on expanding cubes have uniformly bounded $H^2$ norms, and wave velocities bounded in $L^2$. Assume a consistent reconstruction into these spaces (including any cylindrical weights and axis regularity), with discrete energy, mass and charge differing from their continuum box integrals by $o(1)$. Assume translations place the centers at distances tending to infinity from the faces, and that after centering

$$
 \lim_{R\to\infty}\limsup_j\int_{\Omega_j\setminus B_R}
 \left(|u_j|^2+|\nabla u_j|^2+|D^2u_j|^2+|p_j|^2\right)=0
$$

with velocity omitted for phase. Suppose masses converge to a compact mass m and energies F converge to the unrestricted $I(m)$, or charges converge to a compact nonzero Q and total wave energies converge to $E(|Q|)$. The compact masses and charges include the intervals of [the binding results](THREE_DIMENSIONAL_BINDING.md). Then, after interior cutoff and translations, a subsequence converges strongly to a corresponding whole-space minimizer.

**Proof.** Choose radii increasing slowly so twice the radius stays inside the centered box and exterior norms tend to zero (diagonal selection). Multiply by a smooth cutoff equal to one on the smaller ball and supported inside the larger one. Errors vanish by the product rule and the tail bound. Extension of the cutoff by zero is conforming. The uniformly bounded field supremum follows by a uniform cube embedding, for example by covering large cubes with overlapping cubes of sides between one and two. Thus quartic tails vanish, stiffness is bounded, and the energy difference tends to zero by the tail bound. Mass, velocity and charge converge by Cauchy–Schwarz. Apply the compactness argument with varying constraint. Even without the tightness hypothesis, if conforming whole-space reconstructions and convergence of their invariants and energy to the unrestricted optimum are independently available, compactness supplies tightness modulo translations.

A sufficient alternative for the energy premise is asymptotic global discrete minimality at the target constraint together with a recovery sequence for every smooth compactly supported competitor (normalize mass or adjust velocity along $iu$ to restore nonzero charge). Such competitors are dense by truncation and mollification. Comparing with them gives the required upper bound, and extension as above gives the lower bound. Residual and Hessian tests alone do not supply this premise.

Strong $H^2$ convergence in three dimensions gives uniform convergence. On a fixed closed loop in the translated frame with limiting modulus bounded below, straight interpolation eventually avoids zero and hence preserves the integer degree. For moving loops converging uniformly use uniform continuity of the limiting field as well. With a moving normal frame one must also track the P04 holonomy. If the trace vanishes this argument fails. An infinite straight tube with nonzero norm per length lies outside the finite-mass space. A sequence of growing rings can also lose tightness. Neither topological persistence nor convergence to an unrestricted minimum follows from increasing angular resolution.

## Application to the recorded calculations

* [Mass #34, physical closure](https://github.com/rickyjreyes/mass/blob/f967cbef78cf7de60ec007281905148f828e387c/validation/scale_winding_mass/physical_closure/REPORT.md) and [stable hierarchy](https://github.com/rickyjreyes/mass/blob/f967cbef78cf7de60ec007281905148f828e387c/validation/scale_winding_mass/stable_hierarchy/REPORT.md). The free-norm 17 and 23 pass the reported discrete gate, while 13 has a coarse-grid issue. For $A=4,b=0.1,h=0.3627705683884937$, $e_s=-1+\sqrt{0.8}-0.25$. Thus the global neutral minimum of the shifted energy is uniquely zero. Nonzero neutral stationary profiles cannot be its global minimizers. Fixed norm is a different constraint. The total and bending-energy orderings remain distinct.
* [LHC #14, selection](https://github.com/rickyjreyes/LHC/blob/dab5ca6ec78363e78e525f03829110b515abc82a/first_principles/confinement_dynamics/strong/selection/README.md) and [grid offsets](https://github.com/rickyjreyes/LHC/blob/dab5ca6ec78363e78e525f03829110b515abc82a/first_principles/confinement_dynamics/strong/selection/inventory.csv). At unit inertia a wave rotation requires $\Omega^2=\nu+h$. For the fixed-norm 18,000 branch, n=19 has negative offsets on both grids. The n=17 window has positive offsets on both. These are separate from the neutral profiles above.
* **New necessary test.** Any strictly bound charged global minimizer satisfies $\big||\Omega|-\omega_0\big|<\sqrt{e_0-e_s}$ by (3). At those coefficients its squared frequency must exceed approximately $8.1381\times10^{-5}$. Positive n=17 offsets 0.000810017757 and 0.000558372739 clear this necessary lower bound. They do not test attainment, tightness or the global infimum. This comparison is retrospective and the inputs are rounded numerical outputs. The neutral states have Q zero, outside this charge theorem.
* **CONDITIONAL** transfer and **NOT IDENTIFIABLE** physical assignment. The reviewed grid receipts do not furnish all reconstruction, tail and global comparison hypotheses. No new winding scan or independent verification of subsequently described but uncommitted islands is assumed. No absolute mass, selected winding or clock follows.

## Formalization targets

Continue the [previous list](FORMALIZATION_TARGETS.md) with the following separate propositions. These are specifications for Lean, with no new declarations claimed.

12. For real $A,b>0$, $q=1/(1+A)$ and complex u,z with $r=|u|^2$, expand (1) pointwise with $\Delta u=z-qu$ and replace the integrated gradient term by $2\Re(\bar u(z-qu))$. Prove the rational identity by clearing the positive denominator.
13. Given the $S^2$ extension bound with constant $C_E$ and unitary Plancherel, prove (2) for every complex $H^2(\mathbb R^3)$ field with the displayed $C_q$. Isolate the weighted radial integral, polar decomposition, approximation and extension theorem as separate obligations.
14. Let continuous subadditive I on nonnegative reals satisfy $I(0)=0$, $e_s m\le I(m)\le e_0m$, equality to the upper line near zero and $I(m)/m\to e_s<e_0$ at infinity. For $h>-e_s$ prove the two thresholds and the strict-charge-splitting implication for every scalar optimizer in §§2–4. Prove openness at first crossings using the left trial slope.
15. Prove the cubic form bound $|D^3H(u)[v,v,v]|\le C_R\|v\|_\infty\|v\|_{H^2}^2$ on each radius-R V ball. Under the local theorem and differentiated identity, prove (4) separately for each clock.
16. For any projected data converging in the energy spaces prove subsequence extraction, (5), the charge or mass identities and the stated inequalities. Separately prove convergence against strong solutions by the shifted relative potential argument. Do not assume weak continuity of squared Laplacians.
17. Under the reconstruction, tightness, consistency and minimizing hypotheses above, prove cutoff convergence and the degree assertion on each loop with strictly positive minimum modulus. The physical assignment requires evidence outside the analytical theorem.
