# Where A6 enters Wave Confinement Theory

> **Correction.** The reciprocal density weight predates P09. It is in Eq. (99) of the April 2025 manuscript for real fields. P09 added the energy sign, the bare stiffness, the fixed norm and the complex form. See [historical derivation](HISTORICAL_DERIVATION.md).

**Decision C for full foundational closure.** There is an exact static identity with Richard J. Reyes's P09, Definition 4.1. P09 explicitly chooses a new constitutive energy. Earlier symmetry and wavelength requirements leave infinitely many nonlinear completions. The conservative time laws add independent structure. A restricted consistent extension is constructed in [the stability analysis](A6_CONSISTENCY_AND_STABILITY.md). It does not identify the physical evolution of an untruncated ring.

See [chronology](WCT_ACTION_CHRONOLOGY.md), [coefficients](FOUNDATIONAL_COEFFICIENT_LEDGER.md), [S004 comparison](S004_A6_RELATIONSHIP.md) and [inventory](INVENTORY.md). Paper identifiers follow the [source ledger](../../audit/cross_paper/SOURCE_LEDGER.json).

## Construction and its limits

Use a complex envelope $\psi$ (two real scalar components) on Euclidean space of dimension 1 to 3 or a flat torus. Use $H^2$ for energy, smooth periodic or decaying fields for pointwise variations, or compact test variations. A bounded domain needs its own boundary form. In particular a single Neumann condition does not specify a fourth-order problem.

P02 (8–9) supplies a gradient flow with growth $r+a q-b_{\rm PFF}q^2$, $q=|k|^2$. Inverting this gradient with the complex variational convention gives $-rM-a\|\nabla\psi\|^2+b_{\rm PFF}\|\Delta\psi\|^2+\beta_F\int|\psi|^4/2$. The term $-rM$ is constant on each norm sphere. Matching the coefficients of this chosen polynomial fixes the signs and powers. Locality, rotations and phase symmetry alone leave both the polynomial and saturation open.

P09 Prop. 2.1 shows why an additive complex denominator can cancel on a negative real field. Its §3 chooses $|\psi|^2+\delta^2$ as a positive invariant denominator for the squared Laplacian. With positive weight $\kappa_r$, P09 (8–10) then gives precisely the later spectral paper (43):

$$
F=\int[(a_4+\kappa_r/(|\psi|^2+\delta^2))|\Delta\psi|^2
-a_2|\nabla\psi|^2+\beta_F|\psi|^4/2],\quad M_N=\int|\psi|^2.
$$

The integration measure is spatial volume. This local density depends on spatial jets through order two. Global phase, translations and orthogonal spatial transformations are symmetries on space, restricted to domain symmetries in a cavity. Local gauge and boost symmetries require further arguments.

Put $x=k_s r_{\rm physical}$ and $\psi=\delta u$. With the [ledger](FOUNDATIONAL_COEFFICIENT_LEDGER.md) scales, the dimensionless energy and mass are

$$
F=\int[c(\rho)|\Delta u|^2-2|\nabla u|^2+b\rho^2/2],\quad
c=1+A/(1+\rho),\quad \rho=|u|^2,\quad M=\int\rho .
$$

Hereafter $F$ denotes the rescaled functional. For $P=c\Delta u$ the real differential is $2\Re\int\bar h G$ with

$$
G=\Delta P+2\Delta u+c'(\rho)|\Delta u|^2u+b\rho u .
$$

Indeed the first term of the density gives $2\Re(\bar P\Delta h)+2c'|\Delta u|^2\Re(\bar u h)$. Integration twice yields the displayed operator. The other derivatives follow by one integration and the chain rule. Fixed norm gives $G=\nu u$ with real multiplier. The gradient contribution to the boundary form, up to $2\Re$, combines with the fourth-order contribution as $\bar P\partial_n h-h\partial_n\bar P-2h\partial_n\bar u$.

## A constructive test of necessity

Replace $c$ by $c_\eta=c+\eta\rho^2/(1+\rho)^4$, $0<\eta<A/2$. This preserves positivity, monotone decrease (differentiate and bound the positive part by $2\eta/(1+\rho)^2$), the dilute quadratic and quartic energy, the large-density leading terms, locality, symmetry and fixed-norm coercivity. It even preserves a strict trial binding inequality for sufficiently small $\eta$ by continuity. On a constant-density plane wave of nonzero momentum the per-volume change is $\eta q^2\rho^3/(1+\rho)^4$. It varies with momentum at fixed norm. Thus it is neither a divergence on a torus nor a mass shift. These stated requirements cannot select the reciprocal function uniquely. The exact P09 denominator is a sufficient extra premise. This counterfamily does not rule out additional independently specified microscopic principles.

## Phase, geometry and conserved quantities

Away from nodes write $u=f e^{i\phi}$. Then
$$
|\Delta u|^2=(\Delta f-f|\nabla\phi|^2)^2+
(2\nabla f\cdot\nabla\phi+f\Delta\phi)^2 .
$$
The gradient squared is $|\nabla f|^2+f^2|\nabla\phi|^2$. Phase and density couple directly. Taking the imaginary part of $\bar uG$ gives $\nabla\cdot\Im(\bar u\nabla P-P\nabla\bar u+2\bar u\nabla u)$, zero on stationary solutions. This allows solenoidal current without forcing a particular topology. A winding number requires a nonvanishing loop and may change through a zero.

There is no independent Frenet torsion potential here. P04 introduces a transverse mode and a normal-frame connection, giving $q_\parallel=\chi'-\ell\Omega$. A thin filament, its transverse profile and holonomy are additional reduction data. P08 minimizes a distinct weighted phase mismatch to $\sqrt{\kappa^2+\tau^2}$. Neither exact locking nor a mass conversion follows from the phase expansion. The constrained triad coefficient $2/3$ is not the polarization coefficient of the full Hessian, which includes translational zero modes.

