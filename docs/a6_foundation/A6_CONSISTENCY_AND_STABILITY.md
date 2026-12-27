# Existence, stability and the role of time

All claims below use dimensionless A6 as defined in [the derivation](A6_FOUNDATIONAL_DERIVATION.md). The record-mass argument below is a proposed analytic refinement of LHC #14 Theorems 1–3. It requires neither a lattice nor an assumption of binding at every mass.

## Static bound and sharp dilute threshold

For $q=|k|^2$ the quadratic symbol is $(1+A)q^2-2q$, with minimum $e_0=-1/(1+A)$ at $q_0=1/(1+A)$. Integration by parts gives the exact decomposition
$$
F=\int c|\Delta u+u/c|^2+\int \rho e(\rho),\qquad
e(r)=-\frac{1+r}{1+A+r}+\frac b2 r .
$$
Here $e''=2A/(1+A+r)^3>0$. If $b\ge 2A/(1+A)^2$ then $F>e_0M$ for every nonzero field. Wide normalized packets about $q_0$ approach equality in free space, excluding minimizers. Otherwise the minimum occurs at
$r_s=\sqrt{2A/b}-1-A>0$, $q_s=1/c(r_s)$, $e_s=e(r_s)<e_0$.
Cut a plane wave of density $r_s$ and squared momentum $q_s$ to a ball of radius R using a smooth transition of unit thickness with uniformly bounded derivatives. Both mass and energy differ from bulk values by $O(R^{d-1})$. Thus some finite mass has $I(M)/M<e_0$, where $I$ is the fixed-mass infimum. This argument compares against dilution. It does not establish strict binding for each split at an arbitrary assigned norm.

Also $F\ge\|\Delta u\|_2^2/2-2M$ by scalar Fourier interpolation. On a torus, bounded minimizing sequences are weakly compact in $H^2$ and strongly compact in $C^0,H^1$ for $d\le3$. Uniform convergence of the weight and weak lower semicontinuity give attainment. No particular torus eigenvalue need hit $q_0$.

## Free space theorem at first crossings

Work on $\mathbb R^d$, $1\le d\le3$, under the strict threshold. Use either all complex $H^2$ or its closed Fourier subspace $|k|\le\Lambda$ with $\Lambda>\sqrt{q_s}$. In the latter case project the trial packet after cutting it off. The discarded part has squared $H^2$ norm $O(R^{d-1})$ by applying up to two derivatives to the demodulated cutoff and using the positive spectral margin. For the quartic estimate use a smooth passband equal to one near the carrier and supported inside the cutoff. Its convolution kernel has finite $L^1$ norm so the trials are uniformly bounded in $L^\infty$. The $L^2$ error is $o(R^{d/2})$ and hence the change in the integrated quartic is $o(R^d)$. The weighted Laplacian energy has the same error order by the uniform bound on the original Laplacian, Lipschitz weight and Cauchy–Schwarz. This proves a strict trial inequality in both spaces.

**Claim.** For any level $h$ strictly between a trial ratio below $e_0$ and $e_0$, the first mass $m$ where $I(m)/m=h$ exists. Every minimizing sequence at this mass is precompact modulo translations. In particular there is a localized constrained minimizer.

1. On compact positive mass intervals near-minimizers have bounded $H^2$ by coercivity and scaling a fixed test function. Multiplication by $\sqrt{m'/m}$ changes the energy uniformly by $O(|m'-m|)$ there, by the bounded derivative of $c$, Sobolev embedding and the product formula. Comparing in both directions proves continuity. As $m\downarrow0$ a scaled fixed trial gives $I(m)=O(m)$ together with the lower bound. Near-minimizers with error $o(m)$ have squared $H^2$ norm $O(m)$, so the nonlinear correction to the quadratic energy is $O(m^2)$. Wide packets give the reverse limit $I(m)/m\to e_0$ (use smooth compact Fourier support near the carrier in the cutoff case). Continuity gives the first crossing and $I(t)>ht$ for every $0<t<m$. Thus every nontrivial split costs strictly more than $I(m)$.
2. A minimizing sequence cannot have $\|u_j\|_\infty\to0$, since its nonlinear correction would tend to zero and the quadratic lower bound is $e_0m$. Translate approximate maximum points to zero and extract a weak $H^2$ limit $v\ne0$ using local compactness in $C^0,H^1$. The frequency subspace is translation invariant and weakly closed. Write $r_j=u_j-v$, $t=\|v\|_2^2$. The masses and gradient norms split up to $o(1)$ by weak convergence. Quartics split by local convergence and small $L^4$ tails of $v$.
3. For the leading term, $c(|u_j|^2)\Delta v\to c(|v|^2)\Delta v$ strongly in $L^2$ by domination, so the cross term tends to zero. In the uncut case the coefficient difference on $\Delta r_j$ need not vanish locally. Isolate the exterior with a smooth $\chi_R$ equal to zero on the ball of radius R and one outside twice that radius. The product errors in $\Delta(\chi_Rr_j)$ vanish at fixed R by local $H^1$ convergence. The exterior coefficient discrepancy from $c(|\chi_Rr_j|^2)$ is bounded by a constant times $\sup_{|x|>R}|v|+o_j(1)$, using local uniform convergence on the annulus. The interior discarded second-derivative term is nonnegative. Since $v\in C_0$, taking first the lower limit in j then R to infinity gives $I(m)\ge F(v)+I(m-t)$ with $I(0)=0$. For the cutoff case keep $r_j$ intact. Local strong convergence of $\Delta r_j$ follows from the uniform $H^3$ bound and compactness, giving the same inequality without a spatial cutoff.
4. Strict splitting forces $t=m$. Interpolation now gives strong $H^1$ convergence. Energy convergence and the vanishing cross term force $\int c(|u_j|^2)|\Delta r_j|^2\to0$, hence strong $H^2$ convergence. This proves the claim for subsequences of every minimizing sequence.

The uncut minimizer solves $G=\nu u$ weakly by differentiability on $H^2$. For regularity, $(1-\Delta)P$ belongs to $L^2+L^1$ by the equation. In dimension three the Bessel kernel maps the $L^1$ term to $L^p$ for $1\le p<3$ by convolution (kernel $e^{-r}/(4\pi r)$). In dimensions one and two the singularity is bounded or logarithmic. Thus $P,\Delta u\in L^{8/3}$ using $1/c\le1$ and the $H^2$ gain for the $L^2$ term. The squared term is now in $L^{4/3}$. The kernel maps this to $L^4$ by Young's inequality with kernel in $L^2$. Consequently $\Delta u\in L^4$, $P\in H^2$, and $u\in H^4$ by multiplication with $1/c$ (constant plus an $H^2$ function). Iteration gives smoothness. The cutoff minimizer is smooth by bounded Fourier support and solves the projected equation.

## What evolution can be justified?

Let $\Pi$ be the orthogonal momentum cutoff above. For $iu_t=\Pi G$ on its range, all spatial derivatives are bounded into $L^2$ and $L^\infty$ by Fourier support. The rational nonlinearity has bounded derivatives on bounded density intervals. Expanding products, or moving the outer Laplacian onto the projector, gives a locally Lipschitz vector field in $L^2$ uniformly on bounded balls. Picard iteration gives local existence, uniqueness and continuous dependence. Self-adjoint projection and phase invariance give $\dot F=\dot M=0$. Mass bounds the solution globally in both directions. The cutoff is an extra assumption and makes the evolution spatially nonlocal.

At a first crossing in this subspace the entire minimizing set is orbitally stable in $H^2$: otherwise initial data approaching it would reach a fixed positive distance at some times. Conservation and continuity on bounded sets make those later fields a minimizing sequence after mass normalization by factors tending to one. Compactness modulo translations contradicts that distance, since the set includes translations. This is nonlinear set stability. For the uncut first-order equation the same implication holds during existence of a conserving flow. A general uncut quasilinear flow theorem remains open here. Adding $sM$ with $s>-e_s$ yields a positive conserved generator for the first-order model and only rotates its global phase. Its zero of energy per norm is therefore an extra convention.

For $u_{tt}=-\Pi(G+m_2u)$ use the same local argument on pairs. With $H=F+m_2M$, $E=\|u_t\|^2+H$ and $Q=-2\Im\int\bar u u_t$, energy and charge are constant. $M$ generally varies. For $m_2>-\min e$ the square bound controls both norms globally and gives nonlinear vacuum stability, also controlling $H^2$ by interpolation. Below $-\min e$ large packets give energy tending to minus infinity in free space. At equality the lower bound is zero without a strict mass margin. The linear uncut vacuum has $\omega^2=(1+A)q^2-2q+m_2$ and is gapped for $m_2>1/(1+A)$. For the first-order law the vacuum frequencies are real even for negative quadratic energy. Neither statement rules out instabilities about nonuniform solutions.

For smooth unprojected waves translation and rotation invariance give $-2\Re\int\bar u_t\nabla u$ and $-2\Re\int\bar u_t(x\times\nabla)u$ where defined. The first-order counterparts are $\Im\int\bar u\nabla u$ and its angular moment. P09's projected descent $u_t=-(G-\nu u)$ with $\nu=\Re\langle u,G\rangle/M$ gives $\dot F=-2\|u_t\|^2$, a different dynamics.

## Ring stability test

For $u=Ue^{-i\Omega t}$ the uncut wave equation requires $\nu=\Omega^2-m_2$ and $Q=2\Omega M$. Neutrality fixes $\nu=-m_2$. A fixed-norm Hessian omits the radial direction. For a neutral stationary profile the second derivative of $H[\sqrt t U]$ at one is
$$
b\int\rho^2-2A\int\frac{\rho|\Delta U|^2}{(1+\rho)^3}.
$$
A negative value supplies a negative wave Hessian direction. A positive value alone is insufficient. Linearization requires the full real Hessian with symmetries removed, or the charge-constrained rotating problem including gyroscopic terms. No conclusion about an individual winding state follows from the first-crossing theorem.

Mass #34 reports seven of twelve stable under its earlier discrete criteria, then stable 17 and 23 and unresolved 13 in the full-action extension. The reported geometric ratio 0.74875 and total energy ratio 1.32919 even order the pair differently. Both tested inertia tensors are anisotropic. The approximate relation $H_n-nK_0\simeq\pi B_0\mu_n$ requires a background subtraction and a dimensional conversion. It supplies no isolated rest-energy theorem. Later moving stability edges and islands require separate converged receipts. No extremum found in a parameter scan is used here as a universal bound.

