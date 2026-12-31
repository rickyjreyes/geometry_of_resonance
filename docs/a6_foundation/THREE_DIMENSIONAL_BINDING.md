# Three-dimensional dilution thresholds and localized charged waves

> [Supplement §5](manuscript/A6_STRICT_BINDING.pdf) extends the charge result to every strictly bound charge in the uncut complex problem. The first-crossing construction below still applies.

> **Update.** The constant in (2) is now sharp, the threshold has an explicit two-sided bracket, and attainment holds on all of $(m_*,2m_*]$. See [existence and binding](EXISTENCE_AND_BINDING.md). The charge results below are unchanged.

**PROVED** here means an analytical derivation submitted for review. The estimates use the exact reciprocal stiffness. No finite-volume observation or numerical threshold enters. We work on the full $H^2(\mathbb R^3;\mathbb C)$ with unit wave inertia and use [the preceding compactness theorem](COMPACTNESS_REVIEW.md), in particular its one-sided splitting lemma. We use the standard sphere extension theorem stated below.

## 1. A coercive remainder and a critical estimate

Write $q=(1+A)^{-1}$, $e_0=-q$, $z=(\Delta+q)u$, $m=\|u\|_2^2$, $r=|u|^2$, $\gamma=Aq^2-b/2$. Assume $A,b>0$. Integration by parts and expansion give the exact identity

$$
 F-e_0m=\|z\|_2^2+A\int\frac{|z+qru|^2}{1+r}-\gamma\int r^2. \tag{1}
$$

Indeed the coefficient of $|z|^2$ is $c$, the cross term is $2Aqr\Re(\bar u z)/(1+r)$ and the remaining potential is $br^2/2-Aq^2r^2/(1+r)$. This keeps an entire unweighted residual square even at high density.

We claim, with finite $C_q$ independent of the field,

$$
 \|u\|_4^4\le C_q m\|z\|_2^2. \tag{2}
$$

Use unitary Fourier transform. The sphere extension inequality $\|\int_{S^2}e^{ix\cdot\omega}g(\omega)d\sigma\|_{L^4(\mathbb R^3)}\le C_E\|g\|_2$ with surface measure is the classical endpoint theorem, e.g. [D. Foschi, Global maximizers for the sphere adjoint Fourier restriction inequality](https://arxiv.org/abs/1310.2510). Put $f(s)=\|\widehat u(s\cdot)\|_{L^2(S^2)}$. Minkowski, spatial scaling and Cauchy–Schwarz give for $a>0$

$$
 \|u\|_4^2\le (2\pi)^{-3}C_E^2
 \left(\int_0^\infty s^{5/4} f(s)\,ds\right)^2
 \le (2\pi)^{-3}C_E^2(a^2m+\|z\|_2^2)
 \frac12\int_0^\infty\frac{y^{-1/4}\,dy}{a^2+(y-q)^2}.
$$

For $y\ge q/2$ the last factor including the half is at most $\pi(q/2)^{-1/4}/(2a)$. Below $q/2$ the denominator is at least $aq$ by AM-GM. Thus the factor is at most $D_q/a$ with $D_q=\pi(q/2)^{-1/4}/2+2(q/2)^{3/4}/(3q)$. Choose $a=\|z\|_2/\sqrt m$ for nonzero u (the sphere has Lebesgue measure zero). This proves (2) with $C_q=[2(2\pi)^{-3} C_E^2D_q]^2$, first on Schwartz fields then by density. It covers arbitrary angular concentrations, including several caps and radial shells simultaneously.

## 2. The mass threshold

Take $\gamma>0$. Denote the constrained infimum by $I(m)$, $J(m)=I(m)/m$ and let $e_s=\min_{r\ge0}[-1/c(r)+br/2]$. Set

$$
 m_* = \inf\{m>0:I(m)<e_0m\}.
$$

Then $0<1/(\gamma C_q)\le m_*<\infty$. In fact (1)–(2) give a positive residual coefficient for masses strictly below this explicit bound. The wide plateau trials at the bulk density give $J(m)\to e_s<e_0$ at infinity. Their masses vary continuously through every sufficiently large value by varying the radius with a fixed monotone edge. Subadditivity and the dilute test give $I(m+t)\le I(m)+e_0t$. Consequently the strictly bound masses are exactly $(m_*,\infty)$ by continuity. At or below threshold equality holds, and a sequence of dilute shell packets prevents compactness of all minimizing sequences. Attainment at or below the explicit lower bound is impossible. Indeed the radial integral estimate is strict for every fixed positive a by extending the high part to the entire real line. Apply the estimate directly to the field by Fourier truncation and Minkowski at its chosen a, retaining the exact integral before bounding it. The resulting strict version of (2) excludes equality for any nonzero minimizer there. This argument alone leaves possible coexisting minimizers at equality elsewhere unresolved. For $\gamma\le0$ the earlier pointwise bound excludes strict binding at all masses.

The threshold concerns beating dilution. Exclusion of splitting into two localized components requires a separate argument. Open intervals of compactness around mass records follow from the preceding theorem.

## 3. A distinct charge threshold

Fix $h>-e_s$, $\omega_0=\sqrt{h+e_0}$ and $\omega_s=\sqrt{h+e_s}>0$. Use charge $Q=-2\Im\int\bar u p$ and total energy $F+hM+\|p\|_2^2$. By conjugation put $x=|Q|>0$. Completing the velocity square gives the infimum

$$
 E(x)=\min_{m>0}\{I(m)+hm+x^2/(4m)\},\qquad L(x)=E(x)/x .
$$

This scalar minimum exists by continuity and coercivity at zero and infinity. A scalar minimum need not supply a field. We have $\omega_s\le L\le\omega_0$ by minimizing the bounding linear mass energies plus the velocity term. Every optimal mass lies in $[x/(4\omega_0),\omega_0 x/\omega_s^2]$. This proves continuity of the value and upper semicontinuity of the compact optimizer set by local compactness (see the [scalar counterexample](REFEREE_REVIEW.md) for the selection issue), and $L(x)\to\omega_s$ at infinity by testing $m=x/(2\omega_s)$.

For $m>m_*$ write $d(m)=e_0-J(m)>0$. Strict advantage over $\omega_0 x$ occurs precisely when some such m satisfies

$$
 2m(\omega_0-\sqrt{d(m)})<x<2m(\omega_0+\sqrt{d(m)}). \tag{3}
$$

Indeed the difference divided by m is $(x/(2m)-\omega_0)^2-d(m)$. The union is open and connected since every interval meets the continuous center ray $2\omega_0(m_*,\infty)$ contained in the union. It extends to infinity. Thus strict charged binding is exactly $x>x_*$, where

$$
 x_*=\inf_{m>m_*}2m(\omega_0-\sqrt{d(m)}),\quad
 0<2m_*(\omega_0-\sqrt{e_0-e_s})\le x_*\le2\omega_0m_*.
$$

For $0<x<x_*$ no bound mass can even tie the dilute value by (3) and the definition of the left endpoints. Equality then requires $m=x/(2\omega_0)<m_*$. At sufficiently small charge this contradicts the explicit nonattainment range if a field optimizer is claimed. At every $x\le x_*$ dilute sequences preclude compactness. No numerical or sharp endpoint value is asserted.

## 4. Strict splitting and attainment on open charge intervals

For each $l\in(\omega_s,\omega_0)$ let x be the first positive charge with $L(x)=l$. It exists by the endpoint limits. For every $0<y<x$,

$$
 E(y)+E(x-y)>E(x).
$$

This follows from the two smaller ratios. More generally ordinary subadditivity follows by choosing scalar optimal masses, using subadditivity of I and the velocity inequality $(x_1+x_2)^2/(m_1+m_2)\le x_1^2/m_1+x_2^2/m_2$.

At any strictly charged-bound x with strict charge splitting, **every** scalar optimal mass m has $J(m)<e_0$ and strict mass splitting. Otherwise an equality split at $0<t<m$ would give, by assigning $y=xt/m$,

$$
 E(y)+E(x-y)\le I(t)+I(m-t)+hm+x^2/(4m)=E(x).
$$

The velocity costs add exactly. This contradiction closes the missing compactness condition for all optimal masses at once. The earlier free-space lemma applies to each. For a minimizing sequence with charges approaching a fixed nonzero Q, the masses are bounded above and away from zero. Pass to a limiting mass m. The field excess over I and the velocity square $\|p+iQu/(2m)\|^2$ (using each sequence member's own mass and charge) go to zero by continuity. Normalize the fields to mass m with energy error tending to zero by the uniform $H^2$ bound. Compactness now gives strong convergence modulo common translations in $H^2\times L^2$. This proves attainment and compactness.

The charge record has an open neighborhood with both strict inequalities. Otherwise take $x_j\to x$ with equality splits $y_j\le x_j/2$. Continuity forces $y_j\to0$. Put $t_j=x_j-y_j$ and choose optimal masses $m_j$ at $t_j$. Pass to a subsequence converging to an optimal m at x. The quadratic trial $f_m(t)=I(m)+hm+t^2/(4m)$ touches $E(x)=lx$ and lies above $lt$ to the left. Hence $x/(2m)\le l$. Testing at $x_j$ with $m_j$ gives

$$
 E(x_j)-E(t_j)\le y_j(2t_j+y_j)/(4m_j)\le (l+o(1))y_j
 < E(y_j),
$$

a contradiction. This proves nonempty open charge intervals in three dimensions. It leaves arbitrary nonrecord charges outside those intervals unclassified.

## 5. Global trajectories and the stability quantifier

At an optimum vary the field amplitude with velocity optimized at fixed Q. The Euler equation is $G(U)+hU=\Omega^2 U$ with $\Omega=Q/(2m)$. Spatial smoothness follows from [the elliptic bootstrap](COMPACTNESS_REVIEW.md). Hence $u(t)=e^{-i\Omega t}U$ gives an exact **global uncut** wave solution in three dimensions. The same profile gives a global phase solution with frequency $\Omega^2$. Nearby high-regularity wave solutions remain close to the full minimizing set in $H^2\times L^2$ throughout their lifespan by the preceding compactness argument applied at hypothetical exit times and conservation. The phase statement at each optimal mass uses the fixed-mass minimizing set. Global classical orbital stability for an open neighborhood still requires global continuation. See [global limits](GLOBAL_LIMITS.md) for a weaker all-time assertion.

No winding number, physical units, uniqueness of the minimizer or particle interpretation enters this proof.
