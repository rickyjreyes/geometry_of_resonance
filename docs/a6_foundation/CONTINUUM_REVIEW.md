# Uncut A6 evolution, high regularity and the continuation gap

Analytic proof submitted for independent review. The estimates below use the particular real Hessian and time independence of [P09/A6](A6_FOUNDATIONAL_DERIVATION.md). They do not apply to S004. Work on free space or a fixed flat torus, $1\le d\le3$, $A,b>0$, constant $h\in\mathbb R$. Rescale each positive constant clock separately to one. Write $H=F+hM$, $B=G+hu$, $K=DB$, with $B$ half the real gradient. Pairings are real, $Jv=iv$, $V=H^2$, $Y=L^2$, $V'=H^{-2}$. Use inhomogeneous Sobolev norms.

## Local theorem and limits

* Phase $Ju_t=B(u)$ has a unique local solution in $C H^6\cap C^1 H^2$ for $H^6$ data.
* Wave $u_{tt}=-B(u)$ has a unique local solution in $C H^4\cap C^1 H^2\cap C^2 L^2$ for $H^4\times H^2$ data.
* Both have two-sided lifespans bounded below on bounded data sets, continuous dependence in the displayed norms and continuation while those data norms stay bounded. The corresponding conserved quantities below hold for these solutions.
* No global generic high-regularity theorem or local energy-space flow is inferred. The stability conclusions at the end specify the topology and lifespan.

### 1. Form estimates

On each V ball the rational functional is smooth with bounded derivatives of every fixed positive order on that ball. Expand its derivatives using $V\hookrightarrow L^\infty$ and at most two Laplacian factors in $L^2$. Thus $K:V\to\mathcal L(V,V')$ is symmetric, with locally Lipschitz derivative. For $r=|u|^2$, $s=2\Re(\bar u z)$,
$$
\langle K(u)z,z\rangle=\int c|\Delta z|^2+2c's\Re(\overline{\Delta u}\Delta z)
+(c'|z|^2+c''s^2/2)|\Delta u|^2
-2|\nabla z|^2+(br+h)|z|^2+bs^2/2 .
$$
All adverse terms are bounded by $\epsilon\|\Delta z\|_2^2+C_{\epsilon,R}\|z\|_2^2$ for $\|u\|_V\le R$, by interpolation through $H^s$, $d/2<s<2$, and Young. Consequently $K+L$ with sufficiently large scalar shift $L=L(R)>0$ is uniformly coercive and bounded on V. The same holds for averages along segments.

### 2. Recovering spatial derivatives without dividing through a projector

Let P be a Fourier ball projector or the identity and $Pu=u$. For smooth u with V norm at most R,
$$
\|u\|_{H^4}\le C_R(1+\|PB(u)\|_Y),\qquad
\|u\|_{H^6}\le C_S(1+\|PB(u)\|_V)\quad(\|u\|_{H^4}\le S).
$$
For the first, pair with $\Delta^2u$ so the projection drops out. The leading term is $c\Delta^2u$. The remaining terms are bounded in Y by $C_R(1+\|u\|_{H^4}^{\theta})$ for some $\theta<1$. Explicitly, $\nabla c\cdot\nabla\Delta u$ uses $\|\nabla u\|_\infty\|u\|_{H^3}$, with the first factor interpolated through $H^{11/4}$, total exponent $3/8+1/2$. The other products use $\|\nabla u\|_\infty^2\|\Delta u\|_2$ or $\|\Delta u\|_4^2$ with embedding through $H^{23/8}$ for u. For the second apply $\Delta$ before testing with $\Delta^3u$. In $\Delta^2(c\Delta u)$ the single-derivative commutator costs $C_S\|u\|_{H^5}$, terms with two coefficient derivatives use $\partial^2 c\in L^\infty$, three use $L^4$ times $\partial^3u\in L^4$, four use $L^2$ times $\Delta u\in L^\infty$. The rest is bounded by the V algebra. Absorb by interpolation. Both estimates are independent of P.

### 3. Uniform existence and passage to the limit

Project the forces and data on balls increasing to infinity. For fixed P this is a locally Lipschitz ODE even on free space by band limitation. Put $v=u_t$. In the phase case $Jv_t=PKv$, in the wave case $v_{tt}=-PKv$. Define
$$
Y_L=\langle (K+L)v,v\rangle+
\begin{cases}0&\text{phase},\\ \|v_t\|_2^2&\text{wave}.\end{cases}
$$
Exact differentiation gives
$$
Y_L'=\langle DK(u)[v]v,v\rangle+2L\langle v_t,v\rangle .
$$
Indeed the unshifted principal work vanishes by skew symmetry or cancels against the kinetic derivative. The phase shift pairing costs at most $C_R\|v\|_V^2$ by duality and $\|P\|_{V\to V}\le1$. Thus $|Y_L'|\le C_R(Y_L+Y_L^{3/2})$. Initial energies are uniformly bounded since $B:H^6\to V$ and $B:H^4\to Y$ are continuous by products. Fix R one above the initial V bound. Integrating $\|u_t\|_V$ and comparing the scalar inequality gives a common positive time in both directions inside this ball. Section 2 recovers the stated uniform high norms from $PB=Jv$ or $-v_t$.

Weak-star extraction and local Rellich compactness give convergence of u locally in $C H^{s-\epsilon}$ for $s=6,4$ respectively and small positive $\epsilon$ (interpolate the V Lipschitz bound, then diagonalize on balls). Hence B passes in distributions by its weak form. Projector tails vanish on test functions by the uniform dual bound. Initial traces hold by weak continuity, using $v_t$ bounded in $V'$ for phase and $v_{tt}$ bounded in $V'$ for wave. In detail the bounded top variables v in V and wave $v_t$ in Y converge weakly at every time by equicontinuity against smooth tests and density. The limit has $u\in W^{1,\infty}V$, and $B(u)_t=K(u)v$ in $V'$ by the Banach chain rule. No convergence of products of two weak top derivatives has been used.

### 4. Uniqueness and the top energy identity

For two limits set $w=u_1-u_2$ and $\bar K=\int_0^1K(u_2+\theta w)d\theta$. The difference solves the same linear equations as v with $\bar K$ replacing K. This form is Lipschitz in time with derivative bounded by the two V speeds. Testing with $w_t\in V$ gives the shifted energy inequality $|E_w'|\le C E_w$ directly, with $\|w_t\|_Y^2$ included only for waves. This proves uniqueness even in the bounded weakly continuous class just constructed and lower-norm Lipschitz dependence. In particular no spatial derivative of a rough nonlinear coefficient is estimated in this comparison.

For the top identity, $v_t$ need not be in V. On compact interior time intervals mollify the differentiated equation in time. With $K(t)=K(u(t))$, the error
$R_\epsilon=(Kv)_\epsilon-K(t)v_\epsilon$
has $L^2_t V'$ norm $O(\epsilon)$ by Lipschitz continuity. Also $\|\partial_t v_\epsilon\|_{L^2_tV}=o(1/\epsilon)$ by subtracting v inside the derivative convolution and strong translation continuity in Bochner $L^2$. Thus its work tends to zero. Testing the mollified equation with $\partial_t v_\epsilon$ gives the identity of §3 in distributions, including the shift by duality. The other terms converge by strong time mollification in $L^2_tV$ for v and $L^2_tY$ for wave $v_t$, with uniform bounds. The energy therefore has an absolutely continuous representative.

To identify every time trace, restart the projected construction at any interior time a in both directions with the weakly continuous data there. These data belong to the high spaces by weak compactness. The velocities (wave accelerations) at a agree with the equation by continuity in $V'$ and the projected initial top variables converge strongly. By uniqueness the restarted limit coincides locally. Weak lower semicontinuity gives actual energy at t at most actual energy at a plus $C|t-a|$ locally. For this step **freeze the form at a** with error $C|t-a|+o(1)$ by the uniform V speed. Conversely weak continuity gives the lower limit at a. This proves continuity of actual energy, including one-sided endpoint traces, and hence strong continuity of the top variables by coercivity. The same argument applies from the original initial time. For the unprojected equation strong continuity of u in the full space follows by elliptic inversion as detailed next.

### 5. Continuous dependence at full regularity

For converging data the difference estimate gives uniform strong convergence $u_j\to u$ in V and, for waves, $v_j\to v$ in Y. The top variables converge weakly at each time by distributional identification and equicontinuity as in §3, even along moving times. Write $Z_j=(v_j,(v_j)_t)$ for waves and $Z_j=v_j$ for phase in the energy Hilbert space $V\times Y$ or V. Let $D_j$ be the squared shifted energy norm of $Z_j-Z$ with coefficient K(u). The uniformly Lipschitz scalar energies have a uniformly convergent subsequence. Their difference from the limiting solution's energy has pointwise limit $D=\lim D_j\ge0$ by weak convergence. In the integrated identity subtract the limit. The cubic form $DK(u)[v]$ paired twice with v has coefficients converging in norm by strong V convergence of u. Expand in $v_j-v$. Terms linear in the difference tend to zero at each time and are dominated. Terms of degree at least two cost $C D_j$. For the shift use $v_t=-JKv$ for phase or the Y pairing for waves, giving the same quadratic argument. Dominated convergence thus yields $D(t)\le C|\int_0^t D(s)ds|$ and $D(0)=0$. Gronwall gives zero. Weak convergence along moving times and strong continuity of Z upgrade this to uniform strong convergence. Every subsequence has this property.

For clarity, if bounded $u_j$ in $H^4$ converge in V and $B(u_j)$ converge in Y, then $c_j\Delta^2u_j$ converge in Y by the subleading product estimates of §2 and interpolation strictly below order four. Divide by $c_j\ge1$. Similarly with a uniform $H^6$ bound and convergence of B in V, the expanded $\Delta B$ recovers $\Delta^3u_j$ by interpolation below six. Apply these facts both to time traces and to converging solutions. The uniform lifespan now gives the continuation assertion by restarting before a proposed finite endpoint.

### 6. What can be carried globally

The chain rule on V gives $\dot H=2\langle B,u_t\rangle$. Hence phase conserves H and M by skew symmetry and phase invariance. Wave conserves $H+\|u_t\|_2^2$ and $-2\Im\int\bar u u_t$ by the equation and phase invariance. These are identities along the constructed solutions. Coercivity controls V for phase. For wave $H\ge(e_s+h)M$ with $e_s=\inf e$ gives uniform V and Y velocity bounds if $h>-e_s$. Even without this margin, $H\ge\|\Delta u\|_2^2/2-(2+|h|)M$ and $|\dot M|\le M+\|u_t\|_2^2$ bound V and Y velocity on finite intervals by Gronwall.

Consequently a finite endpoint requires $\int\|u_t\|_V\,dt=\infty$ there, since §3 bounds the logarithmic growth of $1+Y_L$ by $C_R(1+\|u_t\|_V)$. Neither conservation law controls that integral. A bound on it on every finite interval, uniform up to the maximal time, would suffice for global continuation. The top estimate does not close from energy data, where even its initial value may be infinite.

Exact global uncut solutions include the smooth constrained minimizers U with $G(U)=\nu U$ rotating as $e^{-i(\nu+h)t}U$ for phase, or with frequency $\pm\sqrt{\nu+h}$ when real for waves. On a torus a single spatial carrier also evolves globally for arbitrary complex amplitude and compatible carrier velocity by the invariant amplitude ODE and the confining positive quartic. These are invariant families, not an open-data global theorem.

For each mass in [the compactness result](COMPACTNESS_REVIEW.md), phase data in $H^6$ close in V to the entire minimizer set stay close in V **throughout their maximal lifespan**. Otherwise conservation makes the offending fields, after norm adjustment tending to one, a minimizing sequence, contradicting compactness and translation invariance. This estimate is uniform in time while solutions exist. Global set stability follows for any global conserving class, including the earlier fixed-cutoff flow. Wave vacuum has the corresponding lifespan energy bound for $h>-e_s$. For nonzero charge see §7. Nothing here establishes global regularity from a small V distance, stability of a particular ring, or an energy-space uniqueness theorem.

### 7. A charged minimizing family in d = 1, 2

Assume strict binding coefficients, $h>-e_s$, free space, and unit wave inertia. For all sufficiently small $0<|Q|$, the infimum of wave energy at prescribed charge Q is attained and its minimizing set is compact modulo translations in $V\times Y$. It is stable in that topology throughout the high-regularity lifespan. This proof also works on the fixed spectral subspace of the compactness theorem, where stability is global.

Indeed for $(u,p)$ of mass m and charge Q,
$$
\|p\|_2^2=\|p+iQ u/(2m)\|_2^2+Q^2/(4m).
$$
Minimize $R_Q(m)=I(m)+hm+Q^2/(4m)$ over positive m. Continuity and the lower bound $(e_s+h)m+Q^2/(4m)$ give attainment. Testing $m=|Q|$ bounds the infimum by $(e_0+h+1/4)|Q|$. Thus all optimal masses are between positive constants times $|Q|$, inside the small-mass compactness interval for Q sufficiently small. At an optimal m take a minimizer U and $p=-iQU/(2m)$. Varying its amplitude at optimized velocity gives $\nu+h=Q^2/(4m^2)$, so the state follows the global rotating solution of §6.

For any sequence with charges tending to this fixed nonzero Q and energies tending to the optimum, masses remain bounded away from zero and infinity. Pass to a limiting mass. The nonnegative square and the excess $F-I$ must vanish and the limiting mass must minimize $R_Q$ by continuity. Normalize to that mass and apply compactness. The velocity converges after the same translations by the square identity. Conserved charge and energy now give the claimed stability by contradiction, allowing nearby data even with slightly different charge. In three dimensions this argument remains conditional on compactness at **every** scalar optimum. This result does not assign a spatial winding or produce neutral particle masses.
