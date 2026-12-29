# Continuation, global limits and the unresolved feedback term

Use the exact A6 notation of [the local analysis](CONTINUUM_REVIEW.md), $V=H^2$, $Y=L^2$, $J=i$, $H=F+hM$, $B=G+hu$, $K=DB$, $v=u_t$. Work in dimensions 1–3 on free space or a fixed flat torus, with $A,b>0$, real h, unit clocks. All pairings are real. These are analytical results submitted for review.

## 1. A lower-order continuation criterion for both clocks (PROVED)

For the local phase class $C H^6\cap C^1 V$ and wave class $C H^4\cap C^1 V\cap C^2Y$, a finite maximal endpoint T requires

$$
 \int_0^T\|u_t\|_\infty\,dt=\infty. \tag{4}
$$

Use the preceding local theorem and its time-mollified shifted Hessian identity. On every finite time interval up to a putative endpoint, the field V norm is bounded by R from the phase invariants or the wave mass Gronwall estimate. Write $Y_L=\langle(K+L)v,v\rangle$ plus $\|v_t\|_2^2$ for waves only, with L chosen for this ball. In $D^3H(u)[v,v,v]$ the only terms with derivatives have bounds by a constant depending on R times the integrals of

$$
 |v||\Delta v|^2,\quad |v|^2|\Delta u||\Delta v|,\quad |v|^3|\Delta u|^2 .
$$

Indeed differentiate $c(|u|^2)$ as a smooth function of two real field components on a bounded disk. At most two variations can hit the Laplacian factors. The quartic costs at most $C_R\|v\|_\infty\|v\|_2^2$. Extract one supremum factor from each, use $V\hookrightarrow L^\infty$ on the others and Cauchy–Schwarz. Since $DK=D^3H/2$ in form notation, the cubic work costs at most $C_R\|v\|_\infty\|v\|_V^2$. For phase, $v_t=-JKv$ in $V'$ bounds the shift work by $C_R\|v\|_V^2$. For waves use $2L\|v_t\|_2\|v\|_2$. Thus

$$
 |Y_L'|\le C_R(1+\|v\|_\infty)Y_L .
$$

Gronwall and the prior elliptic recovery give the assertion. The speed now enters without spatial derivatives, through a spatial supremum. In particular a bound in $L^1_tH^s_x$, $s>d/2$, suffices. The same comparison gives the conditional blow-up rate $Y_L^{1/2}\gtrsim_R (T-t)^{-1}$ near a finite endpoint by integrating the earlier scalar inequality for $1+Y_L$. No universal time-integrated supremum bound has been derived.

## 2. Exact obstruction to estimates from bounded energy sets (PROVED)

The original speed integral cannot be bounded uniformly on bounded energy sets, even for arbitrarily small data in the energy topology. Normalize torus volume to one. For $N$ a large integer take the pure carrier $U_N=a_Ne^{iNx_1}$ with $a_N=\epsilon N^{-2}$, fixed $0<\epsilon\le1$. Define

$$
 d_N=(1+A/(1+a_N^2)^2)N^4-2N^2+h+b a_N^2.
$$

Differentiating $r c(r)$ gives exactly this frequency contribution. For phase use $u=e^{-id_Nt}U_N$. For wave take $u=e^{-i\sqrt{d_N}t}U_N$ (positive $d_N$ for large N). Both are smooth exact solutions. The field $H^2$ norm, wave velocity $L^2$ norm and conserved energies are respectively $O(\epsilon),O(\epsilon),O(\epsilon^2)$ uniformly. For any fixed positive T the phase and wave integrals of the $H^2$ speed are respectively asymptotic to $T\epsilon(1+A)N^4$ and $T\epsilon\sqrt{1+A}N^2$. The phase integral in (4) also diverges along this sequence like $T\epsilon(1+A)N^2$. For waves the latter stays bounded in this example. The phase carriers have constant density so even an unbounded absolute speed can accompany zero stiffness variation.

This refutes uniform energy-ball control of the specified quantities on the torus. Every individual trajectory above continues globally. Neither finite-time singularity nor failure of a free-space dispersive estimate follows. A bootstrap using only $Y'_L\lesssim Y_L+Y_L^{3/2}$ allows divergent scalar majorants. Small energy alone does not preclude the carrier test. Frequency or normal-form approaches must exploit additional information such as cancellations in the signed cubic work, dispersive spacetime control, or high initial regularity. We have no closure of that step.

## 3. Global energy-bounded limits with an explicit defect (PROVED)

For arbitrary phase data $u_0\in V$ or wave data $(u_0,p_0)\in V\times Y$, a sequence of increasing Fourier projections has a subsequence converging on all compact times to the following objects. There is a weakly V-continuous field u, a nonnegative spatial Radon measure $\mu_t$ with locally essentially bounded total mass in time, and for waves a weakly Y-continuous velocity $p=u_t$. Distributionally, with the prescribed initial traces,

$$
 Ju_t=B(u)+c'(|u|^2)u\,\mu_t
 \quad\text{or}\quad
 p_t=-B(u)-c'(|u|^2)u\,\mu_t. \tag{5}
$$

The phase mass or wave charge is conserved for all times. Phase $H(u(t))\le H(u_0)$ at every time. Wave energy is at most its initial value at every time for $h\ge-e_s$, where $e_s=\inf e$. A stronger almost-everywhere inequality includes $\int c(|u|^2)d\mu_t$ on the left in each of those cases. For other h we assert a finite-interval bound for waves. This gives a global generalized evolution. A solution to the ordinary weak equation requires the extra term in (5) to vanish. The [direct comparison argument](REFEREE_REVIEW.md) proves agreement with a strong solution under the stronger weighted inequality. Uniqueness after strong comparison remains open.

**Construction.** Use orthogonal Fourier balls $P_j\to1$ on both data and force. On each projected space the locally Lipschitz ODE is global by the uniform V and wave Y velocity bounds of the local analysis, which apply on every finite interval by conservation and Gronwall. The bound for $B:V\to V'$ gives uniform phase time derivatives or wave accelerations in $L^\infty_{loc} V'$. Diagonal extraction on compact intervals, testing against a dense set and using equicontinuity, gives weak convergence in V for the fields and in Y for wave velocities at every time, uniform on compact times against fixed dual tests. Interpolation between $V'$ and V gives equicontinuity in $H^s$ for every $-2<s<2$. Local Rellich then yields strong local convergence in $C_tH^s_{loc}$, in particular local uniform convergence of the fields for $d/2<s<2$.

The measures $|\Delta u_j|^2dx\,dt$ have uniformly bounded spatial mass per unit time on compact intervals. Extract a weak-star limit against $L^1_t C_0$ tests, using separability and the representation by weak-star measurable measures. Local weak lower semicontinuity against nonnegative smooth weights gives $|\Delta u|^2dx\,dt+\mu_tdt$ with $\mu_t\ge0$. Passage through smooth test functions now gives (5). In particular $c_j\Delta u_j$ passes weakly locally, the density factor multiplying the squared Laplacian converges uniformly locally, and projection errors on tests vanish in $L^1_t V$. Loss of energy to spatial infinity need not be recorded in this local defect.

**Invariants and energy.** For phase the Hilbert triple chain rule gives $M'=2\langle u_t,u\rangle=0$ by phase invariance and the real scalar defect multiplying u. In detail one can convolve u in time, apply the product rule, then pass in $L^2_tV$ and $L^2_tV'$ on interior intervals. Interpolation gives strong Y continuity. For waves the same argument gives the derivative of $-2\Im\int\bar u p$ by pairing $p_t$ with $iu\in V$ and using $\Im\int\bar p p=0$. This identity holds for all traces by strong Y continuity of u and weak Y continuity of p. Thus the defect cannot act as a source of mass or charge.

Write the integrated H using the nonnegative square $c|\Delta u+u/c|^2$ plus $(e(r)+h)r$. For phase add a constant times M to make this latter term nonnegative and then cancel by mass conservation. For wave $h\ge-e_s$ no shift is needed. Weak lower semicontinuity on compact spatial sets followed by exhaustion proves the all-time inequalities, since projected initial energies converge. For time-integrated nonnegative compact weights, expand the square locally. Its $|\Delta u_j|^2$ part contributes the extra $c\mu_t$, the mixed and lower parts pass by local strong field convergence. Apply lower semicontinuity to the wave kinetic term. Exhaust space and vary the temporal weight to get the stronger almost-everywhere inequality. In particular local strong convergence of the Laplacians in spacetime suffices for the ordinary equation. The weaker condition $u\mu_t=0$ also suffices since $c'$ is finite and nonzero.

**Consistency while a strong solution exists.** On any compact interval of the prior strong solution U compare the projected solution with $W=P_jU$, $w=u_j-W$. The residual $R=P_j[B(W)-B(U)]$ tends uniformly to zero in V for phase and Y for waves by continuity on the compact path. Use the shifted relative potential
$$
 D=H(u_j)-H(W)-2\langle B(W),w\rangle+L\|w\|_2^2
$$
plus $\|w_t\|_2^2$ for waves. Taylor's integral formula gives uniform equivalence to the squared energy-space difference on bounded V balls. Differentiation gives the Taylor remainder $2\langle B(u_j)-B(W)-K(W)w,W_t\rangle=O(\|w\|_V^2)$, shift work and residual work. In phase $Jw_t=P_j[B(u_j)-B(W)]+R$, so the latter is $-2\langle R,w_t\rangle$, bounded by $C\|R\|_V(\|w\|_V+\|R\|_V)$ by duality. Wave gives $-2\langle R,w_t\rangle$ in Y after kinetic cancellation. Bound shift work by the same duality for phase and Y for wave. Gronwall gives strong uniform energy-space convergence from identical projected data, and zero defect on the interval. This argument also applies to converging projected data. It proves consistency of these approximations, without assuming an energy-space solution map.

**Why the defect matters.** On a torus let $u_j=a+j^{-2}e^{ijx_1}$ with real $a\ne0$. Then $u_j\to a$ uniformly and weakly in V but $|\Delta u_j|^2=1$ while $|\Delta a|^2=0$. The extra force is $c'(a^2)a$. This is a test of the compactness inference only. It does not exhibit defect formation for solutions from one fixed datum.

## 4. All-time minimizing-set control for the projected limits (PROVED)

For a compact mass from the [mass theorem](COMPACTNESS_REVIEW.md) or a compact charge from [the charge theorem](THREE_DIMENSIONAL_BINDING.md), the corresponding limits in §3 remain arbitrarily close in the energy topology to the full minimizing set for all times, given sufficiently small initial distance. For the wave statement assume $h>-e_s$. Indeed the invariants and all-time upper bound imply that any alleged sequence of exit traces would be a minimizing sequence with converging masses or charges. Normalize for phase, or apply the varying-charge compactness argument for wave. This contradicts the distance lower bound. No flow uniqueness is needed. For exact minimizing data the limits coincide with the global smooth rotations by the preceding comparison. For nearby data this is stability of a class of generalized limits. Stability for global strong solutions on an open set remains CONDITIONAL.

## 5. Remaining proof obligations

Global strong continuation for arbitrary or small smooth data on free space remains OPEN for each clock. The unresolved estimate is time integrability in (4), or a replacement controlling signed high-order work. In particular the critical spatial estimate for binding gives no time derivative control. For ordinary global weak solutions from arbitrary energy data one must eliminate the feedback defect, for instance by local strong Laplacian compactness or showing concentration occurs only at zeros. Charge conservation by itself supplies neither. No new higher Hamiltonian invariant, normal-form cancellation or dispersive estimate closing these steps is claimed.
