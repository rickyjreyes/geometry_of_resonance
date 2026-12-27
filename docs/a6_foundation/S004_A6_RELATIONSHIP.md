# S004 and A6 under the same conventions

Use the physical overall sign of [Phase XXXIII's companion report, §§1–2](../s004_closure/S004_FOUNDATIONAL_CLOSURE_REPORT.md) on a fixed inertial foliation. Preserve **S004_SCOPED_NO_GO_PROVED** and **S004_FOUNDATIONAL_RECOVERY_NOT_ESTABLISHED** for the spatial boundary member. The [variable-coefficient theorem](../s004_closure/VARIABLE_COEFFICIENT_ILLPOSEDNESS.md) concerns regular points of smooth backgrounds. Its full analytic argument extends beyond the Lean ingredients.

Write $x=(\Re\psi,\Im\psi)$, $a=x_{tt}$, $d=\Delta x$, $w=\rho/(\rho+\epsilon^2e^{-2\alpha\rho})^2$, $D=2\kappa+\gamma$, $C=\kappa+\theta+\gamma$ and $R=\kappa|a|^2-Da\cdot d+C|d|^2$. Then
$$
L=|x_t|^2-|\nabla x|^2+V-wR,
$$
$$
x_{tt}-\Delta x-(V'-w'R)x+
\partial_t^2[w(\kappa a-Dd/2)]+\Delta[w(Cd-Da/2)]=0 .
$$
The last two terms come from twice integrating the acceleration and spatial Hessian variations. The flat adjoint here cannot replace the general foliation adjoint. At $w>0$, the leading symbol divided by $w$ on a real Fourier covector is
$\kappa(\omega^2-q)^2-\gamma(\omega^2-q)q+\theta q^2$, $q=|k|^2$.
Completion of the square leaves $(\theta-\gamma^2/(4\kappa))q^2>0$ for $q>0$ in the source region, and $\kappa\omega^4$ at $q=0$. The temporal roots include growing modes at arbitrarily large spatial frequencies. At nodes the acceleration rank drops and this regular argument does not apply.

The acceleration Hessian is $-2\kappa w I_2$. With $v=x_t$, $p_2=w(Dd-2\kappa a)$ and $p_1=2v-\dot p_2$, the canonical density $p_1\cdot v+p_2\cdot a-L$ is affine in unrestricted $p_1$ and unbounded at nonzero $v$. There are four real canonical pairs per point on the regular stratum.

| Comparison | A6 wave completion | A6 first-order completion |
|---|---|---|
| Equation in scaled time | $u_{tt}+G+m_2u=0$ | $iu_t=G$ |
| Leading frozen dispersion | $\omega^2=c q^2$ | $\omega=\pm c q^2$ in the real system |
| Phase space | two real pairs, momenta $2x_t$ | one pair after eliminating two second-class momentum constraints |
| Generator | kinetic energy plus $F+m_2M$ | $F$ on the conserved norm sphere |

For the first-order kinetic term $i(\bar u u_t-u\bar u_t)/2=y\dot x-x\dot y$, the constraints $p_x-y,p_y+x$ have Poisson bracket $-2$. Neither completion has an acceleration variable in its Lagrangian. Their leading dispersions use the natural time-space scaling, not the ordinary fourth-order spacetime symbol of S004. Both are dispersive with unbounded high-frequency group speed in the uncut linear theory. Neither proves relativistic causality.

**Scope of inequivalence.** An invertible point transformation conjugates the acceleration Hessian by a nonsingular Jacobian. A boundary term preserving this jet order does not change the equations. The different initial-data counts and principal time orders rule out regular full local equivalence through such changes. Setting $\kappa=\gamma=0$ leaves a positive gradient energy and a coefficient $\theta w$ vanishing at vacuum. Static restriction instead gives $+|\nabla x|^2+Cw|\Delta x|^2-V$. Neither yields A6's negative gradient and nonzero vacuum fourth-order stiffness in the original field for any potential. An arbitrary singular or nonlocal reduction is outside this exclusion.

**The actual limited bridge.** [E1–E4](../cross_paper/CORRECTED_ACTION_TO_EFT_KERNEL.md) project a nonzero homogeneous on-shell background onto one real low pole in a separated spectral window. With that source's $K,G_s,T,m^2$ and $s=\sqrt{1-4Km^2}$, the coefficients are $C_0=(1-s)/(2K)$, $C_2=1-G_s C_0/s$, $C_4=T/s+G_s^2m^2/s^3$. For $C_2<0$ complete the square at $-C_2/(2C_4)$ through order $q^2$. This matches the shape of a weak kernel in a controlled range. The phase component differs, the multiplier fails at the upper pole and nonlinear products need not preserve spectral support. No invariant nonlinear sector or A6 quotient follows. The independent A6 choices avoid the regular acceleration premise by changing the equations. They do not cure the S004 evolution.

