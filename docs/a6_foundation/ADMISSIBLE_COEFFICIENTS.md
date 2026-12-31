# Admissible coefficient ledger

> [Supplement §6](manuscript/A6_STRICT_BINDING.pdf) handles arbitrary positive Fourier ceilings and additional signs. In this earlier ledger the interval with a denominator b assumes b positive. The weak carrier criterion is unchanged for a ceiling retaining the weak shell, while the bulk optimum can already move if the ceiling excludes the dense carrier.

Physical energy density: $\left(a_4+\dfrac{\kappa_r}{|\psi|^2+\delta^2}\right)|\Delta\psi|^2-a_2|\nabla\psi|^2+\dfrac{\beta_F}2|\psi|^4$, with $\delta>0$. Dimensionless numbers: $A=\kappa_r/(a_4\delta^2)$ and $b=4\beta_F\delta^2a_4/a_2^2$. Proofs: [manuscript](manuscript/A6_ADMISSIBLE_THEORY.tex), §3, §4, §7. Units: [earlier ledger](FOUNDATIONAL_COEFFICIENT_LEDGER.md).

## Conditions on the five coefficients

| Property | Condition | Type |
|---|---|---|
| Bounded below at every norm, coercive in $H^2(\mathbb R^3)$ | $a_4>0$ and $a_4+\kappa_r/\delta^2>0$ | Sufficient. If either quantity is negative the infimum is $-\infty$ |
| Same with $a_4=0<\kappa_r$, $a_2>0$ | $\beta_F\ge a_2^2/(2\kappa_r)$ | Necessary and sufficient for boundedness |
| $F\ge-CM$ with one constant for all norms (given row 1) | $\beta_F\ge0$ | Necessary and sufficient |
| Dilute waves select a nonzero wavelength (given row 1) | $a_2>0$ | Necessary and sufficient |
| Some norm is bound (given row 1, $\beta_F\ge0$) | $\kappa_r>0$, $a_2>0$ and $2\beta_F(a_4\delta^2+\kappa_r)^2<\kappa_ra_2^2$ | Necessary and sufficient |

The last row is $b<2A/(1+A)^2$. It forces $b<\tfrac12$ and
$$\frac{1-b-\sqrt{1-2b}}b<A<\frac{1-b+\sqrt{1-2b}}b.$$

None of these depends on a spectral cutoff, provided the cutoff retains the wavenumber $k^2=q$.

## Derived scales

| Quantity | Value |
|---|---|
| Dilute wavenumber squared | $q=1/(1+A)$ |
| Bulk density, wavenumber squared | $r_s=\sqrt{2A/b}-1-A$, $\;1-\sqrt{Ab/2}$ |
| Bulk energy per norm | $e_s=-1+\sqrt{2Ab}-\tfrac b2(1+A)$ |
| Onset | $4\sqrt q/\gamma\le m_*\le4/(\sqrt q\gamma)$, $\gamma=Aq^2-b/2$ |

## Conditions with a clock (offset $h$ in $u_{tt}+G+hu=0$)

| Property | Condition | Type |
|---|---|---|
| Linearly stable vacuum | $h>q$ | Necessary and sufficient (strict gap) |
| Total energy nonnegative **for every admissible field** | $h\ge-e_s=1-\sqrt{2Ab}+\tfrac b2(1+A)$ in the binding region, $h\ge q$ outside it | Necessary and sufficient |
| A static neutral state can exist | $h\le w(A,b)=\sup_{r\ge0}\left[\dfrac{(1+r)^2}{(1+r)^2+A}-br\right]$ | Necessary |
| A static neutral state is a local energy minimum | $b\int\rho^2\ge2A\int\rho\lvert\Delta U\rvert^2(1+\rho)^{-3}$ | Necessary |
| A static neutral state is the absolute energy minimum | never | Obstructed |

The second row is a property of the theory at offset $h$. It is not a condition on one state. A particular state can have positive energy at a smaller offset, where other fields have energy tending to $-\infty$. For a neutral stationary $U$ the state's own energy is $A\int\rho\lvert\Delta U\rvert^2(1+\rho)^{-2}-\tfrac b2\int\rho^2$.

## What stays free

$A$ and $b$ are restricted to an open region. No point in it is selected. The amplitude $\delta$, the length $\sqrt{2a_4/a_2}$, the overall energy unit, the inertia and $h$ are not fixed by any derived relation. The parameter values used in earlier numerical work are choices.
