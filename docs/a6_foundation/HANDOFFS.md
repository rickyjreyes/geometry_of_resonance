# Mathematical handoffs

> Use the [updated dependency ledger](STRICT_BINDING.md) for Mass 34 and LHC 17. It tightens the multiplier and auxiliary energy tests and limits the conclusions that can be drawn from grid comparisons in this earlier record.

Nothing here has been written to the other repositories. No measured mass or spectrum was used.

## Mass, [PR 34](https://github.com/rickyjreyes/mass/pull/34)

Use these without calibration. For a neutral static state, $h=-\nu$.

1. $0<b<2A/(1+A)^2$ for any bound norm.
2. $1-\sqrt{2Ab}+\tfrac b2(1+A)\le h\le w(A,b)$ for a static state with nonnegative total energy.
3. $M>4\sqrt q/\gamma$, and more sharply the certified bound below, for any state with $F<-qM$.
4. $b\int\rho^2\ge2A\int\rho|\Delta U|^2(1+\rho)^{-3}$ for local stability of a neutral state in amplitude.
5. $\nu\le-q$ for any global minimizer.

| $A$ | $b$ | $2A/(1+A)^2$ | $h$ window | $m_*$ bracket |
|---|---|---|---|---|
| 4 | 0.1 | 0.32000 | 0.35557 – 0.50415 | 42 – 81.32 |
| 6.5 | 0.0855 | 0.23111 | 0.26635 – 0.45795 | 71 – 150.47 |
| 2.5 | 0.2 | 0.40816 | 0.35000 – 0.41946 | 34 – 71.90 |
| 1 | 0.1 | 0.50000 | 0.65279 – 0.71219 | 18 – 28.29 |

**Reconciliation at $A=4,b=0.1$.** Condition 2 with $h=-\nu$ requires $0.35557\le-\nu\le0.50415$. Values of $\nu$ are from the PR 34 result files at `f967cbe`, two grids each.

| State | $-\nu$ | Finite-grid stability (PR 34) | Condition 2 |
|---|---|---|---|
| $M=18000$, $n=12$ | 0.3209–0.3211 | negative mode | fails |
| $M=18000$, $n=15$ | 0.3491–0.3493 | stable | **fails** |
| $M=18000$, $n=16$ | 0.3561–0.3564 | stable | passes narrowly |
| $M=18000$, $n=17$ | 0.3620–0.3622 | stable | passes |
| $M=18000$, $n=19$ | 0.3703–0.3705 | stable | passes |
| $M=18000$, $n=20$ | 0.3729–0.3730 | negative mode | passes |
| 1100 per turn, $n=12$ | 0.3535–0.3537 | stable | **fails** |
| 1100 per turn, $n=16$ | 0.3581–0.3583 | stable | passes |
| 1100 per turn, $n=20$ | 0.3605–0.3608 | stable | passes |
| 925 per turn, $n=12,16,20$ | 0.3662–0.3720 | unresolved, negative, negative | passes |
| Fixed offset, $n=13,17,23$ | 0.36277 | unresolved, stable, stable | passes |

Two consequences:

* Stability of the second variation and positivity of the energy are independent. The two states marked **fails** are stable on the grids, but as *neutral* states their offset makes the total energy unbounded below on large packets. They can still be used at fixed norm, or with a nonzero charge and a separate offset.
* The window does not predict which states have a negative mode. It is a necessary condition for a positive-energy neutral state and nothing more.

The $A=1$ controls ($-\nu$ from 0.627 to 0.643) all fail condition 2, whose lower end there is 0.65279.

**Restriction on interpretation.** These rings are not global minimizers. At $M=18000$ the $n=16$ ring has $F/M=-0.3051$; a state of zero winding reaches $-0.3186$ on two grids. At $M\approx12000$ the $n=12$ ring has $-0.2963$ against $-0.3128$. Winding and angular momentum give no global energetic protection. Call the stable rings *locally stable, energetically metastable*. A neutral static state is never the absolute minimum of the wave energy. A lifetime needs a barrier calculation, which does not exist yet.

## LHC, [PR 17](https://github.com/rickyjreyes/LHC/pull/17)

* The no-go for a Lorentz-invariant vacuum is confirmed and strengthened. It holds for two independent reasons, and reversing the gradient sign removes only one.
* The two-field finite-speed model recovers $F$ only as $\alpha\to\infty$. The inertia bound shows this is forced for any number of fields, not a defect of that model.
* Its energy condition tends to $h\ge-e_s$ in the same limit, so the large-packet obstruction is the same one.
* A finite-speed prediction must therefore state its corrections to $F$. Results that use the exact static functional and a local causal field at once are inconsistent.

## CMS, [PR 22](https://github.com/rickyjreyes/wct-cms/pull/22)

* The kinetic metric stays underdetermined. Positive energy and finite vacuum speed give only $Z\ge D/(\alpha+v^2k^2)$.
* A finite-wavelength response can be used as a medium or preferred-frame response. It cannot be a vacuum two-point function of a positive relativistic theory.
* No resonance position, width or frequency follows from A6 without a value for $A$, $b$, the units and the clock. None is derived.
