# Existence, binding and fragmentation without a cutoff

> [Subsequent proof](STRICT_BINDING.md) extends attainment to all strictly bound masses in the uncut complex three-dimensional problem and excludes the edge for each minimizer. Earlier, weaker results are retained below.

Full proofs are in [the manuscript](manuscript/A6_ADMISSIBLE_THEORY.tex), §§4–7. They are written for independent review and have not had one. No result here uses a spectral cutoff.

Notation: $q=1/(1+A)$, $\gamma=Aq^2-b/2$, $I(m)$ the infimum of $F$ at norm $m$, $J=I/m$. A mass is *bound* if $I(m)<-qm$, the value of a wave spread to nothing.

## Results

| # | Statement | Status |
|---|---|---|
| 1 | Some mass is bound exactly when $b<2A/(1+A)^2$. Then the bound masses are exactly $m>m_*$. | Unconditionally derived |
| 2 | $\dfrac{4\sqrt q}{\gamma}\le m_*\le\dfrac{4}{\sqrt q\,\gamma}$ for every admissible $(A,b)$. The ratio is $1+A$. | Unconditionally derived |
| 3 | A sharper computable lower bound. At $A=4,b=0.1$: $42<m_*\le81.312$ (previously 16.26–81.32). | Unconditionally derived, interval arithmetic |
| 4 | No minimizer sits on a flat piece of $I(m)+qm$. | Unconditionally derived |
| 5 | $I(m)+qm$ is strictly decreasing for $m\ge m_*$. | Unconditionally derived |
| 6 | Every minimizing sequence with $m>m_*$ splits into fewer than $m/m_*$ attained minimizers, each heavier than $m_*$. No norm disperses. | Unconditionally derived |
| 7 | For $m_*<m\le2m_*$ a minimizer exists, minimizing sequences converge up to translation, and subadditivity is strict. | Unconditionally derived |
| 8 | Either $m_*=4/(\sqrt q\gamma)$, or a finite-amplitude minimizer exists at $m_*$ itself. | Unconditionally derived |
| 9 | For $Ab$ fixed below 2 and $A$ large, $m_*\le CA(\log A)^3$, far below $4/(\sqrt q\gamma)$. Certified below it at $A=300$ and $A=1000$. | Unconditionally derived |
| 10 | At $A=4,b=0.1$, $m_*=81.31$. | Numerically supported, radial fields only |
| 11 | Global minimizers exist at arbitrarily large masses for every admissible $(A,b)$. | Unconditionally derived |
| 12 | Minimizers never fragment at any mass. | Underdetermined. Follows if $J$ is decreasing |

Results 4–7 supersede the earlier restriction to neighbourhoods of first crossings. The [first-crossing proof](COMPACTNESS_REVIEW.md) was audited and stands. Its order-theoretic core is now in Lean. Its analytic part is not.

## How the main step works

A dispersed remainder can only coexist with a minimizer whose multiplier is exactly $-q$, the edge of the spectrum, and only where $I(m)+qm$ is flat. On such a piece the second variation is nonnegative for all perturbations. Testing it on spherical waves of high angular momentum shows the minimizer decays exponentially, because the tail of the energy is attractive. The cubic equation then triples the decay rate repeatedly, which forces compact support, and unique continuation gives zero.

## The cutoff

The cutoff is not needed for the static theory. The binding condition is the same for any cutoff $\Lambda^2>q$. The bulk value $e_s$ changes only if $\Lambda^2<1-\sqrt{Ab/2}$, which is below one. The cutoff still matters for the phase and wave evolutions, where global uncut strong solutions remain open.

## The neutral-wave counterexample

$U=\sqrt3e^{ix}$ at $A=4$, $b=1/10$, offset $9/20$ remains a valid saddle. It has infinite norm in free space and concerns variations that change the norm. It refutes a general neutral stability claim. It does not conflict with results 1–11.

## The 1200 versus 2×600 example

The receipt for this example was not in PR 63, Mass 34, LHC 17 or CMS 22. It is rebuilt here with rational trial fields and ball arithmetic ([certificate](threshold_certificate.py), [data](trials.json)).

| Field | Norm | $F$ |
|---|---|---|
| Radial $T$ | 599.92982 | −142.93363 |
| Radial $V$ | 1200.21610 | −280.42997 |
| Two copies of $T$ plus dilute remainder | 1200.21610 | ≤ −285.9385 |

So $V$ is not a global minimizer. **This is a statement about one radial field.** A nonradial axisymmetric state of norm 1200 has $F/M\approx-0.2651$ numerically, better than both radial options (−0.234 and −0.238). The example therefore gives no evidence that unrestricted minimizers fragment.

Lowest values of $F/M$ found on finite grids ([receipt](numerical_receipt.txt)). Mass 600 is radial, the others axisymmetric with zero winding:

| Norm | 600 | 1200 | 2400 | 4800 | 12000 | 18000 |
|---|---|---|---|---|---|---|
| $F/M$ | −0.238 | −0.265 | −0.283 | −0.301 | −0.313 | −0.319 |

The sequence decreases, as expected when droplets merge. The search was limited, and the fields still have up to 1% of their peak amplitude at the box edge, so these are not rigorous bounds and do not prove monotonicity. Exploratory runs with larger edge amplitudes gave lower values at 2400–12000 and are excluded.

## Four different properties

| Property | Meaning | What is known |
|---|---|---|
| Localization | finite-norm stationary field | common |
| Local stability | positive second variation | finite-grid evidence for some rings (Mass 34) |
| Binding | $I(m)<-qm$ | exactly $m>m_*$ |
| Global minimality | $F=I(M)$ | exists on $(m_*,2m_*]$ and at arbitrarily large masses |

Fixing angular momentum does not help a ring globally. The infimum at fixed norm and fixed angular momentum equals $I(m)$, because a distant packet of vanishing norm can carry any angular momentum.
