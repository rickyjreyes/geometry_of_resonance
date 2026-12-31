# From the April 2025 manuscript to A6

This corrects the earlier chronology on one point: A6's reciprocal density weight did not first appear in P09. It is already in the April 2025 manuscript, for real fields. Proofs are in [the manuscript](manuscript/A6_ADMISSIBLE_THEORY.tex), §2. The algebra is checked by [foundation_checks.py](foundation_checks.py).

## Sources

| Version | Where | Pages | SHA-256 |
|---|---|---|---|
| April 2025 | `The_Geometry_Of_Resonance.pdf` at commit `2551290` (23 April 2025, 02:37 −0700; PDF created 23 April 05:40 UTC, which is the evening of 22 April in California) | 76 | `112d1c00…fae0` |
| May 2025 | commit `2aef070` | 166 | `1d56d53b…eb37` |
| November 2025 | `Papers/The_Geometry_Of_Resonance.pdf` at commit `d707295` | 313 | `a5f43437…668c` |

Full hashes are in [sources.sha256](sources.sha256). Equation numbers changed between versions, so (88) and (99) below always mean the April file.

## What the April equations say

**Eq. (88)** is $[\partial_t^2-c^2\nabla^2+m^2+\alpha W_\psi]\psi=0$ with $W_\psi=-\nabla^2\psi/\psi$. The product $\alpha W_\psi\psi$ equals $-\alpha\nabla^2\psi$, so the equation is linear. It shifts the squared wave speed to $c^2+\alpha$ and contains no density response.

**Eq. (99)** is $\mathcal L=\tfrac12\partial_\mu\psi\partial^\mu\psi-\tfrac12m^2\psi^2-\tfrac\lambda4\psi^4+\alpha(\nabla^2\psi)^2/(\psi^2+\varepsilon)$. With $D=\psi^2+\varepsilon$ its field equation is

$$
\Box\psi+m^2\psi+\lambda\psi^3=\alpha\Big[\frac{2\Delta^2\psi}{D}-\frac{6\psi(\Delta\psi)^2}{D^2}-\frac{8\psi\nabla\psi\cdot\nabla\Delta\psi}{D^2}-\frac{4|\nabla\psi|^2\Delta\psi}{D^2}+\frac{16\psi^2|\nabla\psi|^2\Delta\psi}{D^3}\Big].
$$

The printed (103) has −4 where −6 belongs and omits the last three terms. The printed (101) also lacks a factor of $\psi$ in its curvature term.

## Term by term

| A6 / P09 ingredient | April 2025 status | Classification |
|---|---|---|
| $\lvert\Delta\psi\rvert^2/(\lvert\psi\rvert^2+\delta^2)$ on real fields | Present in (99), $\delta^2=\varepsilon$ | Unconditionally derived |
| Quartic term | Present, $\beta_F=\lambda/2$ | Unconditionally derived |
| Sign $\kappa_r>0$ in the energy | (99) gives $\kappa_r=-\alpha$. The April sign $\alpha>0$ makes the static energy unbounded below | Later assumption |
| Bare stiffness $a_4>0$ | Absent, $a_4=0$ | Later assumption (P02 matching) |
| Negative gradient term $a_2>0$ | Opposite sign, $a_2=-\tfrac12$ | Later assumption (P02, September 2025) |
| Complex field | Absent. (99) is for real $\psi$ | Later assumption |
| Fixed norm | Absent | Later assumption (P09) |

With $a_4=0$ and $\alpha<0$ the quadratic symbol increases with $k$, so no wavelength is selected. The binding mechanism does not follow from (99).

## Complex extensions are not unique

For real fields, $\operatorname{Im}\bar u\nabla u$ and $\operatorname{Im}\bar u\Delta u$ vanish. Any $f_1(\rho)|\operatorname{Im}\bar u\nabla u|^2+f_2(\rho)(\operatorname{Im}\bar u\Delta u)^2$ can be added without changing (99), and it changes carriers, currents and winding states. Data on real fields cannot settle $f_1,f_2$.

## Does a principle select the P09 response?

* **Conditionally derived.** Assume curvature energy $\propto W^2$, additive regularization of $\psi^2$, and replacement of squares by squared moduli. Then the P09 weight follows. The first two are in (99). The third is a convention.
* **Underdetermined** without those choices. The April file also regularizes by $\psi+\varepsilon e^{-\alpha\psi^2}$, Eqs. (11) and (104). That choice leads to the S004 weight $\rho/(\rho+\varepsilon^2e^{-2\alpha\rho})^2$, not to P09.
* **Falsified** as a consequence of symmetry, scale and limiting values alone, by the [earlier counterfamilies](SELECTION_AND_RECONCILIATION.md).
* The condition "$(c-1)^{-1}$ is affine in density" characterizes the response exactly (proved in Lean). No independent physical reason for it was found.

## Relation to S004

S004 comes from the second regularization, with spacetime rather than spatial derivatives. Its acceleration terms cause the obstruction proved in [PR 61](https://github.com/rickyjreyes/geometry_of_resonance/pull/61). The two theories share an ancestor and are not equivalent. S004_SCOPED_NO_GO_PROVED is unchanged.
