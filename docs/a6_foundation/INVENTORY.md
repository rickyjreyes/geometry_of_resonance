# A6 theorem and obstruction inventory

**C. NOT CLOSED** for the foundational route. There is a consistent restricted construction with an explicit temporal choice and Fourier cutoff. The early principles leave the constitutive law undetermined. The full uncut dynamics, selection of time law and physical stability of the reported winding states remain separate questions.

| Statement | Evidence and scope |
|---|---|
| P09 fixed-norm functional equals static A6 | [Derivation](A6_FOUNDATIONAL_DERIVATION.md), [ledger](FOUNDATIONAL_COEFFICIENT_LEDGER.md) and [chronology](WCT_ACTION_CHRONOLOGY.md). Reciprocal feedback is a postulate. |
| S004_SCOPED_NO_GO_PROVED | [Comparison](S004_A6_RELATIONSHIP.md). Phase XXXIII retained. No full local variational equivalence under the stated transformations. |
| Finite wavelength and a sharp condition for beating dilution at some norm | [Square decomposition and trial sequence](A6_CONSISTENCY_AND_STABILITY.md). The minimizing Fourier shell leaves shape and winding unspecified. |
| Localized minimizers and nonlinear set stability | First-crossing proof in the same file. Stability requires a conserving flow, established here with a cutoff for first-order time. |
| Neutral wave stability | Radial obstruction below. The sign for the individual Mass profiles requires their fields and compatible temporal coefficients. |
| Ring spectra | The neutral thin-ring wave approximation gives a transverse ratio $\sqrt6$ shared by other tension-free rings and an in-plane ratio $4\sqrt{(4+g)/(9+g)}$ conditional on the inertia convention and mode labels 3 and 2. The time law and transverse profile matter. |
| Scale and winding | If circumference is $2\pi R$ and phase advances $2\pi n$, mean phase gradient is $n/R$. Holding it fixed requires $R\propto n$. Curvature corrections and mode changes break exact replication. Under fixed-shape dilation the separate triad operator scales as length$^{-2}$ while A6 contains mixed orders. |
| Log recurrence | A common phase of a cosine in log coordinates requires $k\ln R_{\rm ratio}=2\pi j$. This identity selects neither the observable nor the integer. Neither a universal frequency nor a collider assignment follows. Retain the adverse CMS and LHCb assignment tests. |
| Geometric mass | A bending contribution needs a profile, subtraction prescription and units. The two reported energy orderings disagree. No observed mass is inferred. |

## A counterexample for the wave completion

On the period $2\pi$ torus with normalized integration take $U=\sqrt3 e^{ix}$, $A=4$, $b=1/10$, $m_2=9/20$. Then $m_2>-\min e$ and
$G(U)/U=1+4/16-2+3/10=-9/20$.
Thus the neutral wave is stationary with a positive energy margin. Nevertheless $H(\sqrt t U)''|_{t=1}=9/10-72/64=-9/40$. The real subspace $u=z(t)U$ is invariant. Its kinetic energy is $3\dot z^2$, its potential has second derivative $-9/10$ at one, and $\ddot{\delta z}=(3/20)\delta z$ at linear order. The equilibrium is a saddle even in this exact subspace. The example also works with a projector retaining the carrier. It makes no claim about a specific ring.

## Reproduction

From this directory run `python verify.py` with NumPy and SymPy. Compare [the transcript](verification.txt) using the tolerances in [the script](verify.py). The script checks eight algebraic residuals, the real directional derivative on three periodic grids, phase invariance, a deliberately omitted feedback derivative and the neutral example. Grid refinement checks the implementation on smooth periodic inputs. It does not verify compactness, rerun the Mass survey or certify the continuum flow.

## Lean obligations, pending

These are proposed theorem statements. No new Lean theorem or axiom is claimed.

1. For real $A,b>0$, $r\ge0$, prove $e(r)-e(0)=r[b/2-A/((1+A)(1+A+r))]$. Prove strict positivity for $r>0$ at and above threshold, and exhibit a positive witness below it.
2. For continuous $J$ on $[0,M]$, $J(0)>h>J(M)$, define $m$ as the least point of the closed sublevel. Prove $m>0$, $J(m)=h$, and $tJ(t)+(m-t)J(m-t)>mJ(m)$ for $0<t<m$.
3. For $c>0$ and complex $z,u$, prove $c|z+u/c|^2=c|z|^2+2\Re(\bar u z)+|u|^2/c$. Supply the integrated Sobolev identity separately by density.
4. Formalize compactness modulo translations and conservation as explicit hypotheses for the minimizing-set stability implication. Discharge those hypotheses separately before specializing to a PDE.
5. Prove the rational radial example and the two-dimensional unstable eigenpair. Keep these declarations independent of the existing S004 namespace and audit dependencies before claiming formal closure.
