# A6 theorem and obstruction inventory

## Strict binding update

Start with [the current conclusions and dependency ledger](STRICT_BINDING.md) and [the supplement](manuscript/A6_STRICT_BINDING.pdf) ([source](manuscript/A6_STRICT_BINDING.tex)). In the unrestricted complex three-dimensional problem the new paper argument gives strict splitting and attainment at **all** strictly bound masses, excludes the spectral edge for every optimizer and extends the charge theorem. It also gives the cutoff criterion for every radius, a separate global conservative model and a sharp test of LHC 17. The underlying physical response, coefficients, normalization and clock remain underdetermined. This update supersedes the narrower ranges recorded below.

## Status at 98c4aa6

This section supersedes the verdicts below where they differ. The older text is kept unchanged as a record.

| Question | Resolution | Where |
|---|---|---|
| Real-field density response in the April 2025 Lagrangian | Unconditionally derived | [History](HISTORICAL_DERIVATION.md) |
| Complex extension of that response | Underdetermined | [History](HISTORICAL_DERIVATION.md) |
| P09 response from symmetry and limits alone | Falsified | [Selection](SELECTION_AND_RECONCILIATION.md) |
| P09 response from three stated premises | Conditionally derived | [History](HISTORICAL_DERIVATION.md) |
| Uncut binding criterion, threshold bracket, decomposition of minimizing sequences | Unconditionally derived | [Existence](EXISTENCE_AND_BINDING.md) |
| Global minimizers in three dimensions | Unconditionally derived on $(m_*,2m_*]$ and at arbitrarily large masses | [Existence](EXISTENCE_AND_BINDING.md) |
| Exact onset at $A=4,b=0.1$ | Numerically supported (81.31), rigorous bracket 42–81.312 | [Existence](EXISTENCE_AND_BINDING.md) |
| Fragmentation at general mass | Underdetermined | [Open questions](OPEN_QUESTIONS.md) |
| Sign conditions on the coefficients | Unconditionally derived | [Coefficients](ADMISSIBLE_COEFFICIENTS.md) |
| Values of $A$, $b$ and the units | Underdetermined | [Coefficients](ADMISSIBLE_COEFFICIENTS.md) |
| Global descent flow | Unconditionally derived. The law is a postulate | [Dynamics](DYNAMICAL_COMPATIBILITY.md) |
| Unique conservative law | Falsified | [Dynamics](DYNAMICAL_COMPATIBILITY.md) |
| Exact $F$, positive energy and a canonical local causal field together | Mathematically obstructed | [Dynamics](DYNAMICAL_COMPATIBILITY.md) |
| Exact $F$ from a positive Lorentz-invariant theory | Mathematically obstructed | [Dynamics](DYNAMICAL_COMPATIBILITY.md) |

"Derived" means a written proof in [the manuscript](manuscript/A6_ADMISSIBLE_THEORY.pdf) ([source](manuscript/A6_ADMISSIBLE_THEORY.tex)), submitted for review. [A6Foundation.lean](A6Foundation.lean) formalizes the scalar and order-theoretic steps only. [Handoffs](HANDOFFS.md) covers Mass 34, LHC 17 and CMS 22.

Mass 34 reconciliation: two of its finite-grid stable rings, read as neutral states, have offsets below the value at which the energy is nonnegative for every field. Their own energies are positive.

### Corrections after 98c4aa6

| Earlier statement | Correction | Places corrected |
|---|---|---|
| Both added complex-response terms change the energy of a plane wave | Only the current term does. The phase-Laplacian term vanishes on every plane wave | [History](HISTORICAL_DERIVATION.md), [manuscript](manuscript/A6_ADMISSIBLE_THEORY.tex) §2, [open questions](OPEN_QUESTIONS.md), [checks](foundation_checks.py) and [receipt](foundation_receipt.txt) |
| $h\ge-e_s$ is a condition for one neutral state to have nonnegative energy | It is the condition for the energy to be nonnegative for all admissible fields | [Handoffs](HANDOFFS.md), [coefficients](ADMISSIBLE_COEFFICIENTS.md), [dynamics](DYNAMICAL_COMPATIBILITY.md), [manuscript](manuscript/A6_ADMISSIBLE_THEORY.tex) §§7–9, this file |

Non-uniqueness of the complex response, the S004 obstruction and the strict binding proof do not depend on either statement and are unchanged. [Regression tests](test_corrections.py) cover both corrections.

Gate changes: G3 now covers every mass in $(m_*,2m_*]$ and gives a finite decomposition above that. G4 is closed for the descent law and open for the phase and wave laws. G8 stays open, because no principle selects $A$, $b$, the complex extension or the clock.

```
python foundation_checks.py        # symbolic and numerical checks
python threshold_certificate.py    # interval certificates (python-flint)
python -m unittest test_corrections # the two corrections above
python numerical_support.py        # radial numerics
```

[Receipt for the first two](foundation_receipt.txt), [numerical receipt](numerical_receipt.txt).

## Earlier record

**C. NOT CLOSED** for the foundational route. There is a consistent restricted construction with an explicit temporal choice and Fourier cutoff. The early principles leave the constitutive law undetermined. The uncut high-regularity argument below leaves global continuation, physical selection of a clock and the stability of individual winding states unresolved.

## Continuum follow-up

* [Three-dimensional thresholds and compact charge intervals](THREE_DIMENSIONAL_BINDING.md) proves a positive finite onset for strict mass binding and one for strict charged binding in the stated regime. Every first charge-ratio crossing has a neighborhood of compact attainment. The profiles rotate globally.
* [Continuation and global limits](GLOBAL_LIMITS.md) lowers the sufficient speed requirement to an integrable spatial supremum. Exact carriers exclude uniform control of the older integral on torus energy balls. The global projected limits have a specified feedback defect and agree with strong solutions during their existence.
* [Transfer, source review and Lean targets 12–17](CONTINUUM_TRANSFER.md) gives a whole-space convergence criterion and applies a necessary frequency bound to the LHC offsets. [Verification](continuum_receipt.txt) records the checks. Previous reviews describe the earlier state of the argument. No sealed records changed.

## Reconciliation review

PROVED denotes an analytical argument in this branch. See the [internal referee reconstruction](REFEREE_REVIEW.md) and [local checks](referee_receipt.txt). Six scalar identities were checked in Lean. External review and analytical formalization remain outstanding. For G2 and G6 the question is whether the common premises logically force a unique choice. G4 asks for a general uncut energy-space theory.

| Gate | Verdict | Precise scope |
|---|---|---|
| G1 Static foundational derivation | PROVED | P09 Definitions 3.1, 3.2 and 4.1 imply static A6 exactly. The earlier principles alone do not. |
| G2 Constitutive-law uniqueness | REFUTED | [Response counterfamilies](SELECTION_AND_RECONCILIATION.md) preserve the stated shared constraints. The affine inverse premise suffices. |
| G3 Localized minimizer existence | PROVED | [Compactness review](COMPACTNESS_REVIEW.md) covers open intervals around first crossings in d = 1–3, plus sufficiently small masses in d = 1, 2. In 3D strict binding begins above a positive finite threshold. At and below the explicit sufficient lower bound there is no minimizer. Compact attainment for every mass above it remains open. |
| G4 Unrestricted continuum well-posedness | OPEN | [Continuum review](CONTINUUM_REVIEW.md) gives local high-regularity existence, uniqueness, continuous dependence, conservation and a continuation criterion for each clock. The global limits may carry a defect. The defect vanishes during strong comparison under the weighted energy inequality. The weaker continuation criterion is proved. Its unconditional time-integrability estimate and local energy-space well-posedness remain open. |
| G5 Nonlinear stability | CONDITIONAL | Global cutoff set stability. Uncut phase and small-charge wave estimates hold throughout the high-regularity lifespan. With a strict energy margin, wave set control includes small charges in d = 1, 2 and open charge intervals in d = 3. All-time control holds for the generalized limits. Global strong stability in a neighborhood remains conditional. General neutral stability is refuted by the radial saddle below. |
| G6 Temporal-law selection | NOT IDENTIFIABLE | Static data admit inequivalent clocks. Exact quadratic wave matching fixes order in the restricted pair. Literal P02 density transport fails for generic data of both. |
| G7 Physical winding-state correspondence | NOT IDENTIFIABLE | [Cross-repository ledger](SELECTION_AND_RECONCILIATION.md) separates box spectra, fixed charge and free-space infima. A sufficient transfer theorem now specifies the missing hypotheses. No measured mass map is obtained. |
| G8 Full foundational closure | OPEN | Independent constitutive and temporal inputs, global estimates and a physical correspondence remain outstanding. |

[Formalization targets](FORMALIZATION_TARGETS.md) separate algebra from compactness, trace and flow obligations. Run `python review_checks.py` as well as the original checks below. The new script independently checks nine symbolic identities and the projected directional derivative, Hessian symmetry and differentiated energy work on 64, 128 and 256 sites. Tested with Python 3.12.16, SymPy 1.14.0 and NumPy 2.3.5. These finite tests do not certify PDE arguments.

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
