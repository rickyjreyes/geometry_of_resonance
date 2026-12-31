# Unresolved questions

> [Later supplement](STRICT_BINDING.md) gives a proof excluding the edge for constrained minimizers and fragmentation at all strictly bound masses. It gives a global conservative law with a different inertia. The exact benchmark onset, monotonicity of the ratio, unrestricted shape and global regularity for the original time laws remain open. The list below is the historical record at 98c4aa6.

| Question | What is known | What would settle it |
|---|---|---|
| Is $m_*=4/(\sqrt q\gamma)$ at moderate $A$? | Bracket 42–81.312 at $A=4,b=0.1$. Radial numerics give 81.31. False for large $A$ | A stability version of the sphere extension inequality, controlling the cubic cross term |
| Where does the onset change type? | Continuous numerically at $A=4$; finite amplitude proved at $A=300,b=10^{-4}$ | A certified trial or lower bound between them |
| Is $J$ decreasing for all $m>m_*$? | True at unboundedly many record masses. Implied by $\tfrac b2\int\rho^2<A\int\rho\lvert\Delta U\rvert^2/(1+\rho)^2$ at minimizers | A proof of that inequality, or a counterexample |
| Can a minimizer have $\nu=-q$? | Not on a flat piece | Extend the decay argument to one constrained direction |
| Uniqueness, symmetry and shape of minimizers | Nothing proved. Low-energy numerical states are not radial | — |
| Lifetime of metastable rings | No barrier computed | Mountain-pass estimate or path calculation |
| Global strong solutions of the phase and wave laws | Local, with continuation criteria | Energy-space theory for the density-weighted fourth-order term |
| Values of $A$, $b$, units, inertia, offset | Open region only | An independent physical premise |
| Selection of the complex extension | Infinite family | A premise that fixes both the current term and the phase-Laplacian term. Real fields and plane waves together do not fix the second |
| Formal proof of the extension estimate, compactness, flat-piece theorem and flows | Paper proofs only | Lean formalization and external review |

## Items named in the brief but absent from the branch

* the bracket 16.26–81.32 (only a nonsharp constant was present; both ends are now derived);
* the mass-1200 against two mass-600 receipt (rebuilt);
* a Lean formalization of the first-crossing proof (its scalar and order-theoretic core is now done);
* the global dissipative evolution result (now proved);
* a conservative action with a nonlocal kinetic term (now constructed and limited).

If separate receipts for these exist elsewhere, they should be compared with this branch.
