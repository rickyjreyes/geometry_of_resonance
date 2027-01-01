# Frozen D4 whole-space publication crosswalk
Documentation audit, 2026-12-31. Existing sources only; no theorem, data, or model changes.

The local [strict-binding decision](D4_STRICT_BINDING_DECISION.md) is an affirmative result for every interior mass split in the **full complex H²(R²)** admissible class at the frozen D4 coefficients. D4 is a label for the frozen calculation; neither spatial dimension four nor an enforced D4 symmetry restriction is asserted by the whole-space result.

Public repository revisions:
- geometry_of_resonance: `680248375e75d3bd53ec96efdbb970b164a43b60`
- math: `9a19e89c11a066ef94dc5824443ebb735413174b`

The corresponding [existing Lean specialization](https://github.com/rickyjreyes/math/blob/9a19e89c11a066ef94dc5824443ebb735413174b/lean/MathProofs/D4FrozenWholeSpace.lean) uses k = 1, β = γ = 4608178181141995/2^50 and m = 1432536998431173/2^49. It includes `ReyesMath.D4Frozen.d4_mass_lt_mB`, `d4_strict_binding`, and `d4_frozen_main`. The last instantiates the previously established `OrbitalStability.main` with these exact values: negative constrained infimum, strict binding, minimizers and compactness modulo translations, global flow and conservation, and orbital stability. The [main math Lean workflow](https://github.com/rickyjreyes/math/actions/runs/53059761202) reports success. No independent fresh build is claimed here.

The analytic paper family already has stand-alone LaTeX/PDF manuscripts in math:
- [Negative constrained energy](https://github.com/rickyjreyes/math/tree/9a19e89c11a066ef94dc5824443ebb735413174b/papers/negative-constrained-energy-cubic-quintic)
- [Strict subadditivity](https://github.com/rickyjreyes/math/tree/9a19e89c11a066ef94dc5824443ebb735413174b/papers/strict-subadditivity-fourth-order-cubic-quintic)
- [Whole-space minimizers](https://github.com/rickyjreyes/math/tree/9a19e89c11a066ef94dc5824443ebb735413174b/papers/whole-space-fourth-order-cubic-quintic-minimizers)
- [Orbital stability](https://github.com/rickyjreyes/math/tree/9a19e89c11a066ef94dc5824443ebb735413174b/papers/orbital-stability-fourth-order-cubic-quintic), already [aiXiv:2612.13233](https://aixiv.online/abs/2612.13233).

**Decision:** Retain this exact crosswalk; do not create a duplicate D4 paper. The frozen parameter specialization is a companion application of the existing proof chain, not a new Allen–Cahn stable-solution classification or a new proof of symmetry. The existing local audit remains authoritative for the historical parameter conventions and proof dependencies. OpenAI ChatGPT assisted in preparing this cross-reference from the existing records.
