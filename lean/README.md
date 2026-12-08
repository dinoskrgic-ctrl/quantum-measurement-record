# Lean 4 check of the record paper's exact algebra

Built 2026-12-08 with Lean v4.37.0-rc2 and Mathlib commit 9f5e3ee2890d150b4b0cd169c90365256c03287b (pinned in lake-manifest.json).
Both files compile with no `sorry`; `#print axioms` reports only propext, Classical.choice, Quot.sound.

## What is proved
- **Symmetry.lean, `record_flip` (Theorem 2).** Let W be unitary, Θ(A) = W Ā W†. If every step's unitary U is Θ-even,
  every measured observable B is Θ-odd, and the initial state ρ is Hermitian and Θ-invariant, then the probability of a
  record s (Born rule, two-outcome projectors (1±B)/2, any number of steps) equals that of the flipped record −s.
- **Symmetry.lean, `sign_rule`.** (2k)(2k−1)/2 mod 2 = k mod 2: the counting behind "q-fermion generators with q ≡ 2 mod 4 are Θ-odd".
- **Design.lean, `variance_typical` (Theorem 1, algebraic part).** Tr[(B⊗B)(1+S)] = (Tr B)² + Tr B², hence
  for traceless B with B² = 1 the bias variance is 1/(d+1).

## What is NOT proved here
- That a unitary 2-design has second moment (1+S)/(d(d+1)) (standard input, taken as given).
- That fermionic parity-type operators satisfy th W B = −B for the specific W of Appendix A (only the sign counting is checked).
- The Beta law and its entropy formula (needs Beta/digamma integrals not available in Mathlib in usable form).
- Anything numerical or about hardware.

## Build
    lake update   # or keep the manifest
    lake build Mathlib.LinearAlgebra.Matrix.Hermitian Mathlib.LinearAlgebra.Matrix.Kronecker Mathlib.LinearAlgebra.Matrix.Trace
    lake env lean RecordProofs/Symmetry.lean
    lake env lean RecordProofs/Design.lean
(`lake exe cache get` is much faster if the Mathlib cache is reachable.)
