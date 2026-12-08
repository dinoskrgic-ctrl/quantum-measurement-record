/-
Theorem 1 of the paper, algebraic core. For a unitary 2-design on a space of dimension d, the average of (ψψ†)⊗(ψψ†)
is the normalized projector onto the symmetric subspace, (1 + S)/(d(d+1)), with S the swap. Taking that standard fact
as input, the variance of the bias x = ⟨ψ|B|ψ⟩ is  Tr[(B⊗B)(1+S)]/(d(d+1)) = ((Tr B)² + Tr B²)/(d(d+1)),
which is 1/(d+1) when B is traceless with B² = 1. We prove the trace identity and the final value.
-/
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Basic.Complex.Basic

set_option linter.unusedSectionVars false

open Matrix Kronecker

namespace Record

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- the swap operator on n × n -/
def swap : Matrix (n × n) (n × n) ℂ := fun p q => if p.1 = q.2 ∧ p.2 = q.1 then 1 else 0

lemma trace_kron_mul_swap (B : Matrix n n ℂ) : trace ((B ⊗ₖ B) * swap) = trace (B * B) := by
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.kroneckerMap_apply, swap,
    Fintype.sum_prod_type, mul_ite, mul_one, mul_zero, ite_and]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_eq_single j]
  · rw [Finset.sum_eq_single i]
    · simp
    · intro b _ hb; simp [hb]
    · simp
  · intro b _ hb
    refine Finset.sum_eq_zero fun l _ => ?_
    simp [hb]
  · simp

/-- the second moment of the bias for a 2-design: ((Tr B)² + Tr B²)/(d(d+1)) -/
lemma design_second_moment (B : Matrix n n ℂ) :
    trace ((B ⊗ₖ B) * (1 + swap)) = trace B * trace B + trace (B * B) := by
  rw [Matrix.mul_add, Matrix.mul_one, trace_add, trace_kronecker, trace_kron_mul_swap]

/-- **Theorem 1 (algebraic part).** If B is traceless and B² = 1 on a space of dimension d, then
Tr[(B⊗B)(1+S)]/(d(d+1)) = 1/(d+1). -/
theorem variance_typical (B : Matrix n n ℂ) (h0 : trace B = 0) (h1 : B * B = 1) (hd : 0 < Fintype.card n) :
    trace ((B ⊗ₖ B) * (1 + swap)) / ((Fintype.card n : ℂ) * (Fintype.card n + 1)) =
      1 / ((Fintype.card n : ℂ) + 1) := by
  rw [design_second_moment, h0, h1, trace_one]
  have hd' : (Fintype.card n : ℂ) ≠ 0 := by exact_mod_cast hd.ne'
  have hd'' : (Fintype.card n : ℂ) + 1 ≠ 0 := by exact_mod_cast Nat.succ_ne_zero (Fintype.card n)
  rw [mul_zero, zero_add, div_mul_cancel_left₀ hd', one_div]

#print axioms variance_typical

end Record
