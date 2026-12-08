/-
Theorem 2 of "Free and chaotic dynamics in the measurement record of a quantum processor":
outcome-reversal symmetry of measurement records.

Setting. Operators are complex `n × n` matrices. The antiunitary is Θ = W K, with K complex conjugation in the
computational basis and W unitary; conjugation by Θ acts on a matrix A as  θ A = W * conj(A) * Wᴴ.
A record is a list of outcomes (Bool: true = +1). Step t applies U_t and then the projector
P_t(s) = (1 + s B_t)/2. We prove: if θ U_t = U_t, θ B_t = -B_t for every step and θ ρ₀ = ρ₀ with ρ₀ Hermitian, then the
probability Tr[K_s ρ₀ K_sᴴ] of every record equals that of the flipped record.
-/
import Mathlib.LinearAlgebra.Matrix.Hermitian
import Mathlib.Basic.Complex.Basic

set_option linter.unusedSectionVars false

open Matrix

namespace Record

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- entrywise complex conjugation (the matrix of K A K) -/
def cj (A : Matrix n n ℂ) : Matrix n n ℂ := A.map (starRingEnd ℂ)

/-- conjugation by the antiunitary Θ = W K -/
def th (W A : Matrix n n ℂ) : Matrix n n ℂ := W * cj A * Wᴴ

lemma cj_mul (A B : Matrix n n ℂ) : cj (A * B) = cj A * cj B := by
  simp [cj, Matrix.map_mul]

lemma cj_one : cj (1 : Matrix n n ℂ) = 1 := by
  simp [cj]

lemma cj_add (A B : Matrix n n ℂ) : cj (A + B) = cj A + cj B := by
  ext i j; simp [cj]

lemma cj_neg (A : Matrix n n ℂ) : cj (-A) = - cj A := by
  ext i j; simp [cj]

lemma cj_smul_real (r : ℝ) (A : Matrix n n ℂ) : cj ((r : ℂ) • A) = (r : ℂ) • cj A := by
  ext i j; simp [cj]

lemma cj_conjTranspose (A : Matrix n n ℂ) : cj Aᴴ = (cj A)ᴴ := by
  ext i j; simp [cj, conjTranspose_apply]

lemma trace_cj (A : Matrix n n ℂ) : trace (cj A) = starRingEnd ℂ (trace A) := by
  simp [cj, trace, Matrix.diag, map_sum]

variable (W : Matrix n n ℂ)

/-- θ is multiplicative when W is unitary -/
lemma th_mul (hW : Wᴴ * W = 1) (A B : Matrix n n ℂ) : th W (A * B) = th W A * th W B := by
  unfold th
  rw [cj_mul]
  calc W * (cj A * cj B) * Wᴴ = W * cj A * (Wᴴ * W) * cj B * Wᴴ := by
        rw [hW]; simp [Matrix.mul_assoc]
    _ = W * cj A * Wᴴ * (W * cj B * Wᴴ) := by simp [Matrix.mul_assoc]

lemma th_one (hW' : W * Wᴴ = 1) : th W 1 = 1 := by
  simp [th, cj_one, hW']

lemma th_conjTranspose (A : Matrix n n ℂ) : th W Aᴴ = (th W A)ᴴ := by
  simp [th, cj_conjTranspose, conjTranspose_mul, Matrix.mul_assoc]

lemma trace_th (hW : Wᴴ * W = 1) (A : Matrix n n ℂ) : trace (th W A) = starRingEnd ℂ (trace A) := by
  unfold th
  rw [Matrix.mul_assoc, trace_mul_comm, Matrix.mul_assoc, hW, Matrix.mul_one, trace_cj]

/-- the projector (1 + s B)/2 -/
noncomputable def proj (B : Matrix n n ℂ) (s : Bool) : Matrix n n ℂ :=
  ((1 / 2 : ℝ) : ℂ) • (1 + (if s then B else -B))

lemma th_proj (hW' : W * Wᴴ = 1) (B : Matrix n n ℂ) (hB : th W B = -B) (s : Bool) :
    th W (proj B s) = proj B (!s) := by
  have hadd : ∀ X Y : Matrix n n ℂ, th W (X + Y) = th W X + th W Y := by
    intro X Y; simp [th, cj_add, Matrix.mul_add, Matrix.add_mul]
  have hneg : ∀ X : Matrix n n ℂ, th W (-X) = - th W X := by
    intro X; simp [th, cj_neg]
  have hsm : ∀ X : Matrix n n ℂ, th W (((1 / 2 : ℝ) : ℂ) • X) = ((1 / 2 : ℝ) : ℂ) • th W X := by
    intro X; simp only [th, cj_smul_real, Matrix.mul_smul, Matrix.smul_mul]
  cases s <;> simp only [proj, hsm, hadd, th_one W hW', hneg, hB, ite_true, ite_false,
    Bool.not_true, Bool.not_false, Bool.false_eq_true, neg_neg]

/-- one step of the protocol: the unitary and the measured observable -/
structure Step (n : Type*) [Fintype n] where
  U : Matrix n n ℂ
  B : Matrix n n ℂ

/-- Kraus operator of a record: K_s = P_T U_T ⋯ P_1 U_1 (the list is in time order) -/
noncomputable def kraus : List (Step n) → List Bool → Matrix n n ℂ
  | st :: sts, s :: ss => kraus sts ss * (proj st.B s * st.U)
  | _, _ => 1

/-- Born probability (before taking the real part) -/
noncomputable def prob (steps : List (Step n)) (ρ : Matrix n n ℂ) (s : List Bool) : ℂ :=
  trace (kraus steps s * ρ * (kraus steps s)ᴴ)

lemma th_kraus (hW : Wᴴ * W = 1) (hW' : W * Wᴴ = 1) :
    ∀ (steps : List (Step n)), (∀ st ∈ steps, th W st.U = st.U ∧ th W st.B = -st.B) →
    ∀ s : List Bool, th W (kraus steps s) = kraus steps (s.map (!·))
  | [], _, s => by cases s <;> simp [kraus, th_one W hW']
  | st :: sts, h, [] => by simp [kraus, th_one W hW']
  | st :: sts, h, b :: bs => by
      have h1 := h st (List.mem_cons_self ..)
      have ih := th_kraus hW hW' sts (fun x hx => h x (List.mem_cons_of_mem _ hx)) bs
      simp only [kraus, List.map_cons, th_mul W hW, ih, th_proj W hW' st.B h1.2 b, h1.1]

/-- **Theorem 2 (outcome-reversal symmetry).** -/
theorem record_flip (hW : Wᴴ * W = 1) (hW' : W * Wᴴ = 1)
    (steps : List (Step n)) (hsteps : ∀ st ∈ steps, th W st.U = st.U ∧ th W st.B = -st.B)
    (ρ : Matrix n n ℂ) (hρ : ρ.IsHermitian) (hinv : th W ρ = ρ) (s : List Bool) :
    prob steps ρ (s.map (!·)) = prob steps ρ s := by
  unfold prob
  rw [← th_kraus W hW hW' steps hsteps s, ← hinv, ← th_conjTranspose, ← th_mul W hW, ← th_mul W hW,
    trace_th W hW]
  -- the trace of K ρ Kᴴ is real because the matrix is Hermitian
  have hH : (kraus steps s * ρ * (kraus steps s)ᴴ).IsHermitian := by
    unfold Matrix.IsHermitian
    rw [conjTranspose_mul, conjTranspose_mul, conjTranspose_conjTranspose, hρ.eq, Matrix.mul_assoc]
  rw [hinv]
  have := trace_conjTranspose (kraus steps s * ρ * (kraus steps s)ᴴ)
  rw [hH.eq] at this
  exact this.symm

/-- Sign rule: Θ conjugates scalars, so the phase i^k of a Hermitian product of Majoranas acquires (-1)^k. -/
lemma conj_I_pow (k : ℕ) : starRingEnd ℂ (Complex.I ^ k) = (-1) ^ k * Complex.I ^ k := by
  rw [map_pow, Complex.conj_I, neg_pow]

/-- For even q, q(q-1)/2 is odd exactly when q ≡ 2 (mod 4): q-body terms with q ≡ 2 mod 4 are Θ-odd. -/
lemma sign_rule (k : ℕ) : (2 * k) * (2 * k - 1) / 2 % 2 = k % 2 := by
  rw [Nat.mul_assoc, Nat.mul_div_cancel_left _ (by norm_num : 0 < 2)]
  rcases k with _ | j
  · simp
  · have h : 2 * (j + 1) - 1 = 2 * j + 1 := by omega
    have h2 : (2 * j + 1) % 2 = 1 := by omega
    rw [h, Nat.mul_mod, h2, Nat.mul_one, Nat.mod_mod]

end Record
