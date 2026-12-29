import Packing.Attention
import Packing.Loss

/-!
One flattened batch plus a compact observation of the causal support
and the targets supplied to loss. Fields already have their singleton
batch dimension removed by the JSON adapter.
-/

namespace Packing

structure Trace where
  inputIds : List Nat
  labels : List Int
  positionIds : List Nat
  seqIdx : List Nat
  cuQ : List Nat
  cuK : List Nat
  maxQ : Nat
  maxK : Nat
  causal : Bool
  firstKey : List Nat
  shiftedLabels : List Int
  deriving DecidableEq, Repr

def maxI32 : Nat := 2147483647
def maxI64 : Nat := 9223372036854775807

structure Admissible (rows : Samples) : Prop where
  nonempty : rows ≠ []
  positive : ∀ row ∈ rows, 0 < row.length
  size : (lengths rows).sum ≤ maxI32
  ids : ∀ row ∈ rows, ∀ id ∈ row, id ≤ maxI64

def validInput (rows : Samples) : Bool :=
  !rows.isEmpty &&
  rows.all (fun row => decide (0 < row.length)) &&
  decide ((lengths rows).sum ≤ maxI32) &&
  rows.all (fun row => row.all (fun id => decide (id ≤ maxI64)))

def plan (rows : Samples) : Trace :=
  let ns := lengths rows
  let cuts := cu ns
  let pos := positions ns
  let ys := labels rows
  let longest := ns.max?.getD 0
  ⟨rows.flatten, ys, pos, owners ns, cuts, cuts, longest, longest, true, starts pos, shift ys⟩

/-- Acceptance is exact agreement with the canonical packing of separate source
rows. In particular, a self-consistent but merged partition cannot pass. -/
def check (rows : Samples) (t : Trace) : Bool := validInput rows && decide (t = plan rows)

variable {rows : Samples} {t : Trace}

theorem validInput_iff : validInput rows = true ↔ Admissible rows := by
  simp only [validInput, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
    List.all_eq_true, decide_eq_true_eq]
  exact ⟨fun ⟨⟨⟨h, p⟩, s⟩, i⟩ => ⟨h, p, s, i⟩,
    fun h => ⟨⟨⟨h.nonempty, h.positive⟩, h.size⟩, h.ids⟩⟩

theorem check_iff : check rows t = true ↔ Admissible rows ∧ t = plan rows := by
  simp only [check, Bool.and_eq_true, validInput_iff, decide_eq_true_eq]

theorem Admissible.lengths_pos (h : Admissible rows) :
    ∀ n ∈ lengths rows, 0 < n := by
  intro n hn
  obtain ⟨xs, hxs, rfl⟩ := List.mem_map.mp hn
  exact h.positive xs hxs

theorem checked_cuts (h : check rows t = true) :
    t.cuQ = t.cuK ∧ t.cuQ.length = rows.length + 1 ∧
    t.cuQ[0]? = some 0 ∧ t.cuQ[rows.length]? = some t.inputIds.length ∧
    t.cuQ.Pairwise (· < ·) ∧ (∀ c ∈ t.cuQ, c ≤ maxI32) := by
  obtain ⟨ok, rfl⟩ := check_iff.mp h
  have endEq := cu_last (ns := lengths rows)
  rw [show (lengths rows).length = rows.length by simp [lengths]] at endEq
  refine ⟨rfl, by simp [plan, lengths], cu_first, ?_, cu_strict ok.lengths_pos, ?_⟩
  · rw [show (plan rows).inputIds = rows.flatten by rfl, List.length_flatten]
    exact endEq
  · intro c hc
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hc
    change (cu (lengths rows))[i]? = some c at hi
    have bound := (List.getElem?_eq_some_iff.mp hi).choose
    rw [cu_length] at bound
    have le := Nat.le_of_lt_succ bound
    have eq := Option.some.inj (hi.symm.trans (cu_get le))
    have mono := base_mono (ns := lengths rows) le
    rw [eq]
    exact Nat.le_trans mono (by simpa [base] using ok.size)

/-- The recorded maximum is attained, including for a one-row batch. -/
theorem checked_maximum (h : check rows t = true) :
    t.maxQ = t.maxK ∧ t.maxQ ∈ lengths rows ∧ ∀ n ∈ lengths rows, n ≤ t.maxQ := by
  obtain ⟨ok, rfl⟩ := check_iff.mp h
  refine ⟨rfl, ?_⟩
  apply List.max?_eq_some_iff.mp
  change (lengths rows).max? = some ((lengths rows).max?.getD 0)
  cases he : (lengths rows).max? with
  | none =>
    have empty := List.max?_eq_none_iff.mp he
    simp [lengths, ok.nonempty] at empty
  | some => rfl

theorem checked_attention (h : check rows t = true) (q k : Nat) :
    t.causal = true ∧ (Visible t.firstKey q k ↔ Attends t.cuQ q k) := by
  obtain ⟨_, rfl⟩ := check_iff.mp h
  exact ⟨rfl, visible_iff_attends⟩

theorem checked_local {s p r u : Nat} (h : check rows t = true)
    (hq : Address (lengths rows) s p) (hk : Address (lengths rows) r u) :
    Visible t.firstKey (base (lengths rows) s + p) (base (lengths rows) r + u) ↔
      s = r ∧ u ≤ p := by
  obtain ⟨_, rfl⟩ := check_iff.mp h
  exact visible_iff_attends.trans (attends_iff_local hq hk)

theorem checked_labels (h : check rows t = true) :
    t.shiftedLabels = shift t.labels ∧ t.shiftedLabels = (rows.map localTargets).flatten ∧
    supervised t.shiftedLabels + rows.length = t.inputIds.length := by
  obtain ⟨ok, rfl⟩ := check_iff.mp h
  exact ⟨rfl, shift_packed, supervised_count ok.positive⟩

theorem checked_loss_edge {i : Nat} {y : Int} (h : check rows t = true)
    (hy : t.shiftedLabels[i]? = some y) (active : y ≠ ignoreId) :
    ∃ s, InRow t.cuQ s i ∧ InRow t.cuQ s (i+1) ∧ t.inputIds[i+1]?.map Int.ofNat = some y := by
  obtain ⟨_, rfl⟩ := check_iff.mp h
  exact no_cross_sample_target (rows := rows) hy active

end Packing
