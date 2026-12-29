import Packing.Layout

/-!
Unshifted training labels mask the *first* token of every sample. A causal
language model then pads on the right with the ignore value and reads the
next label at each logit. We compare this single global shift with computing
the target vector of every sample separately, including the final logit.
-/

namespace Packing

def ignoreId : Int := -100

def markStart : List Nat → List Int
  | [] => []
  | _ :: rest => ignoreId :: rest.map Int.ofNat

def labels (rows : Samples) := (rows.map markStart).flatten

def shift : List Int → List Int
  | [] => []
  | _ :: rest => rest ++ [ignoreId]

/-- Independent next-token training, with no other samples in scope. -/
def localTargets : List Nat → List Int
  | [] => []
  | _ :: rest => rest.map Int.ofNat ++ [ignoreId]

def next (row : List Nat) (p : Nat) : Int :=
  (row[p+1]?.map Int.ofNat).getD ignoreId

def supervised (targets : List Int) := targets.countP (· != ignoreId)

variable {rows : Samples} {row : List Nat} {s p t : Nat}

@[simp] theorem markStart_length : (markStart row).length = row.length := by
  cases row <;> simp [markStart]

@[simp] theorem localTargets_length : (localTargets row).length = row.length := by
  cases row <;> simp [localTargets]

@[simp] theorem shift_length (ys : List Int) : (shift ys).length = ys.length := by
  cases ys <;> simp [shift]

private theorem lengths_mark : lengths (rows.map markStart) = lengths rows := by
  simp [lengths, Function.comp_def]

private theorem lengths_targets : lengths (rows.map localTargets) = lengths rows := by
  simp [lengths, Function.comp_def]

theorem labels_length : (labels rows).length = rows.flatten.length := by
  rw [labels, List.length_flatten, List.length_flatten]
  exact congrArg List.sum lengths_mark

theorem unshifted_start (hs : rows[s]? = some row) (hp : 0 < row.length) :
    (labels rows)[base (lengths rows) s]? = some ignoreId := by
  have hr : (rows.map markStart)[s]? = some (markStart row) := by rw [List.getElem?_map, hs]; rfl
  have get := flatten_token hr (p := 0) (by simpa using hp)
  rw [lengths_mark, Nat.add_zero] at get
  cases row with
  | nil => simp at hp
  | cons => exact get

/-- Appending a nonempty row at the front supplies a masked label to
the previous row's final prediction. -/
private theorem shift_cons (xs : List Nat) (x : Nat) (ys : Samples) :
    shift (labels ((x :: xs) :: ys)) = localTargets (x :: xs) ++ shift (labels ys) := by
  have head : labels ys = [] ∨ ∃ rest, labels ys = ignoreId :: rest := by
    clear xs x
    induction ys with
    | nil => exact Or.inl rfl
    | cons row ys ih =>
      cases row with
      | nil => exact ih
      | cons => exact Or.inr ⟨_, rfl⟩
  change (xs.map Int.ofNat ++ labels ys) ++ [ignoreId] =
    (xs.map Int.ofNat ++ [ignoreId]) ++ shift (labels ys)
  rcases head with he | ⟨rest, he⟩ <;> simp [he, shift]

/-- One global shift preserves the entire ordered vector of per-row targets. -/
theorem shift_packed : shift (labels rows) = (rows.map localTargets).flatten := by
  induction rows with
  | nil => rfl
  | cons row rows ih =>
    cases row with
    | nil => exact ih
    | cons x xs => rw [shift_cons, ih]; rfl

private theorem shift_at {α : Type} {xs : List α} {last : α} (ht : t ≤ xs.length) :
    (xs ++ [last])[t]? = some (xs[t]?.getD last) := by
  by_cases h : t < xs.length
  · rw [List.getElem?_append_left h, List.getElem?_eq_getElem h]
    rfl
  · have eq : t = xs.length := by omega
    subst t
    simp

theorem global_shift_at {ys : List Int} (ht : t < ys.length) :
    (shift ys)[t]? = some (ys[t+1]?.getD ignoreId) := by
  cases ys with
  | nil => simp at ht
  | cons y ys => exact shift_at (xs := ys) (Nat.le_of_lt_succ ht)

theorem target_at (hs : rows[s]? = some row) (hp : p < row.length) :
    (shift (labels rows))[base (lengths rows) s + p]? = some (next row p) := by
  have hr : (rows.map localTargets)[s]? = some (localTargets row) := by
    rw [List.getElem?_map, hs]
    rfl
  have get := flatten_token hr (p := p) (by simpa using hp)
  rw [lengths_targets] at get
  rw [shift_packed, get]
  cases row with
  | nil => simp at hp
  | cons x xs =>
    rw [localTargets, shift_at (by rw [List.length_map]; exact Nat.le_of_lt_succ hp), List.getElem?_map]
    rfl

theorem next_ignored_iff (hp : p < row.length) :
    next row p = ignoreId ↔ p + 1 = row.length := by
  by_cases h : p+1 < row.length
  · rw [next, List.getElem?_eq_getElem h, Option.map_some, Option.getD_some]
    rw [Int.ofNat_eq_natCast]
    unfold ignoreId
    omega
  · rw [next, List.getElem?_eq_none (by omega)]
    simp [show p+1 = row.length by omega]

/-- Exactly the last logit of each row is ignored, including singleton rows. -/
theorem boundary_iff (hs : rows[s]? = some row) (hp : p < row.length) :
    (shift (labels rows))[base (lengths rows) s + p]? = some ignoreId ↔
      p + 1 = row.length := by
  rw [target_at hs hp, Option.some.injEq, next_ignored_iff hp]

/-- Every supervised logit has a real successor in the very same row.
Its target equals that successor's token in the flattened buffer. -/
theorem no_cross_sample_target {y : Int}
    (h : (shift (labels rows))[t]? = some y) (active : y ≠ ignoreId) :
    ∃ s, InRow (cu (lengths rows)) s t ∧ InRow (cu (lengths rows)) s (t+1) ∧
      rows.flatten[t+1]?.map Int.ofNat = some y := by
  have ht := (List.getElem?_eq_some_iff.mp h).choose
  rw [shift_length, labels_length, List.length_flatten] at ht
  obtain ⟨s, p, addr, rfl⟩ := cover (ns := lengths rows) ht
  obtain ⟨row, hs, hp⟩ := row_of_address addr
  have he := Option.some.inj (h.symm.trans (target_at hs hp))
  have ne : p + 1 ≠ row.length := fun eq => active (he.trans ((next_ignored_iff hp).mpr eq))
  have hsucc : p + 1 < row.length := by omega
  refine ⟨s, inRow_iff.mpr ⟨_, addr, rfl⟩,
    inRow_iff.mpr ⟨_, address_of_row hs hsucc, Nat.add_assoc ..⟩, ?_⟩
  rw [Nat.add_assoc, flatten_token hs hsucc, he, next, List.getElem?_eq_getElem hsucc]
  rfl

private theorem local_count {xs : List Nat} (h : 0 < xs.length) :
    supervised (localTargets xs) + 1 = xs.length := by
  cases xs with
  | nil => simp at h
  | cons x xs =>
    have hm : (xs.map Int.ofNat).countP (· != ignoreId) = (xs.map Int.ofNat).length := by
      apply List.countP_eq_length.mpr
      intro a ha
      obtain ⟨b, _, rfl⟩ := List.mem_map.mp ha
      simp only [bne_iff_ne, ignoreId, Int.ofNat_eq_natCast]
      omega
    simp [localTargets, supervised, List.countP_append, hm]

/-- The count for token-normalized loss is total tokens minus sample count.
In particular it is zero when every row has length one. -/
theorem supervised_count (positive : ∀ xs ∈ rows, 0 < xs.length) :
    supervised (shift (labels rows)) + rows.length = rows.flatten.length := by
  rw [shift_packed]
  induction rows with
  | nil => rfl
  | cons xs rows ih =>
    obtain ⟨h, hp⟩ := List.forall_mem_cons.mp positive
    have one := local_count h
    have rest := ih hp
    simp only [List.map_cons, List.flatten_cons, List.length_cons, List.length_append,
      supervised, List.countP_append] at one rest ⊢
    omega

end Packing
