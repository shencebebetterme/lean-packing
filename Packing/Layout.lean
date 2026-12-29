import Std

/-!
A cumulative length vector is a partition of the flattened token indices.
The index lemmas also work when some rows are empty. Strict monotonicity
needs the stronger input hypothesis used by the training checker.
-/

namespace Packing

abbrev Samples := List (List Nat)

def lengths {α} (rows : List (List α)) : List Nat := rows.map List.length

/-- Cumulative sequence lengths, including the leading zero and final sentinel. -/
def cu (ns : List Nat) : List Nat := ns.scanl (· + ·) 0

/-- Offset in the concatenation, specified independently of the scan. -/
def base (ns : List Nat) (s : Nat) : Nat := (ns.take s).sum

/-- Row number and zero-based position refer to a real token. -/
def Address (ns : List Nat) (s p : Nat) : Prop := ∃ n, ns[s]? = some n ∧ p < n

/-- A half-open interval read from adjacent entries of the actual cut vector. -/
def InRow (cuts : List Nat) (s t : Nat) : Prop :=
  ∃ lo hi, cuts[s]? = some lo ∧ cuts[s+1]? = some hi ∧ lo ≤ t ∧ t < hi

variable {ns : List Nat} {s r p u t n : Nat}

@[simp] theorem cu_length : (cu ns).length = ns.length + 1 := List.length_scanl

theorem cu_get (h : s ≤ ns.length) : (cu ns)[s]? = some (base ns s) := by
  simp [cu, base, List.getElem?_scanl, h, List.sum_eq_foldl]

@[simp] theorem cu_first : (cu ns)[0]? = some 0 := by
  rw [cu_get (Nat.zero_le _)]
  simp [base]

@[simp] theorem cu_last : (cu ns)[ns.length]? = some ns.sum := by
  rw [cu_get (Nat.le_refl _)]
  simp [base]

theorem base_mono (h : s ≤ r) : base ns s ≤ base ns r := by
  have heq := congrArg List.sum (List.take_append_drop s (ns.take r))
  rw [List.sum_append, List.take_take, Nat.min_eq_left h] at heq
  unfold base
  omega

theorem base_succ (hn : ns[s]? = some n) : base ns (s+1) = base ns s + n := by
  simp [base, List.take_add_one, hn]

theorem cu_step (hn : ns[s]? = some n) :
    (cu ns)[s]? = some (base ns s) ∧ (cu ns)[s+1]? = some (base ns s + n) := by
  have hs := (List.getElem?_eq_some_iff.mp hn).choose
  exact ⟨cu_get (by omega), (cu_get hs).trans (congrArg some (base_succ hn))⟩

theorem cu_strict (positive : ∀ m ∈ ns, 0 < m) : (cu ns).Pairwise (· < ·) := by
  apply List.pairwise_iff_getElem.mpr
  intro i j hi hj hij
  have hj' : j ≤ ns.length := by rw [cu_length] at hj; omega
  have hi' : i < ns.length := by omega
  have step := base_succ (List.getElem?_eq_getElem hi')
  have hpos := positive ns[i] (List.getElem_mem hi')
  have hmono := base_mono (ns := ns) hij
  rw [step] at hmono
  have hiEq := (List.getElem?_eq_getElem hi).symm.trans (cu_get (Nat.le_of_lt hi'))
  have hjEq := (List.getElem?_eq_getElem hj).symm.trans (cu_get hj')
  rw [Option.some.inj hiEq, Option.some.inj hjEq]
  omega

theorem inRow_iff : InRow (cu ns) s t ↔ ∃ p, Address ns s p ∧ t = base ns s + p := by
  constructor
  · rintro ⟨lo, hi, hlo, hhi, hle, hlt⟩
    have hs : s < ns.length := by
      have := (List.getElem?_eq_some_iff.mp hhi).choose
      rw [cu_length] at this
      omega
    obtain ⟨h₁, h₂⟩ := cu_step (List.getElem?_eq_getElem hs)
    have := Option.some.inj (hlo.symm.trans h₁)
    have := Option.some.inj (hhi.symm.trans h₂)
    exact ⟨t - lo, ⟨ns[s], List.getElem?_eq_getElem hs, by omega⟩, by omega⟩
  · rintro ⟨p, ⟨n, hn, hp⟩, rfl⟩
    obtain ⟨h₁, h₂⟩ := cu_step hn
    exact ⟨_, _, h₁, h₂, by omega, by omega⟩

theorem Address.bound (h : Address ns s p) : base ns s + p < ns.sum := by
  obtain ⟨m, hm, hp⟩ := h
  have mono := base_mono (ns := ns) (List.getElem?_eq_some_iff.mp hm).choose
  rw [base_succ hm, show base ns ns.length = ns.sum by simp [base]] at mono
  omega

/-- Any token has a local coordinate. Zero-length rows occupy no indices. -/
theorem cover (ht : t < ns.sum) : ∃ s p, Address ns s p ∧ t = base ns s + p := by
  induction ns generalizing t with
  | nil => simp at ht
  | cons m ms ih =>
    by_cases hm : t < m
    · exact ⟨0, t, ⟨m, rfl, hm⟩, by simp [base]⟩
    rw [List.sum_cons] at ht
    obtain ⟨s, p, ⟨n, hn, hp⟩, eq⟩ := ih (t := t - m) (by omega)
    refine ⟨s+1, p, ⟨n, hn, hp⟩, ?_⟩
    simp only [base, List.take_succ_cons, List.sum_cons] at eq ⊢
    omega

theorem Address.before (hs : Address ns s p) (h : s < r) : base ns s + p < base ns r := by
  obtain ⟨m, hm, hp⟩ := hs
  have mono := base_mono (ns := ns) h
  rw [base_succ hm] at mono
  omega

/-- Two rows cannot claim the same token, even when token IDs repeat. -/
theorem unique_address (hs : Address ns s p) (hr : Address ns r u)
    (he : base ns s + p = base ns r + u) : s = r ∧ p = u := by
  have e : s = r := by
    rcases Nat.lt_trichotomy s r with h | h | h
    · have := hs.before h
      omega
    · exact h
    · have := hr.before h
      omega
  subst r
  exact ⟨rfl, by omega⟩

theorem unique_row (hs : InRow (cu ns) s t) (hr : InRow (cu ns) r t) : s = r := by
  obtain ⟨p, hp, ep⟩ := inRow_iff.mp hs
  obtain ⟨u, hu, eu⟩ := inRow_iff.mp hr
  exact (unique_address hp hu (ep.symm.trans eu)).1

theorem partition (ht : t < ns.sum) : ∃ s, InRow (cu ns) s t ∧
    ∀ r, InRow (cu ns) r t → r = s := by
  obtain ⟨s, hs⟩ := cover ht
  exact ⟨s, inRow_iff.mpr hs, fun _ hr => unique_row hr (inRow_iff.mpr hs)⟩

section Flatten

variable {α : Type} {rows : List (List α)} {row : List α}

theorem address_of_row (hs : rows[s]? = some row) (hp : p < row.length) :
    Address (lengths rows) s p :=
  ⟨row.length, by simp [lengths, hs], hp⟩

theorem row_of_address (h : Address (lengths rows) s p) :
    ∃ xs, rows[s]? = some xs ∧ p < xs.length := by
  obtain ⟨n, hn, hp⟩ := h
  simp [lengths] at hn
  obtain ⟨xs, hxs, rfl⟩ := hn
  exact ⟨xs, hxs, hp⟩

theorem flatten_at_base (hs : rows[s]? = some row) :
    rows.flatten.drop (base (lengths rows) s) = row ++ (rows.drop (s+1)).flatten := by
  obtain ⟨h, rfl⟩ := List.getElem?_eq_some_iff.mp hs
  have len : base (lengths rows) s = (rows.take s).flatten.length := by
    simp [base, lengths, List.length_flatten, List.map_take]
  have eq := congrArg List.flatten (List.take_append_drop s rows)
  rw [List.flatten_append, List.drop_eq_getElem_cons h, List.flatten_cons] at eq
  rw [len, ← eq, List.drop_left]

theorem flatten_token (hs : rows[s]? = some row) (hp : p < row.length) :
    rows.flatten[base (lengths rows) s + p]? = row[p]? := by
  rw [← List.getElem?_drop, flatten_at_base hs, List.getElem?_append_left hp]

end Flatten

end Packing
