import Packing.SFT.Source

/-!
Masking is target-aligned. The word at local index `p+1` determines whether
the logit at `p` is supervised. Both masks are applied to unshifted labels,
then each row start is suppressed before shifting the entire packed batch.
-/

namespace Packing.SFT

/-- A vectorized intersection, matching zeroing labels by either mask. -/
def Sample.masked (x : Sample) : List Int :=
  let flags := List.zipWith (fun c a => c == 1 && a == 1) x.completionMask x.assistantMasks
  List.zipWith (fun token keep => if keep then Int.ofNat token else ignoreId) x.inputIds flags

def mark : List Int → List Int
  | [] => []
  | _ :: rest => ignoreId :: rest

def packedLabels (rows : List Sample) : List Int :=
  ((rows.map Sample.masked).map mark).flatten

/-- Independent specification for the logit at p, directly indexing the
source flags and the next token. No packing or global shift appears here. -/
def sampleTarget (x : Sample) (p : Nat) : Int :=
  if x.completionMask[p+1]? = some 1 ∧ x.assistantMasks[p+1]? = some 1 then
    next x.inputIds p
  else ignoreId

variable {x : Sample} {p s : Nat} {rows : List Sample}

theorem Sample.Aligned.masked_length (h : x.Aligned) : x.masked.length = x.inputIds.length := by
  simp [Sample.masked, h.1, h.2.1]

theorem Sample.Aligned.masked_at (h : x.Aligned) (hp : p < x.inputIds.length) :
    x.masked[p]? = some (if x.completionMask[p]? = some 1 ∧ x.assistantMasks[p]? = some 1
      then Int.ofNat x.inputIds[p] else ignoreId) := by
  have hc : p < x.completionMask.length := by rw [h.1]; exact hp
  have ha : p < x.assistantMasks.length := by rw [h.2.1]; exact hp
  simp [Sample.masked, List.getElem?_zipWith, List.getElem?_eq_getElem hp,
    List.getElem?_eq_getElem hc, List.getElem?_eq_getElem ha]

theorem shifted_at (h : x.Aligned) (hp : p < x.inputIds.length) :
    (shift x.masked)[p]? = some (sampleTarget x p) := by
  rw [global_shift_at (by rw [h.masked_length]; exact hp)]
  by_cases hi : p+1 < x.inputIds.length
  · rw [h.masked_at hi, sampleTarget, next, List.getElem?_eq_getElem hi]
    rfl
  · have hm : x.masked.length ≤ p+1 := by rw [h.masked_length]; omega
    rw [List.getElem?_eq_none hm, sampleTarget, next, List.getElem?_eq_none (l := x.inputIds) (by omega)]
    simp

/-- Supervision is allowed exactly on a real next token selected by both
masks. The current position's flags do not appear in the criterion. -/
theorem target_active_iff :
    sampleTarget x p ≠ ignoreId ↔
      p+1 < x.inputIds.length ∧ x.completionMask[p+1]? = some 1 ∧ x.assistantMasks[p+1]? = some 1 := by
  by_cases hi : p+1 < x.inputIds.length
  · have hn : next x.inputIds p ≠ ignoreId := by
      rw [next, List.getElem?_eq_getElem hi, Option.map_some, Option.getD_some, Int.ofNat_eq_natCast]
      unfold ignoreId
      omega
    rw [sampleTarget]
    split <;> simp_all
  · rw [sampleTarget, next, List.getElem?_eq_none (l := x.inputIds) (by omega)]
    simp [hi]

private theorem marked_head (ys : List (List Int)) :
    (ys.map mark).flatten = [] ∨ ∃ zs, (ys.map mark).flatten = ignoreId :: zs := by
  induction ys with
  | nil => exact Or.inl rfl
  | cons y ys ih =>
    cases y with
    | nil => exact ih
    | cons => exact Or.inr ⟨_, rfl⟩

/-- This identity permits arbitrary interior ignores, including all-masked
rows. Each nonempty row ends with an ignored prediction target. -/
theorem shift_marked (ys : List (List Int)) :
    shift (ys.map mark).flatten = (ys.map shift).flatten := by
  induction ys with
  | nil => rfl
  | cons y ys ih =>
    rw [List.map_cons, List.flatten_cons, List.map_cons, List.flatten_cons, ← ih]
    cases y with
    | nil => rfl
    | cons =>
      rcases marked_head ys with he | ⟨zs, he⟩ <;> simp [he, shift, mark]

theorem shift_packed_labels :
    shift (packedLabels rows) = ((rows.map Sample.masked).map shift).flatten :=
  shift_marked _

/-- Trainer counts raw non-ignored labels. In this profile the first
label is ignored, so its count also counts actual prediction targets. -/
theorem trainer_count :
    supervised (packedLabels rows) = supervised (shift (packedLabels rows)) := by
  unfold packedLabels
  rcases marked_head (rows.map Sample.masked) with he | ⟨zs, he⟩
  · rw [he]; rfl
  · rw [he]
    simp [shift, supervised, List.countP_append]

theorem shifted_lengths (ha : ∀ y ∈ rows, y.Aligned) :
    lengths ((rows.map Sample.masked).map shift) = lengths (ids rows) := by
  simp only [lengths, ids, List.map_map]
  apply List.map_congr_left
  intro y hy
  exact (shift_length y.masked).trans (ha y hy).masked_length

theorem labels_length (ha : ∀ y ∈ rows, y.Aligned) :
    (packedLabels rows).length = (ids rows).flatten.length := by
  rw [← shift_length, shift_packed_labels, List.length_flatten, List.length_flatten]
  exact congrArg List.sum (shifted_lengths ha)

theorem packed_target_at (ha : ∀ y ∈ rows, y.Aligned)
    (hs : rows[s]? = some x) (hp : p < x.inputIds.length) :
    (shift (packedLabels rows))[base (lengths (ids rows)) s + p]? = some (sampleTarget x p) := by
  have hx := ha x (List.mem_of_getElem? hs)
  have hr : ((rows.map Sample.masked).map shift)[s]? = some (shift x.masked) := by
    simp only [List.getElem?_map, hs, Option.map_some]
  have get := flatten_token hr (p := p) (by rw [shift_length, hx.masked_length]; exact hp)
  rw [shifted_lengths ha] at get
  rw [shift_packed_labels, get, shifted_at hx hp]

end Packing.SFT
