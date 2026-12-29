import Packing.SFT.Labels
import Packing.Equivalence

/-!
A trace is the typed observation of one flattened SFT batch. The ordered
event theorem connects the checker to independent supervision in execution
order. The permutation theorem compares the resulting event multiset with
the original dataset before the packing heuristic ran.
-/

namespace Packing.SFT

structure Trace where
  inputIds : List Nat
  labels : List Int
  positionIds : List Nat
  firstKey : List Nat
  shiftedLabels : List Int
  numItems : Nat
  skipBackward : Bool
  deriving DecidableEq, Repr

def Source.ns (src : Source) := lengths (ids src.ordered)

def plan (src : Source) : Trace :=
  let rows := src.ordered
  let tokens := ids rows
  let ys := packedLabels rows
  let pos := positions (lengths tokens)
  let n := supervised ys
  ⟨tokens.flatten, ys, pos, starts pos, shift ys, n, n == 0⟩

def check (src : Source) (t : Trace) := validSource src && decide (t = plan src)

def active (e : Event) := e.target != ignoreId

def packedEvent (t : Trace) (i : Nat) : Event :=
  ⟨t.positionIds[i]?.getD 0, context t.inputIds t.firstKey i,
    t.shiftedLabels[i]?.getD ignoreId⟩

/-- Proof specification only. Enumerating every prefix is unnecessary
for the executable checker. -/
def packedEvents (t : Trace) := (List.range t.inputIds.length).map (packedEvent t)

def sampleEvents (x : Sample) : List Event :=
  (List.range x.inputIds.length).map fun p =>
    ⟨p, x.inputIds.take (p+1), sampleTarget x p⟩

variable {src : Source} {t : Trace} {s p r u : Nat} {x : Sample}

theorem check_iff : check src t = true ↔ Admissible src ∧ t = plan src := by
  simp only [check, Bool.and_eq_true, validSource_iff, decide_eq_true_eq]

theorem checked_permutation (h : check src t = true) : src.ordered.Perm src.samples :=
  (check_iff.mp h).1.rows_perm

theorem checked_attention (h : check src t = true) (hq : Address src.ns s p)
    (hk : Address src.ns r u) :
    Visible t.firstKey (base src.ns s + p) (base src.ns r + u) ↔ s = r ∧ u ≤ p := by
  obtain ⟨_, rfl⟩ := check_iff.mp h
  exact visible_iff_attends.trans (attends_iff_local hq hk)

theorem checked_target (h : check src t = true)
    (hs : src.ordered[s]? = some x) (hp : p < x.inputIds.length) :
    t.shiftedLabels[base src.ns s + p]? = some (sampleTarget x p) := by
  obtain ⟨ok, rfl⟩ := check_iff.mp h
  exact packed_target_at (fun _ hy => ok.ordered_masks hy) hs hp

theorem event_at (h : check src t = true)
    (hs : src.ordered[s]? = some x) (hp : p < x.inputIds.length) :
    packedEvent t (base src.ns s + p) =
      ⟨p, x.inputIds.take (p+1), sampleTarget x p⟩ := by
  have hr : (ids src.ordered)[s]? = some x.inputIds := by
    rw [ids, List.getElem?_map, hs]
    rfl
  have pos : t.positionIds = positions src.ns := by rw [(check_iff.mp h).2]; rfl
  rw [packedEvent, pos, checked_target h hs hp, Source.ns, position_at (address_of_row hr hp)]
  obtain ⟨_, rfl⟩ := check_iff.mp h
  exact congrArg (fun xs => Event.mk p xs (sampleTarget x p)) (context_eq_prefix hr hp)

/-- An ignored prompt can still supply context. It is the NEXT target's
mask intersection and within-row existence that select the current logit. -/
theorem checked_active_iff (h : check src t = true)
    (hs : src.ordered[s]? = some x) (hp : p < x.inputIds.length) :
    active (packedEvent t (base src.ns s + p)) = true ↔
      p+1 < x.inputIds.length ∧ x.completionMask[p+1]? = some 1 ∧ x.assistantMasks[p+1]? = some 1 := by
  rw [event_at h hs hp]
  simp only [active, bne_iff_ne, target_active_iff]

theorem checked_boundary (h : check src t = true)
    (hs : src.ordered[s]? = some x) (hp : p+1 = x.inputIds.length) :
    t.shiftedLabels[base src.ns s + p]? = some ignoreId := by
  rw [checked_target h hs (by omega)]
  have eq : sampleTarget x p = ignoreId := by
    apply Decidable.byContradiction
    intro hn
    have := (target_active_iff.mp hn).1
    omega
  rw [eq]

/-- Every active target belongs to the same source row as its logit.
The row is identified by the original index, even if two samples coincide. -/
theorem checked_loss_edge {i : Nat} {y : Int} (h : check src t = true)
    (hy : t.shiftedLabels[i]? = some y) (used : y ≠ ignoreId) :
    ∃ s j, src.order[s]? = some j ∧ j < src.samples.length ∧
      InRow (cu src.ns) s i ∧ InRow (cu src.ns) s (i+1) ∧ t.inputIds[i+1]?.map Int.ofNat = some y := by
  obtain ⟨ok, eq⟩ := check_iff.mp h
  have len : t.shiftedLabels.length = src.ns.sum := by
    rw [eq]
    change (shift (packedLabels src.ordered)).length = _
    rw [shift_length, labels_length (fun _ hz => ok.ordered_masks hz)]
    exact List.length_flatten
  have hi := (List.getElem?_eq_some_iff.mp hy).choose
  rw [len] at hi
  obtain ⟨s, p, addr, rfl⟩ := cover hi
  obtain ⟨row, hr, hp⟩ := row_of_address (rows := ids src.ordered) addr
  have hs := hr
  simp only [ids, List.getElem?_map, Option.map_eq_some_iff] at hs
  obtain ⟨x, hx, rfl⟩ := hs
  have ht := Option.some.inj (hy.symm.trans (checked_target h hx hp))
  obtain ⟨hi, hc, ha⟩ := target_active_iff.mp (show sampleTarget x p ≠ ignoreId by rw [← ht]; exact used)
  have hIndex := (List.getElem?_eq_some_iff.mp hx).choose
  rw [Source.ordered, gather, List.length_map] at hIndex
  have hj := List.getElem?_eq_getElem hIndex
  refine ⟨s, _, hj, (ok.origin hj).1, inRow_iff.mpr ⟨_, addr, rfl⟩,
    inRow_iff.mpr ⟨_, address_of_row hr hi, Nat.add_assoc ..⟩, ?_⟩
  rw [eq, show (plan src).inputIds = (ids src.ordered).flatten from rfl,
    Source.ns, Nat.add_assoc, flatten_token hr hi, ht, sampleTarget,
    ite_eq_left ⟨hc, ha⟩, next, List.getElem?_eq_getElem hi]
  rfl

@[simp] theorem sampleEvents_length : (sampleEvents x).length = x.inputIds.length := by
  simp [sampleEvents]

/-- Exact sequence equality after applying the witnessed packing order. -/
theorem packing_equivalence (h : check src t = true) :
    packedEvents t = (src.ordered.map sampleEvents).flatten := by
  have len : t.inputIds.length = src.ns.sum := by
    rw [(check_iff.mp h).2]
    exact List.length_flatten
  have lens : lengths (src.ordered.map sampleEvents) = src.ns := by
    simp [lengths, Source.ns, ids, Function.comp_def]
  apply List.ext_getElem?
  intro i
  by_cases hi : i < src.ns.sum
  · obtain ⟨s, p, addr, rfl⟩ := cover hi
    obtain ⟨row, hs, hp⟩ := row_of_address (rows := ids src.ordered) addr
    simp only [ids, List.getElem?_map, Option.map_eq_some_iff] at hs
    obtain ⟨x, hx, rfl⟩ := hs
    have hr : (src.ordered.map sampleEvents)[s]? = some (sampleEvents x) := by
      rw [List.getElem?_map, hx]
      rfl
    have get := flatten_token hr (p := p) (by simpa using hp)
    rw [lens] at get
    rw [get, packedEvents, len, List.getElem?_map, List.getElem?_range hi,
      Option.map_some, event_at h hx hp, sampleEvents, List.getElem?_map, List.getElem?_range hp]
    rfl
  · have l₁ : (packedEvents t).length = src.ns.sum := by simp [packedEvents, len]
    have l₂ : (src.ordered.map sampleEvents).flatten.length = src.ns.sum :=
      List.length_flatten.trans (congrArg List.sum lens)
    rw [List.getElem?_eq_none (l := packedEvents t) (by omega), List.getElem?_eq_none (by omega)]

/-- Whole samples can move. The original event multiset is preserved. -/
theorem event_permutation (h : check src t = true) :
    (packedEvents t).Perm (src.samples.map sampleEvents).flatten := by
  rw [packing_equivalence h]
  exact ((checked_permutation h).map sampleEvents).flatten

end Packing.SFT
