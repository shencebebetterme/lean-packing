import Packing.Check

/-!
Pointwise and whole-stream equivalence. The event list is a specification
only. The executable checker never materializes all the prefixes.
-/

namespace Packing

/-- The data visible to a deterministic prefix decoder and the loss target
at its output. A target equal to `ignoreId` contributes no loss. -/
structure Event where
  position : Nat
  tokens : List Nat
  target : Int
  deriving DecidableEq, Repr

def packedEvent (t : Trace) (i : Nat) : Event :=
  ⟨t.positionIds[i]?.getD 0, context t.inputIds t.firstKey i,
    t.shiftedLabels[i]?.getD ignoreId⟩

def packedEvents (t : Trace) : List Event := (List.range t.inputIds.length).map (packedEvent t)

def independentEvents (row : List Nat) : List Event :=
  (List.range row.length).map fun p => ⟨p, row.take (p+1), next row p⟩

variable {rows : Samples} {row : List Nat} {t : Trace} {s p : Nat}

theorem checked_coords (h : check rows t = true) (hs : rows[s]? = some row) (hp : p < row.length) :
    let i := base (lengths rows) s + p
    t.inputIds[i]? = row[p]? ∧ t.seqIdx[i]? = some s ∧ t.positionIds[i]? = some p ∧
      t.firstKey[i]? = some (base (lengths rows) s) ∧ t.shiftedLabels[i]? = some (next row p) := by
  obtain ⟨_, rfl⟩ := check_iff.mp h
  have addr := address_of_row hs hp
  exact ⟨flatten_token hs hp, owner_at addr, position_at addr, start_at addr, target_at hs hp⟩

theorem event_at (h : check rows t = true) (hs : rows[s]? = some row) (hp : p < row.length) :
    packedEvent t (base (lengths rows) s + p) = ⟨p, row.take (p+1), next row p⟩ := by
  obtain ⟨_, _, pos, _, target⟩ := checked_coords h hs hp
  rw [packedEvent, pos, target]
  obtain ⟨_, rfl⟩ := check_iff.mp h
  exact congrArg (fun xs => Event.mk p xs (next row p)) (context_eq_prefix hs hp)

/-- Changing the other samples, the row index or the absolute offset
does not change any event within a retained sample. -/
theorem sample_noninterference {rows' : Samples} {t' : Trace} {r : Nat}
    (h : check rows t = true) (h' : check rows' t' = true)
    (hs : rows[s]? = some row) (hr : rows'[r]? = some row) (hp : p < row.length) :
    packedEvent t (base (lengths rows) s + p) =
      packedEvent t' (base (lengths rows') r + p) :=
  (event_at h hs hp).trans (event_at h' hr hp).symm

@[simp] theorem independent_length : (independentEvents row).length = row.length := by
  simp [independentEvents]

/-- Comparing the actual packed observation with an independent loop over
samples. This preserves token order and keeps even the ignored events. -/
theorem packing_equivalence (h : check rows t = true) :
    packedEvents t = (rows.map independentEvents).flatten := by
  have len : t.inputIds.length = (lengths rows).sum := by
    rw [(check_iff.mp h).2]
    exact List.length_flatten
  have lens : lengths (rows.map independentEvents) = lengths rows := by
    simp [lengths, Function.comp_def]
  apply List.ext_getElem?
  intro i
  by_cases hi : i < (lengths rows).sum
  · obtain ⟨s, p, addr, rfl⟩ := cover hi
    obtain ⟨row, hs, hp⟩ := row_of_address addr
    have hr : (rows.map independentEvents)[s]? = some (independentEvents row) := by
      rw [List.getElem?_map, hs]
      rfl
    have get := flatten_token hr (p := p) (by simpa using hp)
    rw [lens] at get
    rw [get, packedEvents, len, List.getElem?_map, List.getElem?_range hi,
      Option.map_some, event_at h hs hp, independentEvents, List.getElem?_map,
      List.getElem?_range hp]
    rfl
  · have l₁ : (packedEvents t).length = (lengths rows).sum := by simp [packedEvents, len]
    have l₂ : (rows.map independentEvents).flatten.length = (lengths rows).sum :=
      List.length_flatten.trans (congrArg List.sum lens)
    rw [List.getElem?_eq_none (l := packedEvents t) (by omega), List.getElem?_eq_none (by omega)]

/-- Any deterministic left-to-right reducer sees precisely the same events.
For instance, it can skip ignored targets and accumulate a sum and count.
The order is fixed even if the reducer is not associative. -/
theorem fold_equivalence {α : Type} (step : α → Event → α) (init : α) (h : check rows t = true) :
    (packedEvents t).foldl step init =
      rows.foldl (fun a row => (independentEvents row).foldl step a) init := by
  rw [packing_equivalence h, List.foldl_flatten, List.foldl_map]

end Packing
