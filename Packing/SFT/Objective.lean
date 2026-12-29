import Packing.SFT.Equivalence

/-!
The denominator is a count of supervised predictions in the entire
accumulation window. Scores below are arbitrary exact rational numbers,
for example a fixed contribution for each event. This algebra does not
formalize neural network evaluation or floating-point reduction.
-/

namespace Packing.SFT

variable {src : Source} {t : Trace}

theorem checked_labels (h : check src t = true) :
    t.shiftedLabels = shift t.labels ∧ t.shiftedLabels.length = t.inputIds.length ∧
    t.numItems = supervised t.labels ∧ t.numItems = supervised t.shiftedLabels := by
  obtain ⟨ok, rfl⟩ := check_iff.mp h
  exact ⟨rfl, (shift_length _).trans (labels_length (fun _ hz => ok.ordered_masks hz)),
    rfl, trainer_count⟩

theorem event_targets (h : check src t = true) :
    (packedEvents t).map Event.target = t.shiftedLabels := by
  have len := (checked_labels h).2.1
  apply List.ext_getElem?
  intro i
  by_cases hi : i < t.inputIds.length
  · rw [packedEvents, List.getElem?_map, List.getElem?_map, List.getElem?_range hi,
      Option.map_some, Option.map_some, packedEvent, List.getElem?_eq_getElem (l := t.shiftedLabels) (by omega)]
    rfl
  · have he : ((packedEvents t).map Event.target).length = t.inputIds.length := by
      simp [packedEvents]
    rw [List.getElem?_eq_none (l := (packedEvents t).map Event.target) (by omega),
      List.getElem?_eq_none (by omega)]

theorem checked_count (h : check src t = true) :
    t.numItems = (packedEvents t).countP active := by
  rw [(checked_labels h).2.2.2, ← event_targets h, supervised, List.countP_map]
  rfl

theorem source_count (h : check src t = true) :
    t.numItems = (src.samples.map sampleEvents).flatten.countP active :=
  (checked_count h).trans ((event_permutation h).countP_eq active)

/-- Per-bin statistics require only mask vectors, without constructing
the quadratic list of event prefixes. -/
def binSupervised (src : Source) : List Nat :=
  src.binned.map (fun b => supervised (packedLabels b))

theorem bin_count (h : check src t = true) : t.numItems = (binSupervised src).sum := by
  have aux (bs : List (List Sample)) :
      supervised (packedLabels bs.flatten) =
        (bs.map (fun b => supervised (packedLabels b))).sum := by
    induction bs with
    | nil => rfl
    | cons b bs ih =>
      have append : packedLabels (b ++ bs.flatten) =
          packedLabels b ++ packedLabels bs.flatten := by
        simp only [packedLabels, List.map_append, List.flatten_append]
      rw [List.flatten_cons, append, List.map_cons, List.sum_cons, ← ih]
      exact List.countP_append
  obtain ⟨_, rfl⟩ := check_iff.mp h
  have eq := aux src.binned
  rw [flatten_bins] at eq
  exact eq

theorem checked_skip (h : check src t = true) :
    t.skipBackward = true ↔ t.numItems = 0 := by
  obtain ⟨_, rfl⟩ := check_iff.mp h
  exact beq_iff_eq

theorem skip_iff_all_ignored (h : check src t = true) :
    t.skipBackward = true ↔ ∀ e ∈ (src.samples.map sampleEvents).flatten, e.target = ignoreId := by
  rw [checked_skip h, source_count h, List.countP_eq_zero]
  simp [active]

theorem positive_denominator (h : check src t = true) (run : t.skipBackward = false) :
    0 < t.numItems := by
  have ne : t.numItems ≠ 0 := by simpa [run] using (checked_skip h).symm
  omega

def numerator (score : Event → Rat) (events : List Event) : Rat :=
  ((events.filter active).map score).sum

/-- Skip an empty window. Otherwise use the denominator observed by Trainer. -/
def objective (score : Event → Rat) (t : Trace) : Option Rat :=
  if t.skipBackward then none else some (numerator score (packedEvents t) / t.numItems)

/-- A separate reference calculation in the original sample order. -/
def independentMean (score : Event → Rat) (samples : List Sample) : Option Rat :=
  let es := (samples.map sampleEvents).flatten
  let n := es.countP active
  if n = 0 then none else some (numerator score es / n)

/-- Per-bin gradients or losses can be added after division by the SAME
global count. A bin with zero active labels contributes exactly zero. -/
def accumulated (score : Event → Rat) (src : Source) (t : Trace) : Option Rat :=
  if t.skipBackward then none else
    some (src.binned.map (fun b => numerator score (b.map sampleEvents).flatten / t.numItems)).sum

private theorem sum_perm {xs ys : List Rat} (h : xs.Perm ys) : xs.sum = ys.sum := by
  induction h with
  | nil => rfl
  | cons a _ ih => rw [List.sum_cons, List.sum_cons, ih]
  | swap a b l =>
    simp only [List.sum_cons]
    rw [← Rat.add_assoc, Rat.add_comm b a, Rat.add_assoc]
  | trans _ _ ha hb => exact ha.trans hb

theorem checked_numerator (score : Event → Rat) (h : check src t = true) :
    numerator score (packedEvents t) = numerator score (src.samples.map sampleEvents).flatten :=
  sum_perm (((event_permutation h).filter active).map score)

/-- Exact token mean, including the zero-supervision case, is invariant
under a checked whole-sample permutation. -/
theorem objective_equivalence (score : Event → Rat) (h : check src t = true) :
    objective score t = independentMean score src.samples := by
  simp only [objective, independentMean, checked_skip h, checked_numerator score h, source_count h]

private theorem scale_bins (score : Event → Rat) (n : Nat) (bs : List (List Sample)) :
    (bs.map (fun b => numerator score (b.map sampleEvents).flatten / n)).sum =
      numerator score (bs.flatten.map sampleEvents).flatten / n := by
  induction bs with
  | nil => simp [numerator, Rat.div_def, Rat.zero_mul]
  | cons b bs ih =>
    rw [List.map_cons, List.sum_cons, ih, List.flatten_cons, List.map_append, List.flatten_append]
    simp only [numerator, List.filter_append, List.map_append, List.sum_append,
      Rat.div_def, Rat.add_mul]

theorem accumulation_equivalence (score : Event → Rat) (h : check src t = true) :
    accumulated score src t = objective score t := by
  rw [accumulated, objective, scale_bins, flatten_bins, packing_equivalence h]

end Packing.SFT
