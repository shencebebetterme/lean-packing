import Packing.SFT.Objective
import Packing.Accumulation

/-!
Join two different observations of the same training window. Each bin
is one nonempty rank-local microbatch, in step-major then rank-major order.
Checking just the targets or the global denominator would miss changes to
context tokens whose own labels are ignored.
-/

namespace Packing.SFT

/-- The accumulation model takes one boolean mask per token. SFT supplies
the intersection at each token, before suppressing first positions. -/
def pairs (x : Sample) : List (Nat × Bool) :=
  List.zipWith Prod.mk x.inputIds
    (List.zipWith (fun c a => c == 1 && a == 1) x.completionMask x.assistantMasks)

def Source.batches (src : Source) : List Accumulation.Batch :=
  src.binned.map (List.map pairs)

def checkWindow (src : Source) (t : Trace) (w : Accumulation.Window)
    (o : Accumulation.Observation) : Bool :=
  check src t && Accumulation.check w o && decide (w.batches = src.batches)

theorem paired_targets (x : Sample) : Accumulation.rowTargets (pairs x) = shift x.masked := by
  have hm : x.masked = (pairs x).map (fun pair => if pair.2 then Int.ofNat pair.1 else ignoreId) := by
    rw [pairs, List.map_zipWith]
    rfl
  rw [hm]
  cases pairs x with
  | nil => rfl
  | cons pair rest =>
    cases pair
    rfl

theorem batch_targets (b : List Sample) :
    Accumulation.targets (b.map pairs) = shift (packedLabels b) := by
  rw [Accumulation.targets, List.map_map, shift_packed_labels, List.map_map]
  exact congrArg List.flatten (List.map_congr_left (fun x _ => paired_targets x))

private theorem across_bins (bs : List (List Sample)) :
    ((bs.map (List.map pairs)).map Accumulation.targets).flatten =
      shift (packedLabels bs.flatten) := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    rw [List.map_cons, List.map_cons, List.flatten_cons, batch_targets, ih,
      List.flatten_cons, shift_packed_labels, shift_packed_labels, shift_packed_labels,
      List.map_append, List.map_append, List.flatten_append]

variable {src : Source} {t : Trace} {w : Accumulation.Window} {o : Accumulation.Observation}

theorem checkWindow_iff : checkWindow src t w o = true ↔
    (check src t = true ∧ Accumulation.check w o = true) ∧ w.batches = src.batches := by
  simp only [checkWindow, Bool.and_eq_true, decide_eq_true_eq]

theorem window_targets (h : checkWindow src t w o = true) :
    (o.micros.map Accumulation.Micro.targets).flatten = t.shiftedLabels := by
  obtain ⟨⟨hs, hw⟩, hb⟩ := checkWindow_iff.mp h
  have hm : o.micros.map Accumulation.Micro.targets = w.batches.map Accumulation.targets := by
    rw [(Accumulation.schedule hw).2.2.2.2.2]
    unfold Accumulation.plan
    conv => rhs; rw [← List.zipIdx_map_fst 0 w.batches]
    rw [List.map_map, List.map_map]
    rfl
  rw [hm, hb, Source.batches, across_bins, flatten_bins, (check_iff.mp hs).2]
  rfl

theorem window_counts (h : checkWindow src t w o = true) :
    o.micros.map Accumulation.Micro.count = binSupervised src ∧
    Accumulation.tokens w = t.numItems := by
  obtain ⟨⟨hs, hw⟩, hb⟩ := checkWindow_iff.mp h
  have hm : o.micros.map Accumulation.Micro.count =
      w.batches.map (fun b => supervised (Accumulation.targets b)) := by
    rw [(Accumulation.schedule hw).2.2.2.2.2]
    unfold Accumulation.plan
    conv => rhs; rw [← List.zipIdx_map_fst 0 w.batches]
    rw [List.map_map, List.map_map]
    rfl
  have counts : w.batches.map (fun b => supervised (Accumulation.targets b)) =
      binSupervised src := by
    rw [hb, Source.batches, List.map_map, binSupervised]
    apply List.map_congr_left
    intro b _
    simp only [Function.comp_apply, batch_targets, ← trainer_count]
  exact ⟨hm.trans counts, (congrArg List.sum counts).trans (bin_count hs).symm⟩

/-- The same active targets, per-bin counts and update decision are used
by the checked SFT batch and the checked DDP schedule. -/
theorem window_equivalence (h : checkWindow src t w o = true) :
    o.globalCount = t.numItems ∧
    (o.micros.map Accumulation.Micro.targets).flatten = t.shiftedLabels ∧
    o.micros.map Accumulation.Micro.count = binSupervised src ∧
    (o.update = false ↔ t.skipBackward = true) ∧
    ∀ f, Accumulation.distributed w o f = Accumulation.reference w f := by
  obtain ⟨⟨hs, hw⟩, _⟩ := checkWindow_iff.mp h
  obtain ⟨counts, denom⟩ := window_counts h
  refine ⟨?_, window_targets h, counts, ?_, Accumulation.normalized hw⟩
  · rw [(Accumulation.schedule hw).2.2.2.2.2]
    exact denom
  · rw [Accumulation.skips_iff hw, checked_skip hs, denom]

end Packing.SFT
