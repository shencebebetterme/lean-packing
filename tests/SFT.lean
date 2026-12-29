import Packing.SFT

open Packing.SFT

namespace SFTTests

def short : Sample := ⟨[3,7,9], [0,1,1], [0,1,0]⟩
def full : Sample := ⟨[5,8,2], [1,1,1], [1,1,1]⟩
def single : Sample := ⟨[4], [1], [1]⟩
def src : Source := ⟨[short, full, single], [[1,2], [0]], 4⟩
def record : Trace := ⟨[5,8,2,4,3,7,9], [-100,8,2,-100,-100,7,-100],
  [0,1,2,0,0,1,2], [0,0,0,3,4,4,4], [8,2,-100,-100,7,-100,-100], 3, false⟩

theorem accepted : check src record = true := by decide

example : packedEvents record = (src.ordered.map sampleEvents).flatten :=
  packing_equivalence accepted
example : (packedEvents record).Perm (src.samples.map sampleEvents).flatten :=
  event_permutation accepted
example : src.order = [1,2,0] := by decide
example : inclusiveSum 0 (increments 0 src.ns) = record.positionIds.map Int.ofNat :=
  checked_position_scan accepted
example : inferredOwners record.positionIds = [0,0,0,1,2,2,2] := by decide
example (q k : Nat) : Packing.Visible record.firstKey q k ↔ InferredVisible record.positionIds q k :=
  checked_visible_iff_inferred accepted q k
-- A run of repeated positions occurs when packing adjacent singleton rows.
example : increments 0 [1,1,1,2,1] = [0,0,0,0,1,-1] := by decide
example : inferredOwners [0,0,0,0,1,0] = [0,1,2,3,3,4] := by decide
example : binSupervised src = [2,1] := by decide
example : record.numItems = (binSupervised src).sum := bin_count accepted
example (score : Packing.Event → Rat) :
    accumulated score src record = independentMean score src.samples :=
  (accumulation_equivalence score accepted).trans (objective_equivalence score accepted)

/- Three active targets [8,2,7] are split unevenly across two bins.
A mean of their per-bin means gives 6, but the token mean is 17/3. -/
def tokenScore (e : Packing.Event) : Rat := e.target
example : src.binned.map (fun b =>
    numerator tokenScore (binEvents b) / ((binEvents b).countP active : Rat)) = [5,7] :=
  by decide +kernel
example : accumulated tokenScore src record = some (17 / 3) := by decide +kernel
example : accumulated tokenScore src record ≠ some ((5 + 7) / 2) := by decide +kernel
example : objective tokenScore {record with numItems := 4} = some (17 / 4) := by decide +kernel

/- The prompt logit predicts the first answer. Applying the mask to
the logit's own index would suppress this real prediction. -/
example : (packedEvent record 4).tokens = [3] := by decide
example : active (packedEvent record 4) = true := by decide
example : record.shiftedLabels[4]? = some 7 := by decide
example : record.shiftedLabels[5]? = some (-100) := by decide
example : check src {record with numItems := 4} = false := by decide
example : check src {record with shiftedLabels := [8,2,-100,-100,-100,9,-100]} = false := by decide

/- Even a mask intersection of one at a sample start must not allow a
preceding sample to predict the first token of this sample. -/
example : single.completionMask = [1] ∧ single.assistantMasks = [1] := by decide
example : record.shiftedLabels[2]? = some (-100) := by decide
example : record.shiftedLabels[3]? = some (-100) := by decide
def missed : Trace := {record with
  labels := [-100,8,2,4,-100,7,-100]
  shiftedLabels := [8,2,4,-100,7,-100,-100]
  numItems := 4}
example : Packing.shift missed.labels = missed.shiftedLabels := by decide
example : check src missed = false := by decide

/- Buffer equality can hide the substitution of an identical source. -/
def twice : Source := ⟨[short, short], [[0],[1]], 3⟩
def duplicate : Source := {twice with bins := [[0],[0]]}
example : plan twice = plan duplicate := by decide
example : check twice (plan twice) = true := by decide
example : check duplicate (plan twice) = false := by decide

/- Equal aggregate token counts cannot excuse overflowing a physical bin. -/
example : check {src with bins := [[1,2,0]]} record = false := by decide
example : check {src with maxLength := 3} record = false := by decide
example : check {src with bins := [[1,2], [], [0]]} record = false := by decide

def zero : Source := ⟨[single, {short with assistantMasks := [1,0,0]}], [[1,0]], 4⟩
example : check zero (plan zero) = true := by decide
example : (plan zero).numItems = 0 ∧ (plan zero).skipBackward = true := by decide
example (score : Packing.Event → Rat) : objective score (plan zero) = none := by
  rw [objective, show (plan zero).skipBackward = true by decide]
  rfl
example : check zero {plan zero with skipBackward := false} = false := by decide

end SFTTests
