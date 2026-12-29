import Packing

open Packing

namespace Tests

def samples : Samples := [[11,12,13], [21], [31,32]]
def good := plan samples

example : check samples good = true := by decide
example : good.cuQ = [0,3,4,6] := by decide
example : good.positionIds = [0,1,2,0,0,1] := by decide
example : good.labels = [-100,12,13,-100,-100,32] := by decide
example : good.shiftedLabels = [12,13,-100,-100,32,-100] := by decide
example : supervised good.shiftedLabels = 3 := by decide
example : packedEvents good = (samples.map independentEvents).flatten :=
  packing_equivalence (by decide)

/- A global triangle still leaks even when every position ID resets correctly. -/
def leaky := {good with firstKey := [0,0,0,0,0,0]}

example : good.positionIds = leaky.positionIds := rfl
example : Visible leaky.firstKey 3 2 := ⟨0, rfl, by decide, by decide⟩
example : ¬ Visible good.firstKey 3 2 := by
  intro leak
  have eq : good.firstKey[3]? = some 3 := by decide
  obtain ⟨l, hl, low, _⟩ := leak
  have := Option.some.inj (hl.symm.trans eq)
  omega
example : (packedEvent leaky 3).tokens = [11,12,13,21] := by decide
example : (packedEvent good 3).tokens = [21] := by decide
example : check samples leaky = false := by decide

/- Both the unshifted and shifted arrays agree internally. Failing to
mask token 21 makes logit 2 train on the next sample anyway. -/
def missed := {good with
  labels := [-100,12,13,21,-100,32]
  shiftedLabels := [12,13,21,-100,32,-100]}

example : missed.shiftedLabels = shift missed.labels := by decide
example : missed.shiftedLabels[2]? = some 21 := by decide
example : missed.seqIdx[2]? ≠ missed.seqIdx[3]? := by decide
example : check samples missed = false := by decide
example : check samples {good with shiftedLabels := good.labels} = false := by decide

/- Preserving flattened input does not attest to the original samples. -/
def merged := plan [[11,12,13,21], [31,32]]
example : merged.inputIds = good.inputIds := by decide
example : check samples merged = false := by decide

/- A singleton is valid and has one ignored prediction. Empty inputs fail. -/
example : check [[4],[4]] (plan [[4],[4]]) = true := by decide
example : supervised (plan [[4],[4]]).shiftedLabels = 0 := by decide
example : check [] (plan []) = false := by decide
example : check [[4],[],[5]] (plan [[4],[],[5]]) = false := by decide
example : validInput [[9223372036854775808]] = false := by decide

end Tests
