import Packing.Wire
import Packing.SFT.Equivalence

/-! Typed SFT capture interchange shared by the command line and Lean callers. -/

namespace Packing.SFT

open Lean Packing.Wire

private def sourceFields := ["samples", "bins", "max_length"]
private def rowFields := ["input_ids", "completion_mask", "assistant_masks"]
private def batchFields := ["input_ids", "labels", "position_ids"]
private def traceFields := ["first_key", "shifted_labels", "num_items_in_batch", "skip_backward"]

private def sample (j : Json) : Except String Sample := do
  keys "sample." j rowFields
  return ⟨← field j "input_ids", ← field j "completion_mask", ← field j "assistant_masks"⟩

private def readSource (raw : String) (planning : Bool) :
    Except String (Source × Json) := do
  let count ← preflight raw
  let j ← Json.parse raw
  let allowed := if planning then sourceFields else sourceFields ++ ["batch", "trace"]
  keys "" j allowed
  let samples ← (← field (α := List Json) j "samples").mapM sample
  let src : Source := ⟨samples, ← field j "bins", ← field j "max_length"⟩
  let expected := allowed.length + rowFields.length * samples.length
  let extra := if planning then 0 else batchFields.length + traceFields.length
  if count != expected + extra then throw "duplicate, missing or unexpected fields"
  return (src, j)

/-- Decode a source-only request for reference planning. -/
def decodeSource (raw : String) : Except String Source := do
  return (← readSource raw true).1

/-- Strict structural decoder. Pass both returned values to `check` for
the semantic judgement, including order, masks and the denominator. -/
def decode (raw : String) : Except String (Source × Trace) := do
  let (src, j) ← readSource raw false
  let b ← j.getObjVal? "batch"
  let t ← j.getObjVal? "trace"
  keys "batch." b batchFields
  keys "trace." t traceFields
  return (src, ⟨← singleton b "input_ids", ← singleton b "labels",
    ← singleton b "position_ids", ← field t "first_key", ← field t "shifted_labels",
    ← field t "num_items_in_batch", ← field t "skip_backward"⟩)

def encode (src : Source) (t : Trace) : Json := Json.mkObj [
  ("samples", toJson (src.samples.map fun x => Json.mkObj [
    ("input_ids", toJson x.inputIds), ("completion_mask", toJson x.completionMask),
    ("assistant_masks", toJson x.assistantMasks)])),
  ("bins", toJson src.bins), ("max_length", toJson src.maxLength),
  ("batch", Json.mkObj [("input_ids", toJson [t.inputIds]), ("labels", toJson [t.labels]),
    ("position_ids", toJson [t.positionIds])]),
  ("trace", Json.mkObj [("first_key", toJson t.firstKey),
    ("shifted_labels", toJson t.shiftedLabels), ("num_items_in_batch", toJson t.numItems),
    ("skip_backward", toJson t.skipBackward)])]

end Packing.SFT
