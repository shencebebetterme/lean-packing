import Lean.Data.Json
import Packing

/-!
JSON and process boundary. Acceptance uses the typed `Packing.check` or
`Packing.SFT.check`, independently of diagnostics.
-/

open Lean Packing

namespace Driver

open Packing.Wire

private def top := ["samples", "batch", "trace"]
private def batchKeys := ["input_ids", "labels", "position_ids", "seq_idx",
  "cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"]
private def traceKeys := ["causal", "first_key", "shifted_labels"]

def decode (raw : String) (planning : Bool) : Except String (Samples × Option Trace) := do
  let count ← preflight raw
  let x ← Json.parse raw
  keys "" x (if planning then ["samples"] else top)
  let rows : Samples ← field x "samples"
  if planning then
    if count != 1 then throw "duplicate fields"
    return (rows, none)
  let b ← x.getObjVal? "batch"
  let t ← x.getObjVal? "trace"
  keys "batch." b batchKeys
  keys "trace." t traceKeys
  if count != top.length + batchKeys.length + traceKeys.length then throw "duplicate fields"
  return (rows, some ⟨← singleton b "input_ids", ← singleton b "labels",
    ← singleton b "position_ids", ← singleton b "seq_idx", ← field b "cu_seq_lens_q",
    ← field b "cu_seq_lens_k", ← field b "max_length_q", ← field b "max_length_k",
    ← field t "causal", ← field t "first_key", ← field t "shifted_labels"⟩)

def encode (rows : Samples) (t : Trace) : Json := Json.mkObj [
  ("samples", toJson rows),
  ("batch", Json.mkObj [("input_ids", toJson [t.inputIds]), ("labels", toJson [t.labels]),
    ("position_ids", toJson [t.positionIds]), ("seq_idx", toJson [t.seqIdx]),
    ("cu_seq_lens_q", toJson t.cuQ), ("cu_seq_lens_k", toJson t.cuK),
    ("max_length_q", toJson t.maxQ), ("max_length_k", toJson t.maxK)]),
  ("trace", Json.mkObj [("causal", toJson t.causal), ("first_key", toJson t.firstKey),
    ("shifted_labels", toJson t.shiftedLabels)])]

private def reject (code : String) (fields : List (String × Json) := []) :=
  Json.mkObj (("valid", toJson false) :: ("error", toJson code) :: fields)

private def badRows (rows : Samples) : Json := Id.run do
  if rows.isEmpty then return reject "empty_batch"
  if let some i := rows.findIdx? (·.isEmpty) then
    return reject "empty_sample" [("sample", i)]
  if (lengths rows).sum > maxI32 then return reject "total_exceeds_int32"
  return reject "id_exceeds_int64" [("index", toJson (rows.flatten.findIdx (· > maxI64)))]

private def difference {α : Type} [BEq α] [ToJson α] (name : String)
    (got expected : List α) : Option Json :=
  let rec loop (i : Nat) (xs ys : List α) : Option Json :=
    match xs, ys with
    | [], [] => none
    | x :: xs', y :: ys' =>
        if x == y then loop (i+1) xs' ys'
        else some (reject "mismatch" [("field", name), ("index", i),
          ("expected", toJson y), ("actual", toJson x)])
    | _, _ => some (reject "length" [("field", name), ("index", i),
        ("expected", toJson (i + ys.length)), ("actual", toJson (i + xs.length))])
  loop 0 got expected

private def scalar {α : Type} [BEq α] [ToJson α] (name : String)
    (got expected : α) : Option Json :=
  if got == expected then none else some (reject "mismatch" [
    ("field", name), ("expected", toJson expected), ("actual", toJson got)])

def diagnosis (rows : Samples) (t : Trace) : Json := Id.run do
  unless validInput rows do return badRows rows
  let ref := plan rows
  let fault :=
    difference "batch.input_ids" t.inputIds ref.inputIds <|>
    difference "batch.cu_seq_lens_q" t.cuQ ref.cuQ <|>
    difference "batch.cu_seq_lens_k" t.cuK ref.cuK <|>
    scalar "batch.max_length_q" t.maxQ ref.maxQ <|>
    scalar "batch.max_length_k" t.maxK ref.maxK <|>
    difference "batch.position_ids" t.positionIds ref.positionIds <|>
    difference "batch.seq_idx" t.seqIdx ref.seqIdx <|>
    difference "batch.labels" t.labels ref.labels <|>
    scalar "trace.causal" t.causal ref.causal <|>
    difference "trace.first_key" t.firstKey ref.firstKey <|>
    difference "trace.shifted_labels" t.shiftedLabels ref.shiftedLabels
  return fault.getD (reject "mismatch")

private def accepted (rows : Samples) (t : Trace) : Json :=
  let n := supervised t.shiftedLabels
  Json.mkObj [("valid", toJson true), ("samples", toJson rows.length),
    ("tokens", toJson t.inputIds.length), ("supervised", toJson n),
    ("empty_loss", toJson (n == 0)), ("cu_seqlens", toJson t.cuQ)]

/-- Replay the concrete observed values, never a reference generated from rows. -/
def replay (rows : Samples) (t : Trace) : String :=
  "import Packing\nopen Packing\n\nnamespace Replay\n\n" ++
  "def samples : Samples :=\n  " ++ (reprStr rows).replace "\n" "\n  " ++ "\n\n" ++
  "def observed : Trace :=\n  " ++ (reprStr t).replace "\n" "\n  " ++ "\n\n" ++
  "theorem accepted : check samples observed = true := by decide\n\n" ++
  "theorem equivalent : packedEvents observed = (samples.map independentEvents).flatten :=\n" ++
  "  packing_equivalence accepted\n\n#print axioms equivalent\n\nend Replay\n"

private def runReport (raw : String) (planning := false) (emit := false) : IO UInt32 := do
  let failWith := fun (j : Json) => if emit then IO.eprintln j.compress else IO.println j.compress
  match decode raw planning with
  | .error msg =>
    failWith (reject "input" [("detail", msg)])
    return 2
  | .ok (rows, none) =>
    unless validInput rows do
      failWith (badRows rows)
      return 1
    let output := (encode rows (plan rows)).compress
    if output.utf8ByteSize + 1 > recordLimit then
      failWith (reject "planned_record_exceeds_16_MiB")
      return 2
    IO.println output
    return 0
  | .ok (rows, some t) =>
    unless Packing.check rows t do
      failWith (diagnosis rows t)
      return 1
    if emit then
      if t.inputIds.length > 64 then
        failWith (reject "replay_limit_64_tokens")
        return 2
      IO.print (replay rows t)
    else
      IO.println (accepted rows t).compress
    return 0

namespace Selective

private def badSource (src : SFT.Source) : Json := Id.run do
  let rows := SFT.ids src.samples
  unless validInput rows do return badRows rows
  if src.maxLength == 0 || src.maxLength > maxI32 then
    return reject "invalid_max_length" [("actual", src.maxLength)]
  for x in src.samples, i in [:src.samples.length] do
    for (name, mask) in [("completion_mask", x.completionMask), ("assistant_masks", x.assistantMasks)] do
      if mask.length != x.inputIds.length then
        return reject "mask_length" [("sample", i), ("field", name),
          ("expected", x.inputIds.length), ("actual", mask.length)]
      if let some p := mask.findIdx? (· > 1) then
        return reject "mask_not_binary" [("sample", i), ("field", name), ("position", p)]
    if x.inputIds.length > src.maxLength then
      return reject "sample_too_long" [("sample", i), ("max_length", src.maxLength),
        ("tokens", x.inputIds.length)]
  let table := src.samples.toArray
  let mut seen := Array.replicate src.samples.length false
  for b in src.bins, j in [:src.bins.length] do
    if b.isEmpty then return reject "empty_bin" [("bin", j)]
    let mut tokens := 0
    for i in b do
      let location := [("bin", toJson j), ("sample", toJson i)]
      let some x := table[i]? | return reject "unknown_sample" location
      if seen[i]?.getD false then return reject "duplicate_sample" location
      seen := seen.setIfInBounds i true
      tokens := tokens + x.inputIds.length
      if tokens > src.maxLength then
        return reject "bin_overflow" (location ++ [("max_length", toJson src.maxLength), ("tokens", toJson tokens)])
  if let some missing := seen.findIdx? (!·) then return reject "missing_sample" [("sample", missing)]
  return reject "invalid_source"

private def locate (src : SFT.Source) (detail : Json) : Json := Id.run do
  let .ok i := (detail.getObjValD "index").getNat? | return detail
  let table := src.samples.toArray
  let mut offset := 0
  for b in src.bins, j in [:src.bins.length] do
    for s in b do
      let some x := table[s]? | return detail
      if i < offset + x.inputIds.length then
        let tagged := (detail.setObjVal! "bin" j).setObjVal! "sample" s
        return tagged.setObjVal! "position" (i - offset : Nat)
      offset := offset + x.inputIds.length
  return detail

def diagnosis (src : SFT.Source) (t : SFT.Trace) : Json := Id.run do
  unless SFT.validSource src do return badSource src
  let ref := SFT.plan src
  let fault :=
    difference "batch.input_ids" t.inputIds ref.inputIds <|>
    difference "batch.position_ids" t.positionIds ref.positionIds <|>
    difference "batch.labels" t.labels ref.labels <|>
    difference "trace.first_key" t.firstKey ref.firstKey <|>
    difference "trace.shifted_labels" t.shiftedLabels ref.shiftedLabels <|>
    scalar "trace.num_items_in_batch" t.numItems ref.numItems <|>
    scalar "trace.skip_backward" t.skipBackward ref.skipBackward
  return locate src (fault.getD (reject "mismatch"))

def accepted (src : SFT.Source) (t : SFT.Trace) : Json := Json.mkObj [
  ("valid", toJson true), ("samples", toJson src.samples.length), ("order", toJson src.order),
  ("tokens", toJson t.inputIds.length), ("supervised", toJson t.numItems),
  ("empty_loss", toJson t.skipBackward), ("cu_seqlens", toJson (cu src.ns)),
  ("bin_supervised", toJson (SFT.binSupervised src))]

def replay (src : SFT.Source) (t : SFT.Trace) : String :=
  "import Packing.SFT\nopen Packing.SFT\n\nnamespace SFTReplay\n\n" ++
  "def src : Source :=\n  " ++ (reprStr src).replace "\n" "\n  " ++ "\n\n" ++
  "def observed : Trace :=\n  " ++ (reprStr t).replace "\n" "\n  " ++ "\n\n" ++
  "theorem accepted : check src observed = true := by decide\n\n" ++
  "theorem equivalent : packedEvents observed = (src.ordered.map sampleEvents).flatten :=\n" ++
  "  packing_equivalence accepted\n\n" ++
  "theorem mask (q k : Nat) : Packing.Visible observed.firstKey q k ↔\n" ++
  "    InferredVisible observed.positionIds q k := checked_visible_iff_inferred accepted q k\n\n" ++
  "theorem mean (score : Packing.Event → Rat) :\n" ++
  "    accumulated score src observed = independentMean score src.samples :=\n" ++
  "  (accumulation_equivalence score accepted).trans (objective_equivalence score accepted)\n\n" ++
  "#print axioms equivalent\n#print axioms mask\n#print axioms mean\n\nend SFTReplay\n"

def runReport (raw : String) (planning := false) (emit := false) : IO UInt32 := do
  let failWith := fun (j : Json) => if emit then IO.eprintln j.compress else IO.println j.compress
  let request := if planning then (SFT.decodeSource raw).map (·, none)
    else (SFT.decode raw).map (fun (src, t) => (src, some t))
  match request with
  | .error msg =>
    failWith (reject "input" [("detail", msg)])
    return 2
  | .ok (src, none) =>
    unless SFT.validSource src do
      failWith (badSource src)
      return 1
    let output := (SFT.encode src (SFT.plan src)).compress
    if output.utf8ByteSize + 1 > recordLimit then
      failWith (reject "planned_record_exceeds_16_MiB")
      return 2
    IO.println output
    return 0
  | .ok (src, some t) =>
    unless SFT.check src t do
      failWith (diagnosis src t)
      return 1
    if emit then
      if t.inputIds.length > 64 then
        failWith (reject "replay_limit_64_tokens")
        return 2
      IO.print (replay src t)
    else
      IO.println (accepted src t).compress
    return 0

end Selective

private def stream (report : String → IO UInt32) : IO UInt32 := do
  let stdin ← IO.getStdin
  let mut status := 0
  let mut seen := false
  repeat
    let line ← stdin.getLine
    if line.isEmpty then break
    unless line.trimAscii.isEmpty do
      seen := true
      status := max status (← report line)
  unless seen do IO.eprintln "no JSON records"; return 2
  return status

def usage := "packing [FILE.json]           check one trace or JSON lines on stdin\n" ++
  "packing --plan FILE.json      build a reference trace from samples\n" ++
  "packing --emit-lean FILE.json emit a replay proof for a valid trace up to 64 tokens\n" ++
  "packing --sft [FILE.json]      check an SFT trace or JSON lines on stdin\n" ++
  "packing --plan-sft [FILE.json] plan from samples, bins and max_length\n" ++
  "packing --emit-sft-lean FILE.json  emit an SFT replay for up to 64 tokens\n" ++
  "Exit 0 accepted, 1 mismatch or inadmissible samples, 2 malformed input, usage or I/O error."

def run : List String → IO UInt32
  | ["--help"] => do IO.println usage; return 0
  | ["--plan", path] => do runReport (← IO.FS.readFile path) true
  | ["--emit-lean", path] => do runReport (← IO.FS.readFile path) false true
  | ["--sft", path] => do Selective.runReport (← IO.FS.readFile path)
  | ["--sft"] => stream (fun line => Selective.runReport line)
  | ["--plan-sft", path] => do Selective.runReport (← IO.FS.readFile path) true
  | ["--plan-sft"] => stream (fun line => Selective.runReport line true)
  | ["--emit-sft-lean", path] => do Selective.runReport (← IO.FS.readFile path) false true
  | [path] => do
    if path.startsWith "--" then IO.eprintln usage; return 2
    runReport (← IO.FS.readFile path)
  | [] => stream (fun line => runReport line)
  | _ => do IO.eprintln usage; return 2

end Driver

def main (args : List String) : IO UInt32 := do
  try
    Driver.run args
  catch e =>
    IO.eprintln (toString e)
    return 2
