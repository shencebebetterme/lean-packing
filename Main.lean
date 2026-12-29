import Lean.Data.Json
import Packing

/-!
JSON and process boundary. Only the normalized `Samples` and `Trace` enter
the model. Acceptance uses `Packing.check`, independently of diagnostics.
-/

open Lean Packing

namespace Driver

private def recordLimit := 16 * 1024 * 1024
private def top := ["samples", "batch", "trace"]
private def batchKeys := ["input_ids", "labels", "position_ids", "seq_idx",
  "cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"]
private def traceKeys := ["causal", "first_key", "shifted_labels"]

/-- This wire format uses only plain integer literals and simple field
names. Counting colons is exact after structural validation, since there
are no string values and none of the allowed names contains a colon.
It lets us reject duplicate keys even though Json.parse keeps the last. -/
private def preflight (raw : String) : Except String Nat := do
  if raw.utf8ByteSize > recordLimit then throw "record exceeds 16 MiB"
  let mut fields := 0
  let mut digits := 0
  let mut depth := 0
  for c in raw.toSlice do
    if c == ':' then fields := fields + 1
    if c == '[' || c == '{' then depth := depth + 1
    if c == ']' || c == '}' then depth := depth - 1
    if depth > 4 then throw "record nested too deeply"
    if c == '.' || (digits > 0 && (c == 'e' || c == 'E')) then
      throw "use plain integer literals"
    digits := if c.isDigit then digits + 1 else 0
    if digits > 20 then throw "integer literal exceeds 20 digits"
  return fields

private def keys (path : String) (x : Json) (allowed : List String) : Except String Unit := do
  let obj ← x.getObj?
  for (k, _) in obj.toList do
    unless allowed.contains k do throw s!"unknown field {path}{k}"
  for k in allowed do
    unless obj.contains k do throw s!"missing field {path}{k}"

private def field {α : Type} [FromJson α] (x : Json) (key : String) : Except String α :=
  (x.getObjValAs? α key).mapError (fun msg => s!"{key} ({msg})")

private def singleton {α : Type} [FromJson α] (x : Json) (key : String) :
    Except String (List α) := do
  let [row] ← field (α := List (List α)) x key
    | throw s!"{key} must have shape [1, T]"
  return row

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

def usage := "packing [FILE.json]           check one trace or JSON lines on stdin\n" ++
  "packing --plan FILE.json      build a reference trace from samples\n" ++
  "packing --emit-lean FILE.json emit a replay proof for a valid trace up to 64 tokens\n" ++
  "Exit 0 accepted, 1 mismatch or inadmissible samples, 2 malformed input, usage or I/O error."

def run : List String → IO UInt32
  | ["--help"] => do IO.println usage; return 0
  | ["--plan", path] => do runReport (← IO.FS.readFile path) true
  | ["--emit-lean", path] => do runReport (← IO.FS.readFile path) false true
  | [path] => do
    if path.startsWith "--" then IO.eprintln usage; return 2
    runReport (← IO.FS.readFile path)
  | [] => do
    let stdin ← IO.getStdin
    let mut status := 0
    let mut seen := false
    repeat
      let line ← stdin.getLine
      if line.isEmpty then break
      unless line.trimAscii.isEmpty do
        seen := true
        status := max status (← runReport line)
    unless seen do IO.eprintln "no JSON records"; return 2
    return status
  | _ => do IO.eprintln usage; return 2

end Driver

def main (args : List String) : IO UInt32 := do
  try
    Driver.run args
  catch e =>
    IO.eprintln (toString e)
    return 2
