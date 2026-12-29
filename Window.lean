import Lean.Data.Json
import Packing.Accumulation

open Lean Packing.Accumulation
namespace WindowCLI

private def readObject (x : Json) (names : List String) : Except String Unit := do
  let obj ← x.getObj?
  for k in names do
    unless obj.contains k do throw s!"missing field {k}"
  unless obj.size == names.length do throw "unexpected field"

private def top := ["world", "accumulation", "start", "total", "batches",
  "global_count", "update", "micros"]
private def micro := ["step", "rank", "targets", "count", "numerator", "denominator", "sync"]

def decode (raw : String) : Except String (Window × Observation) := do
  if raw.utf8ByteSize > 16 * 1024 * 1024 then throw "record exceeds 16 MiB"
  let mut fields := 0
  let mut digits := 0
  let mut depth := 0
  for c in raw.toSlice do
    if c == ':' then fields := fields + 1
    if c == '[' || c == '{' then depth := depth + 1
    if c == ']' || c == '}' then depth := depth - 1
    if depth > 5 then throw "record nested too deeply"
    if c == '.' || (digits > 0 && (c == 'e' || c == 'E')) then throw "use plain integer literals"
    digits := if c.isDigit then digits + 1 else 0
    if digits > 20 then throw "integer literal exceeds 20 digits"
  let j ← Json.parse raw
  readObject j top
  let rows : List (List (List (List Json))) ← j.getObjValAs? _ "batches"
  let batches ← rows.mapM fun b => b.mapM fun r => r.mapM fun
    | [id, keep] => return (← id.getNat?, ← keep.getBool?)
    | _ => throw "expected [token_id, completion]"
  let ms : List Json ← j.getObjValAs? _ "micros"
  if fields != top.length + ms.length * micro.length then throw "duplicate fields"
  let micros ← ms.mapM fun m => do
    readObject m micro
    return Micro.mk (← m.getObjValAs? _ "step") (← m.getObjValAs? _ "rank")
      (← m.getObjValAs? _ "targets") (← m.getObjValAs? _ "count")
      (← m.getObjValAs? _ "numerator") (← m.getObjValAs? _ "denominator") (← m.getObjValAs? _ "sync")
  return (⟨← j.getObjValAs? _ "world", ← j.getObjValAs? _ "accumulation", ← j.getObjValAs? _ "start",
    ← j.getObjValAs? _ "total", batches⟩,
    ⟨← j.getObjValAs? _ "global_count", ← j.getObjValAs? _ "update", micros⟩)

private def error (msg : String) := Json.mkObj [("valid", false), ("error", msg)]

def diagnose (w : Window) (o : Observation) : Json := Id.run do
  unless valid w do return error "invalid_schedule"
  let ref := plan w
  let mismatch := fun (field : String) (actual expected index : Json) => Json.mkObj [
    ("valid", false), ("error", "mismatch"), ("field", field),
    ("actual", actual), ("expected", expected), ("micro", index)]
  if o.globalCount != ref.globalCount then
    return mismatch "global_count" o.globalCount ref.globalCount .null
  if o.update != ref.update then return mismatch "update" o.update ref.update .null
  if o.micros.length != ref.micros.length then
    return mismatch "micros.length" o.micros.length ref.micros.length .null
  for a in o.micros, b in ref.micros, i in [:o.micros.length] do
    if a.step != b.step then return mismatch "step" a.step b.step i
    if a.rank != b.rank then return mismatch "rank" a.rank b.rank i
    if a.targets != b.targets then return mismatch "targets" (toJson a.targets) (toJson b.targets) i
    if a.count != b.count then return mismatch "count" a.count b.count i
    if a.numerator != b.numerator then return mismatch "numerator" a.numerator b.numerator i
    if a.denominator != b.denominator then return mismatch "denominator" a.denominator b.denominator i
    if a.sync != b.sync then return mismatch "sync" a.sync b.sync i
  return error "mismatch"

def replay (w : Window) (o : Observation) : String :=
  "import Packing.Accumulation\nopen Packing.Accumulation\nnamespace Replay\n" ++
  "set_option maxRecDepth 8192\nset_option maxHeartbeats 4000000\n" ++
  "def source : Window :=\n  " ++ (reprStr w).replace "\n" "\n  " ++ "\n" ++
  "def observed : Observation :=\n  " ++ (reprStr o).replace "\n" "\n  " ++ "\n" ++
  "theorem accepted : check source observed = true := by decide\n" ++
  "theorem equivalent (f : Contribution) : distributed source observed f = reference source f :=\n" ++
  "  normalized accepted f\n#print axioms equivalent\nend Replay\n"

def run (path : String) (emit : Bool) : IO UInt32 := do
  let report := fun (j : Json) => if emit then IO.eprintln j.compress else IO.println j.compress
  match decode (← IO.FS.readFile path) with
  | .error msg => report (error msg); return 2
  | .ok (w,o) =>
    unless check w o do report (diagnose w o); return 1
    if emit then
      if w.batches.length > 16 || w.batches.flatten.length > 64 ||
          w.batches.flatten.flatten.length > 64 then
        report (error "proof limit: 16 microbatches, 64 samples and 64 tokens")
        return 2
      IO.print (replay w o)
    else
      report (Json.mkObj [("valid", true), ("global_count", o.globalCount), ("update", o.update),
        ("steps", size w), ("world", w.world)])
    return 0

end WindowCLI

def main (args : List String) : IO UInt32 := do
  let usage := "window [--emit-lean] FILE.json"
  try
    match args with
    | ["--help"] => IO.println usage; return 0
    | ["--emit-lean", path] => WindowCLI.run path true
    | [path] => WindowCLI.run path false
    | _ => IO.eprintln usage; return 2
  catch e =>
    IO.eprintln (toString e)
    return 2
