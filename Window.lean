import Lean.Data.Json
import Packing.Measured
import Packing.SFT.Json
import Packing.SFT.Distributed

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

private def readWindow (j : Json) : Except String (Window × Observation) := do
  readObject j top
  let rows : List (List (List (List Json))) ← j.getObjValAs? _ "batches"
  let batches ← rows.mapM fun b => b.mapM fun r => r.mapM fun
    | [id, keep] => return (← id.getNat?, ← keep.getBool?)
    | _ => throw "expected [token_id, completion]"
  let ms : List Json ← j.getObjValAs? _ "micros"
  let micros ← ms.mapM fun m => do
    readObject m micro
    return Micro.mk (← m.getObjValAs? _ "step") (← m.getObjValAs? _ "rank")
      (← m.getObjValAs? _ "targets") (← m.getObjValAs? _ "count")
      (← m.getObjValAs? _ "numerator") (← m.getObjValAs? _ "denominator") (← m.getObjValAs? _ "sync")
  return (⟨← j.getObjValAs? _ "world", ← j.getObjValAs? _ "accumulation", ← j.getObjValAs? _ "start",
    ← j.getObjValAs? _ "total", batches⟩,
    ⟨← j.getObjValAs? _ "global_count", ← j.getObjValAs? _ "update", micros⟩)

def decode (raw : String) : Except String (Window × Observation) := do
  let fields ← Packing.Wire.preflight raw 5
  let (w,o) ← readWindow (← Json.parse raw)
  if fields != top.length + o.micros.length * micro.length then throw "duplicate fields"
  return (w,o)

private def probeFields := ["weight_bits", "locals", "single", "ranks"]
private def localFields := ["input_ids", "labels", "values", "after_backward"]
private def rankFields := ["rank", "values"]

def decodeMeasured (raw : String) : Except String (Window × Observation × Packing.Measured.Probe) := do
  let fields ← Packing.Wire.preflight raw 6
  let j ← Json.parse raw
  readObject j ["window", "probe"]
  let (w,o) ← readWindow (← j.getObjVal? "window")
  let p ← j.getObjVal? "probe"
  readObject p probeFields
  let ls : List Json ← p.getObjValAs? _ "locals"
  let rs : List Json ← p.getObjValAs? _ "ranks"
  let expected := 2 + top.length + o.micros.length * micro.length + probeFields.length +
    ls.length * localFields.length + rs.length * rankFields.length
  if fields != expected then throw "duplicate fields"
  let readings ← ls.mapM fun l => do
    readObject l localFields
    return Packing.Measured.Local.mk (← l.getObjValAs? _ "input_ids") (← l.getObjValAs? _ "labels")
      (← l.getObjValAs? _ "values") (← l.getObjValAs? _ "after_backward")
  let ranks ← rs.mapM fun r => do
    readObject r rankFields
    return Packing.Measured.Rank.mk (← r.getObjValAs? _ "rank") (← r.getObjValAs? _ "values")
  return (w, o, ⟨← p.getObjValAs? _ "weight_bits", readings, ← p.getObjValAs? _ "single", ranks⟩)

/-- A reversible commitment to input bytes, including whitespace. The verifier
regenerates the whole file and compares it as bytes, never running supplied code. -/
private def bindBytes (raw : String) : String := Id.run do
  let mut s := "-- JSON UTF-8 bytes in hex"
  let mut i := 0
  for b in raw.toUTF8 do
    if i % 64 == 0 then s := s ++ "\n-- "
    s := (s.push (b.toNat / 16).digitChar).push (b.toNat % 16).digitChar
    i := i + 1
  return s ++ "\n"

private def readRaw (path : String) : IO String := do
  let bytes ← IO.FS.readBinFile path
  let some s := String.fromUTF8? bytes | throw (IO.userError "invalid UTF-8")
  return s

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
  let raw ← readRaw path
  match decode raw with
  | .error msg => report (error msg); return 2
  | .ok (w,o) =>
    unless check w o do report (diagnose w o); return 1
    if emit then
      if w.batches.length > 16 || w.batches.flatten.length > 64 ||
          w.batches.flatten.flatten.length > 64 then
        report (error "proof limit: 16 microbatches, 64 samples and 64 tokens")
        return 2
      IO.print (bindBytes raw ++ replay w o)
    else
      report (Json.mkObj [("valid", true), ("global_count", o.globalCount), ("update", o.update),
        ("steps", size w), ("world", w.world)])
    return 0

private def joinedReplay (src : Packing.SFT.Source) (t : Packing.SFT.Trace)
    (w : Window) (o : Observation) : String :=
  let decl := fun name typeName value =>
    "def " ++ name ++ " : " ++ typeName ++ " :=\n  " ++
    (value : String).replace "\n" "\n  " ++ "\n"
  "import Packing.SFT.Distributed\nopen Packing Packing.Accumulation\nnamespace JoinedReplay\n" ++
  "set_option maxRecDepth 8192\nset_option maxHeartbeats 4000000\n" ++
  decl "src" "SFT.Source" (reprStr src) ++ decl "sft" "SFT.Trace" (reprStr t) ++
  decl "window" "Window" (reprStr w) ++ decl "ddp" "Observation" (reprStr o) ++
  "theorem accepted : SFT.checkWindow src sft window ddp = true := by decide\n" ++
  "theorem aligned : (ddp.micros.map Micro.targets).flatten = sft.shiftedLabels :=\n" ++
  "  SFT.window_targets accepted\n" ++
  "theorem normalizedLoss (f : Contribution) : distributed window ddp f = reference window f :=\n" ++
  "  (SFT.window_equivalence accepted).2.2.2.2 f\n" ++
  "theorem endToEnd (score : Event → Rat) :\n" ++
  "    distributed window ddp (SFT.contribution src sft window score) =\n" ++
  "      SFT.independentMean score src.samples := SFT.distributed_equivalence score accepted\n" ++
  "#print axioms aligned\n#print axioms normalizedLoss\n#print axioms endToEnd\nend JoinedReplay\n"

/-- Both traces must pass their own checker and refer to identical ordered bins. -/
def runJoined (sftPath windowPath : String) (emit : Bool) : IO UInt32 := do
  let report := fun (j : Json) => if emit then IO.eprintln j.compress else IO.println j.compress
  let sftRaw ← readRaw sftPath
  let windowRaw ← readRaw windowPath
  let .ok (src, t) := Packing.SFT.decode sftRaw
    | report (error "malformed_sft"); return 2
  let .ok (w, o) := decode windowRaw
    | report (error "malformed_window"); return 2
  unless Packing.SFT.checkWindow src t w o do
    unless Packing.SFT.check src t do report (error "invalid_sft"); return 1
    unless check w o do report (diagnose w o); return 1
    let expected := src.batches
    let i := (List.zipWith (· == ·) w.batches expected).findIdx (!·)
    report (Json.mkObj [("valid", false), ("error", "source_mismatch"), ("micro", i)])
    return 1
  if emit then
    if w.batches.length > 16 || t.inputIds.length > 64 then
      report (error "joined proof limit: 16 microbatches and 64 tokens")
      return 2
    IO.print (bindBytes sftRaw ++ bindBytes windowRaw ++ joinedReplay src t w o)
  else
    report (Json.mkObj [("valid", true), ("global_count", o.globalCount), ("update", o.update),
      ("steps", size w), ("world", w.world),
      ("bin_supervised", toJson (Packing.SFT.binSupervised src))])
  return 0

open Packing.Measured in
private def diagnoseMeasured (w : Window) (o : Observation) (p : Probe) : Json := Id.run do
  unless Packing.Accumulation.check w o do return diagnose w o
  let fail := fun (field : String) (index : Json) => Json.mkObj [
    ("valid", false), ("error", "mismatch"), ("field", field), ("index", index)]
  let badValue := fun (field : String) (index : Json) (k : Nat) (v n : Int) (d : Nat) =>
    Json.mkObj [("valid", false), ("error", "mismatch"), ("field", field), ("index", index),
      ("coordinate", k), ("actual", v), ("expected_numerator", n), ("denominator", d)]
  if p.weightBits != weights then return fail "weight_bits" .null
  if p.locals.length != o.micros.length then return fail "locals.length" .null
  if p.ranks.map Rank.rank != List.range w.world then return fail "ranks.rank" .null
  let width := if o.update then 65 else 0
  for m in o.micros, l in p.locals, i in [:p.locals.length] do
    let b := batchAt w m.step m.rank
    if l.inputIds != inputs b || !l.inputIds.all (· < 8) then return fail "input_ids" i
    if l.labels != rawLabels b then return fail "labels" i
    if Packing.shift l.labels != m.targets then return fail "targets" i
    if l.values.length != width then return fail "locals.values.length" i
    for v in l.values, k in [:width] do
      let n := (localTerms k l.inputIds m.targets).sum * m.numerator
      if v * m.denominator != n then return badValue "locals.values" i k v n m.denominator
  for vs in p.single :: p.ranks.map Rank.values, i in [:p.ranks.length + 1] do
    let field := if i == 0 then "single" else "ranks.values"
    let idx := if i == 0 then Json.null else toJson (i-1)
    if vs.length != width then return fail (field ++ ".length") idx
    for v in vs, k in [:width] do
      let n := (p.locals.map fun l => coordinate l.values k).sum
      if v * w.world != n then return badValue field idx k v n w.world
  for l in p.locals, i in [:p.locals.length] do
    if l.afterBackward != expectedAfter w o p i l then return fail "after_backward" i
  return error "mismatch"

private def measuredReplay (w : Window) (o : Observation) (p : Packing.Measured.Probe) : String :=
  let decl := fun name typeName value =>
    "def " ++ name ++ " : " ++ typeName ++ " :=\n  " ++
    (value : String).replace "\n" "\n  " ++ "\n"
  "import Packing.Measured\nopen Packing Packing.Accumulation\nnamespace MeasuredReplay\n" ++
  "set_option maxRecDepth 16384\nset_option maxHeartbeats 12000000\n" ++
  decl "source" "Window" (reprStr w) ++ decl "observed" "Observation" (reprStr o) ++
  decl "probe" "Measured.Probe" (reprStr p) ++
  "theorem accepted : Measured.check source observed probe = true := by decide\n" ++
  "theorem equivalent (f : Contribution) : distributed source observed f = reference source f :=\n" ++
  "  normalized (Measured.accepted accepted) f\n" ++
  "theorem coverage : probe.ranks.map Measured.Rank.rank = List.range source.world :=\n" ++
  "  Measured.rank_coverage accepted\n" ++
  "theorem backward {l : Measured.Local} {i : Nat} (atStep : probe.locals[i]? = some l) :\n" ++
  "    l.afterBackward = Measured.expectedAfter source observed probe i l :=\n" ++
  "  Measured.after_backward accepted atStep\n" ++
  (if o.update then
    "theorem measured {xs : List Int} (seen : xs = probe.single ∨ ∃ r ∈ probe.ranks, xs = r.values)\n" ++
    "    {k : Nat} (hk : k < 65) : xs.length = 65 ∧\n" ++
    "    distributed source observed (Measured.contribution source k) =\n" ++
    "      some (Measured.coordinate xs k : Rat) ∧\n" ++
    "    reference source (Measured.contribution source k) = some (Measured.coordinate xs k : Rat) :=\n" ++
    "  Measured.measured_mean accepted (by decide) seen hk\n" ++
    "theorem sourceMean {xs : List Int} (seen : xs = probe.single ∨ ∃ r ∈ probe.ranks, xs = r.values)\n" ++
    "    {k : Nat} (hk : k < 65) : 0 < (Measured.sourceScores source k).length ∧\n" ++
    "    (Measured.sourceScores source k).sum / ((Measured.sourceScores source k).length : Rat) =\n" ++
    "      (Measured.coordinate xs k : Rat) := Measured.source_mean accepted (by decide) seen hk\n" ++
    "#print axioms sourceMean\n"
   else
    "theorem measured : tokens source = 0 ∧ probe.single = [] ∧\n" ++
    "    (∀ r ∈ probe.ranks, r.values = []) ∧ ∀ f, reference source f = none :=\n" ++
    "  Measured.skipped accepted (by decide)\n") ++
  "#print axioms equivalent\n#print axioms measured\nend MeasuredReplay\n"

def runMeasured (path : String) (emit : Bool) : IO UInt32 := do
  let report := fun (j : Json) => if emit then IO.eprintln j.compress else IO.println j.compress
  let raw ← readRaw path
  match decodeMeasured raw with
  | .error msg => report (error msg); return 2
  | .ok (w,o,p) =>
    unless Packing.Measured.check w o p do report (diagnoseMeasured w o p); return 1
    if emit then
      if w.batches.length > 16 || w.batches.flatten.length > 64 ||
          w.batches.flatten.flatten.length > 64 then
        report (error "proof limit: 16 microbatches, 64 samples and 64 tokens")
        return 2
      IO.print (bindBytes raw ++ measuredReplay w o p)
    else
      report (Json.mkObj [("valid", true), ("global_count", o.globalCount), ("update", o.update),
        ("steps", size w), ("world", w.world), ("gradient_entries", if o.update then 64 else 0),
        ("scale", Packing.Measured.scale)])
    return 0

end WindowCLI

def main (args : List String) : IO UInt32 := do
  let usage := "window [--emit-lean] [--measured | --sft SFT.json] WINDOW.json"
  try
    match args with
    | ["--help"] => IO.println usage; return 0
    | ["--emit-lean", "--measured", path] => WindowCLI.runMeasured path true
    | ["--measured", path] => WindowCLI.runMeasured path false
    | ["--emit-lean", "--sft", sft, path] => WindowCLI.runJoined sft path true
    | ["--sft", sft, path] => WindowCLI.runJoined sft path false
    | ["--emit-lean", path] => WindowCLI.run path true
    | [path] => WindowCLI.run path false
    | _ => IO.eprintln usage; return 2
  catch e =>
    IO.eprintln (toString e)
    return 2
