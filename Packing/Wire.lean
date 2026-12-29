import Lean.Data.Json

/-! Shared constraints of the dense and selective packing JSON records. -/

namespace Packing.Wire

open Lean

def recordLimit := 16 * 1024 * 1024

/-- This wire format uses only plain integer literals and simple field
names. Counting colons is exact after structural validation, since there
are no string values and none of the allowed names contains a colon.
It lets us reject duplicate keys even though Json.parse keeps the last. -/
def preflight (raw : String) (maxDepth : Nat := 4) : Except String Nat := do
  if raw.utf8ByteSize > recordLimit then throw "record exceeds 16 MiB"
  let mut fields := 0
  let mut digits := 0
  let mut depth := 0
  for c in raw.toSlice do
    if c == ':' then fields := fields + 1
    if c == '[' || c == '{' then depth := depth + 1
    if c == ']' || c == '}' then depth := depth - 1
    if depth > maxDepth then throw "record nested too deeply"
    if c == '.' || (digits > 0 && (c == 'e' || c == 'E')) then
      throw "use plain integer literals"
    digits := if c.isDigit then digits + 1 else 0
    if digits > 20 then throw "integer literal exceeds 20 digits"
  return fields

def keys (path : String) (x : Json) (allowed : List String) : Except String Unit := do
  let obj ← x.getObj?
  for (k, _) in obj.toList do
    unless allowed.contains k do throw s!"unknown field {path}{k}"
  for k in allowed do
    unless obj.contains k do throw s!"missing field {path}{k}"

def field {α : Type} [FromJson α] (x : Json) (key : String) : Except String α :=
  (x.getObjValAs? α key).mapError (fun msg => s!"{key} ({msg})")

def singleton {α : Type} [FromJson α] (x : Json) (key : String) :
    Except String (List α) := do
  let [row] ← field (α := List (List α)) x key
    | throw s!"{key} must have shape [1, T]"
  return row

end Packing.Wire
