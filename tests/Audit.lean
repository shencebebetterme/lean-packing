import Lean
import Main

#print axioms Packing.partition
#print axioms Packing.checked_cuts
#print axioms Packing.checked_local
#print axioms Packing.checked_loss_edge
#print axioms Packing.packing_equivalence
#print axioms Packing.sample_noninterference
#print axioms Packing.fold_equivalence

open Lean in
run_cmd do
  let header := (← getEnv).header
  let mut count : Nat := 0
  for moduleName in header.moduleNames, data in header.moduleData do
    if moduleName.getRoot == `Packing || moduleName == `Main then
      for c in data.constants do
        if c.isAxiom then throwError "unproved declaration {c.name}"
        if c.isTheorem then
          count := count + 1
          for ax in ← collectAxioms c.name do
            unless [``propext, ``Classical.choice, ``Quot.sound].contains ax do
              throwError "unexpected dependency {ax} in {c.name}"
  if count == 0 then throwError "no theorems inspected"
  logInfo m!"Audited {count} theorem declarations, including generated proofs"
