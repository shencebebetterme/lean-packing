import Lean
import Window

#print axioms Packing.Accumulation.normalized
#print axioms Packing.Accumulation.reference_count
#print axioms Packing.Accumulation.skips_iff
#print axioms Packing.Accumulation.successor
#print axioms Packing.Accumulation.boundary

#print axioms Packing.Measured.total_mass
#print axioms Packing.Measured.measured_mean
#print axioms Packing.Measured.source_mean
#print axioms Packing.Measured.after_backward
#print axioms Packing.Measured.skipped

open Lean in
run_cmd do
  let header := (← getEnv).header
  for moduleName in header.moduleNames, data in header.moduleData do
    if [`Packing.Accumulation, `Packing.Measured, `Window].contains moduleName then
      for c in data.constants do
        if c.isAxiom then throwError "unproved declaration {c.name}"
        if c.isTheorem then
          for ax in ← collectAxioms c.name do
            unless [``propext, ``Classical.choice, ``Quot.sound].contains ax do
              throwError "unexpected dependency {ax} in {c.name}"
