import Lean
import Main

#print axioms Packing.partition
#print axioms Packing.checked_cuts
#print axioms Packing.checked_local
#print axioms Packing.checked_loss_edge
#print axioms Packing.packing_equivalence
#print axioms Packing.sample_noninterference
#print axioms Packing.fold_equivalence

#print axioms Packing.SFT.covers_eq_sorted
#print axioms Packing.SFT.packing_equivalence
#print axioms Packing.SFT.event_permutation
#print axioms Packing.SFT.checked_active_iff
#print axioms Packing.SFT.checked_loss_edge
#print axioms Packing.SFT.source_count
#print axioms Packing.SFT.objective_equivalence
#print axioms Packing.SFT.accumulation_equivalence
#print axioms Packing.SFT.dense_equivalence
#print axioms Packing.SFT.checked_position_scan
#print axioms Packing.SFT.checked_visible_iff_inferred
#print axioms Packing.SFT.global_causal_leak
#print axioms Packing.SFT.window_equivalence
#print axioms Packing.SFT.distributed_equivalence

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

#print axioms Packing.KV.cache_prefix
#print axioms Packing.KV.row_accounted
#print axioms Packing.KV.routed
#print axioms Packing.KV.origins
#print axioms Packing.KV.snapshot
#print axioms Packing.KV.decode_equivalence
#print axioms Packing.KV.read_at
#print axioms Packing.KV.logits_eq
#print axioms Packing.KV.reschedule
#print axioms Packing.KV.greedy_decode
