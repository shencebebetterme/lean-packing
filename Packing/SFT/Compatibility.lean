import Packing.SFT.Equivalence

/-! Consequences for provenance, replacing other rows, and the existing
full-supervision packing model. -/

namespace Packing.SFT

variable {src : Source} {t : Trace} {s p j : Nat} {x : Sample}

theorem source_event (h : check src t = true)
    (ho : src.order[s]? = some j) (hx : src.samples[j]? = some x)
    (hp : p < x.inputIds.length) :
    packedEvent t (base src.ns s + p) = ⟨p, x.inputIds.take (p+1), sampleTarget x p⟩ :=
  event_at h (((check_iff.mp h).1.origin ho).2.trans hx) hp

/-- The other examples, their order and the packing capacities may all
change without changing a retained source row's local training events. -/
theorem sample_noninterference {src' : Source} {t' : Trace} {s' j' : Nat}
    (h : check src t = true) (h' : check src' t' = true)
    (ho : src.order[s]? = some j) (hx : src.samples[j]? = some x)
    (ho' : src'.order[s']? = some j') (hx' : src'.samples[j']? = some x)
    (hp : p < x.inputIds.length) :
    packedEvent t (base src.ns s + p) = packedEvent t' (base src'.ns s' + p) :=
  (source_event h ho hx hp).trans (source_event h' ho' hx' hp).symm

theorem Admissible.ordered_inputs (ok : Admissible src) :
    Packing.Admissible (ids src.ordered) := by
  have perm : (ids src.ordered).Perm (ids src.samples) := ok.rows_perm.map _
  have size : (lengths (ids src.ordered)).sum = (lengths (ids src.samples)).sum :=
    (perm.map List.length).sum_nat
  refine ⟨?_, fun y hy => ok.inputs.positive y (perm.mem_iff.mp hy),
    by rw [size]; exact ok.inputs.size, fun y hy => ok.inputs.ids y (perm.mem_iff.mp hy)⟩
  intro empty
  rw [empty] at perm
  exact ok.inputs.nonempty perm.symm.eq_nil

/-- Only flags with a preceding logit matter. Flags at position zero
may even disagree between a dense and a selective record. -/
def Sample.FullySupervised (y : Sample) : Prop :=
  ∀ i, 0 < i → i < y.inputIds.length →
    y.completionMask[i]? = some 1 ∧ y.assistantMasks[i]? = some 1

theorem dense_row (full : x.FullySupervised) : sampleEvents x = independentEvents x.inputIds := by
  unfold sampleEvents independentEvents
  apply List.map_congr_left
  intro i _
  by_cases hi : i+1 < x.inputIds.length
  · rw [sampleTarget, ite_eq_left (full _ (by omega) hi)]
  · rw [sampleTarget, next, List.getElem?_eq_none (l := x.inputIds) (by omega)]
    simp

/-- The original dense event stream is recovered when both masks allow
every non-initial token. Its row order must follow the same bin witness. -/
theorem dense_equivalence (h : check src t = true)
    (full : ∀ y ∈ src.samples, y.FullySupervised) :
    packedEvents t = Packing.packedEvents (Packing.plan (ids src.ordered)) := by
  have ok := (check_iff.mp h).1
  have hd : Packing.check (ids src.ordered) (Packing.plan (ids src.ordered)) = true :=
    Packing.check_iff.mpr ⟨ok.ordered_inputs, rfl⟩
  rw [packing_equivalence h, Packing.packing_equivalence hd, ids, List.map_map]
  apply congrArg List.flatten
  exact List.map_congr_left (fun y hy => dense_row (full y (ok.rows_perm.mem_iff.mp hy)))

end Packing.SFT
