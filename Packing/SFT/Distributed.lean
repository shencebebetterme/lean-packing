import Packing.SFT.Window

/-!
Recover each rank-local logit's global position. The resulting contribution
uses the observed SFT context and the target seen by DDP. The joined checker
therefore implies equality to an unpermuted per-sample token mean for any
exact, context-dependent score, including a fixed gradient coordinate.
-/

namespace Packing.SFT

def binEvents (b : List Sample) := (b.map sampleEvents).flatten

/-- Read an observed global event at a DDP (step, rank, logit) coordinate.
The fourth argument is the target from the distributed loss. -/
def contribution (src : Source) (t : Trace) (w : Accumulation.Window) (score : Event → Rat) :
    Accumulation.Contribution := fun step rank p y =>
  let i := w.world * (step - w.start) + rank
  let global := base (src.binned.map tokenCount) i + p
  score {packedEvent t global with target := y}

variable {src : Source} {t : Trace} {w : Accumulation.Window} {o : Accumulation.Observation}

theorem bin_stream (h : check src t = true) :
    packedEvents t = (src.binned.map binEvents).flatten := by
  rw [packing_equivalence h, ← flatten_bins, List.map_flatten, List.flatten_flatten, List.map_map]
  rfl

private theorem bin_length (b : List Sample) : (binEvents b).length = tokenCount b := by
  simp [binEvents, tokenCount, List.length_flatten, lengths, ids, Function.comp_def]

theorem bin_event {b : List Sample} {i p : Nat} {e : Event} (h : check src t = true)
    (hb : src.binned[i]? = some b) (he : (binEvents b)[p]? = some e) :
    packedEvent t (base (src.binned.map tokenCount) i + p) = e := by
  have hr : (src.binned.map binEvents)[i]? = some (binEvents b) := by
    rw [List.getElem?_map, hb]
    rfl
  have lens : lengths (src.binned.map binEvents) = src.binned.map tokenCount := by
    simp [lengths, Function.comp_def, bin_length]
  have get := flatten_token hr (List.getElem?_eq_some_iff.mp he).choose
  rw [lens, he, ← bin_stream h] at get
  have bound := (List.getElem?_eq_some_iff.mp get).choose
  rw [packedEvents, List.length_map, List.length_range] at bound
  rw [packedEvents, List.getElem?_map, List.getElem?_range bound, Option.map_some] at get
  exact Option.some.inj get

private theorem sample_targets (x : Sample) (hx : x.Aligned) :
    (sampleEvents x).map Event.target = shift x.masked := by
  apply List.ext_getElem?
  intro p
  by_cases hp : p < x.inputIds.length
  · rw [sampleEvents, List.getElem?_map, List.getElem?_map, List.getElem?_range hp, shifted_at hx hp]
    rfl
  · have hm : x.inputIds.length ≤ p := by omega
    rw [List.getElem?_eq_none (l := (sampleEvents x).map Event.target) (by simpa using hm),
      List.getElem?_eq_none (by simpa [hx.masked_length] using hm)]

private theorem bin_targets {b : List Sample} (ok : Admissible src) (hb : b ∈ src.binned) :
    Accumulation.targets (b.map pairs) = (binEvents b).map Event.target := by
  rw [batch_targets, shift_packed_labels, binEvents, List.map_flatten, List.map_map, List.map_map]
  apply congrArg List.flatten
  apply List.map_congr_left
  intro x hx
  have hin : x ∈ src.binned.flatten := List.mem_flatten.mpr ⟨b, hb, hx⟩
  rw [flatten_bins] at hin
  exact (sample_targets x (ok.ordered_masks hin)).symm

private theorem terms_of_events (f : Accumulation.Contribution) (step rank : Nat)
    (score : Event → Rat) (es : List Event)
    (lookup : ∀ p e, es[p]? = some e → f step rank p e.target = score e) :
    Accumulation.terms f step rank (es.map Event.target) = (es.filter active).map score := by
  suffices ∀ k, (∀ p e, es[p]? = some e → f step rank (k+p) e.target = score e) →
      (((es.map Event.target).zipIdx k).filterMap fun (y, p) =>
        if y == ignoreId then none else some (f step rank p y)) = (es.filter active).map score from
    this 0 (by simpa using lookup)
  clear lookup
  induction es with
  | nil => intro; intro; rfl
  | cons e es ih =>
    intro k get
    have head : f step rank k e.target = score e := get 0 e rfl
    have tail := ih (k+1) (by
      intro p x hx
      rw [show k+1+p = k+(p+1) by omega]
      exact get (p+1) x hx)
    by_cases hy : e.target = ignoreId
    · simp [List.zipIdx_cons, hy, active] at tail ⊢
      exact tail
    · simp [List.zipIdx_cons, List.filter_cons, hy, active, head] at tail ⊢
      exact tail

/-- Equal ordered terms, before any reduction or normalization. -/
theorem distributed_terms (score : Event → Rat) (h : checkWindow src t w o = true) :
    Accumulation.referenceTerms w (contribution src t w score) =
      ((packedEvents t).filter active).map score := by
  obtain ⟨⟨hs, _⟩, hb⟩ := checkWindow_iff.mp h
  rw [Accumulation.referenceTerms, hb, Source.batches, List.zipIdx_map, List.flatMap_map,
    List.flatMap_def, bin_stream hs, List.filter_flatten, List.map_flatten]
  conv => rhs; rw [← List.zipIdx_map_fst 0 src.binned]
  simp only [List.map_map]
  apply congrArg List.flatten
  apply List.map_congr_left
  rintro ⟨b, i⟩ hi
  have get : src.binned[i]? = some b := List.mem_zipIdx_iff_getElem?.mp hi
  simp only [Function.comp_apply, Prod.map, id_eq]
  rw [bin_targets (check_iff.mp hs).1 (List.mem_of_getElem? get)]
  apply terms_of_events
  intro p e he
  rw [contribution, Nat.add_sub_cancel_left, Nat.div_add_mod, bin_event hs get he]

/-- DDP averaging, per-microbatch loss scaling, SFT masking and whole-row
reordering preserve the original active-token mean for any event score. -/
theorem distributed_equivalence (score : Event → Rat) (h : checkWindow src t w o = true) :
    Accumulation.distributed w o (contribution src t w score) =
      independentMean score src.samples := by
  obtain ⟨⟨hs, hw⟩, _⟩ := checkWindow_iff.mp h
  rw [Accumulation.normalized hw, ← objective_equivalence score hs]
  unfold Accumulation.reference objective
  simp only [Accumulation.reference_count, (window_counts h).2, checked_skip hs]
  rw [distributed_terms score h]
  rfl

end Packing.SFT
