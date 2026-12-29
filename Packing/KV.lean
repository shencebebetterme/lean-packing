import Std

/-!
Dynamic, left-padded KV caches. A frame is one call to a causal decoder.
The first frame prefills variable prompts. Later frames gather the live
rows of the previous cache and append one or more columns per row.

The checker tests local transitions. The semantic view actually follows
the physical key indices observed at attention. Its equivalence proof
reconstructs the complete logical cache by induction across calls.
-/

namespace Packing.KV

/-- A measured key/value pair at one physical slot and one layer.
Channels are integers on the same fixed grid as the logits. -/
structure Projection where
  key : List Int
  value : List Int
  deriving DecidableEq, Inhabited

/-- One slot, in layer order. -/
abbrev Cell := List Projection

/-- Observation at one logical position in an independent, uncached run. -/
structure Step where
  token : Nat
  kv : Cell
  logits : List Int
  deriving DecidableEq, Inhabited

structure Source where
  prompt : Nat
  steps : List Step
  deriving DecidableEq

/-- Each layer records the full ordered support, including any holes. -/
structure Query where
  token : Nat
  position : Nat
  slot : Nat
  reads : List (List Nat)
  logits : List Int
  deriving DecidableEq

structure Row where
  request : Nat
  parent : Option Nat
  queries : List Query
  cache : List Cell
  deriving DecidableEq, Inhabited

@[simp] theorem empty_cache : (default : Row).cache = [] := rfl

/-- Actual batch-axis index_select invocations for one cache layer.
Each inner list records the full ordered index vector for one operation.
An empty outer list means that the operation was skipped. -/
structure Gather where
  key : List (List Nat)
  value : List (List Nat)
  deriving DecidableEq

structure Frame where
  width : Nat
  rows : List Row
  gathers : List Gather
  deriving DecidableEq

structure Trace where
  layers : Nat
  headDim : Nat
  vocab : Nat
  requests : List Source
  frames : List Frame
  deriving DecidableEq

def Trace.prefill (t : Trace) := (t.frames.head?.map Frame.width).getD 0

def Source.cells (s : Source) := s.steps.map Step.kv

def index (rows : List Row) (i : Nat) := (rows.map Row.request).idxOf i

def lookup (rows : List Row) (i : Nat) := rows[index rows i]?

/-- The caller’s claimed parent. Actual tensor selections are measured separately. -/
def history (prev : List Row) (r : Row) :=
  ((r.parent.bind (prev[·]?)).getD default).cache

def expectedQuery (layers pad : Nat) (s : Source) (p : Nat) : Query :=
  let step := s.steps[p]?.getD default
  ⟨step.token, p, pad + p, List.replicate layers (List.range' pad (p+1)), step.logits⟩

/-- Only the fresh *writes* are compared with uncached projections.
Old slots, even masked padding, must come from the requested parent.
Here `past` counts physical columns and `start` counts real tokens. -/
def transition (layers pad i : Nat) (s : Source) (past : Nat) (prev : List Row)
    (f : Frame) (r : Row) : Bool :=
  let start := past - pad
  let stop := past + f.width - pad
  decide (r.request = i) &&
  decide (r.parent = if past = 0 then none else some (index prev i)) &&
  decide (r.cache.length = past + f.width) &&
  decide (start < stop ∧ stop ≤ s.steps.length) &&
  decide (r.cache.take past = history prev r) &&
  decide (r.cache.drop (max pad past) = (s.cells.drop start).take (stop - start)) &&
  decide (r.queries = (List.range' start (stop - start)).map (expectedQuery layers pad s))

/-- Scan a request across the actual batch order. A finished request must
disappear, and a live one cannot skip a frame or return after eviction. -/
def scan (layers pad i : Nat) (s : Source) (past : Nat) (prev : List Row) : List Frame → Bool
  | [] => decide (s.steps.length ≤ past - pad)
  | f :: fs =>
    (if past - pad < s.steps.length then
       (lookup f.rows i).isSome &&
       transition layers pad i s past prev f ((lookup f.rows i).getD default)
     else (lookup f.rows i).isNone) &&
    scan layers pad i s (past + f.width) f.rows fs

def cellShape (t : Trace) (c : Cell) : Bool :=
  decide (c.length = t.layers) && c.all fun kv =>
    decide (kv.key.length = t.headDim ∧ kv.value.length = t.headDim)

def frameShape (t : Trace) (f : Frame) : Bool :=
  decide (0 < f.width ∧ f.rows ≠ [] ∧ (f.rows.map Row.request).Nodup) &&
  f.rows.all fun r =>
    decide (r.request < t.requests.length) && r.cache.all (cellShape t)

def sourceShape (t : Trace) (s : Source) : Bool :=
  decide (0 < s.prompt ∧ s.prompt ≤ t.prefill ∧ s.prompt ≤ s.steps.length) &&
  s.steps.all fun p =>
    decide (p.token < t.vocab ∧ p.logits.length = t.vocab) && cellShape t p.kv

/-- Derive the unique permitted selection from the two request orders.
No selection runs at prefill. A later frame requires one selection on
each tensor, even when the permutation happens to be the identity. -/
def expectedGather (t : Trace) (turn : Nat) (f : Frame) : Gather :=
  let prev := (t.frames[turn - 1]?.map Frame.rows).getD []
  let calls := if turn = 0 then [] else [f.rows.map fun r => index prev r.request]
  ⟨calls, calls⟩

def gathersOK (t : Trace) : Bool :=
  t.frames.zipIdx.all fun (f, turn) =>
    decide (f.gathers = List.replicate t.layers (expectedGather t turn f))

/-- One complete physical operation log per layer. The out-of-range case
rules out extra records as well as missing ones. -/
def Routed (t : Trace) : Prop :=
  ∀ turn f, t.frames[turn]? = some f → ∀ layer,
    f.gathers[layer]? = if layer < t.layers then some (expectedGather t turn f) else none

def check (t : Trace) : Bool :=
  decide (0 < t.layers ∧ 0 < t.headDim ∧ 0 < t.vocab ∧ t.requests ≠ []) &&
  gathersOK t && t.frames.all (frameShape t) &&
  t.requests.zipIdx.all fun (s, i) =>
    sourceShape t s && scan t.layers (t.prefill - s.prompt) i s 0 [] t.frames

/-! Semantic specification. It does not depend on the transition checker. -/

/-- At a real query, retain every key and value read by every layer,
in addition to the logical token, rotary position and all output logits. -/
structure Event where
  token : Nat
  position : Nat
  contexts : List (List Projection)
  logits : List Int
  deriving DecidableEq

def atLayer (layer : Nat) (cell : Cell) := cell[layer]?.getD default

def observe (cache : List Cell) (q : Query) : Event :=
  ⟨q.token, q.position, q.reads.mapIdx fun layer slots =>
    (slots.map fun j => cache[j]?.getD []).map (atLayer layer), q.logits⟩

def events (rows : List Row) (i : Nat) : List Event :=
  let row := (lookup rows i).getD default
  row.queries.map (observe row.cache)

/-- Gather this request's stream from the physical rows of successive frames. -/
def stream (t : Trace) (i : Nat) := t.frames.flatMap (events ·.rows i)

/-- No padding, cache, batch order, or observed mask. Each layer receives
the whole logical prefix through the current token, in source order. -/
def causal (layers : Nat) (s : Source) (p : Nat) : Event :=
  let step := s.steps[p]?.getD default
  ⟨step.token, p, (List.range layers).map fun layer =>
    (s.cells.take (p+1)).map (atLayer layer), step.logits⟩

def independent (layers : Nat) (s : Source) :=
  (List.range s.steps.length).map (causal layers s)

/-! Proof of reconstruction. -/

variable {layers pad i past : Nat} {s : Source} {prev : List Row} {f : Frame} {r : Row}

private theorem split_cache (cache : List Cell) (past pad : Nat) :
    cache.drop pad = (cache.take past).drop pad ++ cache.drop (max pad past) := by
  rw [List.drop_take, show max pad past = pad + (past - pad) by omega, ← List.drop_drop,
    List.take_append_drop]

/-- Inductive invariant. After gathering and appending a whole chunk, removing
only the original left pad recovers *all* earlier and current projections. -/
theorem cache_prefix (h : transition layers pad i s past prev f r = true)
    (old : ((lookup prev i).getD default).cache.drop pad = s.cells.take (past - pad)) :
    r.cache.drop pad = s.cells.take (past + f.width - pad) := by
  simp only [transition, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨_, parent⟩, _⟩, bounds⟩, kept⟩, fresh⟩, _⟩ := h
  have parentCache : (history prev r).drop pad = s.cells.take (past - pad) := by
    rw [history, parent]
    by_cases first : past = 0
    · rw [ite_eq_left first, first]
      simp
    · rw [ite_eq_right first]
      exact old
  rw [split_cache r.cache past pad, kept, parentCache, fresh, ← List.take_add,
    show past - pad + (past + f.width - pad - (past - pad)) = past + f.width - pad by omega]

/-- Every selected physical index is in range. In particular the fallback
of `observe` for missing slots cannot contribute to an accepted prefix. -/
theorem read_prefix {cache cells : List Cell} {stop n : Nat}
    (inv : cache.drop pad = cells.take stop) (le : n ≤ stop) (bound : stop ≤ cells.length) :
    ((List.range' pad n).map fun j => cache[j]?.getD []) = cells.take n := by
  apply List.ext_getElem
  · simp only [List.length_map, List.length_range', List.length_take]
    omega
  intro j hj hk
  simp only [List.length_map, List.length_range'] at hj
  rw [List.getElem_map, List.getElem_range', Nat.one_mul, ← List.getElem?_drop, inv,
    List.getElem?_take_of_lt (show j < stop by omega),
    List.getElem?_eq_getElem (show j < cells.length by omega), List.getElem_take]
  rfl

private theorem observe_causal {cache : List Cell} {stop p : Nat}
    (inv : cache.drop pad = s.cells.take stop) (hp : p < stop)
    (bound : stop ≤ s.steps.length) :
    observe cache (expectedQuery layers pad s p) = causal layers s p := by
  simp only [observe, expectedQuery, causal, Event.mk.injEq, true_and, and_true]
  apply List.ext_getElem
  · simp
  intro j hj hk
  rw [List.getElem_mapIdx, List.getElem_replicate, List.getElem_map, List.getElem_range]
  rw [read_prefix inv hp (by simpa [Source.cells] using bound)]

private theorem transition_events (h : transition layers pad i s past prev f r = true)
    (old : ((lookup prev i).getD default).cache.drop pad = s.cells.take (past - pad)) :
    r.queries.map (observe r.cache) =
      (List.range' (past - pad) (past + f.width - pad - (past - pad))).map (causal layers s) := by
  have inv := cache_prefix h old
  simp only [transition, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨_, bounds⟩, _⟩, _⟩, queries⟩ := h
  rw [queries, List.map_map]
  apply List.map_congr_left
  intro p hp
  obtain ⟨j, hj, rfl⟩ := List.mem_range'.mp hp
  simp only [Nat.one_mul, Function.comp_apply]
  exact observe_causal inv (by omega) bounds.2

private theorem scan_events {fs : List Frame} (h : scan layers pad i s past prev fs = true)
    (old : past - pad < s.steps.length →
      ((lookup prev i).getD default).cache.drop pad = s.cells.take (past - pad)) :
    fs.flatMap (events ·.rows i) =
      (List.range' (past - pad) (s.steps.length - (past - pad))).map (causal layers s) := by
  induction fs generalizing past prev with
  | nil =>
    simp only [scan, decide_eq_true_eq] at h
    simp [Nat.sub_eq_zero_of_le h]
  | cons f fs ih =>
    rw [scan, Bool.and_eq_true] at h
    rw [List.flatMap_cons]
    by_cases live : past - pad < s.steps.length
    · rw [ite_eq_left live, Bool.and_eq_true] at h
      have step := h.1.2
      have whole := cache_prefix step (old live)
      have next := ih h.2 (fun _ => whole)
      rw [events, transition_events step (old live), next, ← List.map_append]
      simp only [transition, Bool.and_eq_true, decide_eq_true_eq] at step
      obtain ⟨⟨⟨⟨_, bounds⟩, _⟩, _⟩, _⟩ := step
      have join := List.range'_append_1 (s := past - pad)
        (m := past + f.width - pad - (past - pad))
        (n := s.steps.length - (past + f.width - pad))
      rw [show past - pad + (past + f.width - pad - (past - pad)) = past + f.width - pad by omega,
        show past + f.width - pad - (past - pad) + (s.steps.length - (past + f.width - pad)) =
          s.steps.length - (past - pad) by omega] at join
      rw [join]
    · rw [ite_eq_right live, Option.isNone_iff_eq_none] at h
      have next := ih h.2 (fun _ => by omega)
      rw [events, h.1, next, show s.steps.length - (past - pad) = 0 by omega,
        show s.steps.length - (past + f.width - pad) = 0 by omega]
      rfl

variable {t : Trace}

private theorem checked_request (h : check t = true) (hs : t.requests[i]? = some s) :
    sourceShape t s = true ∧ scan t.layers (t.prefill - s.prompt) i s 0 [] t.frames = true := by
  simp only [check, Bool.and_eq_true, List.all_eq_true] at h
  exact h.2 (s, i) (List.mem_zipIdx_iff_getElem?.mpr hs)

/-- Every physical row is accounted for by a source's scan. Two rows
cannot hide behind the same request identifier. -/
theorem row_accounted {j : Nat} (h : check t = true) (hf : f ∈ t.frames)
    (hr : f.rows[j]? = some r) :
    r.request < t.requests.length ∧ index f.rows r.request = j ∧ lookup f.rows r.request = some r := by
  simp only [check, frameShape, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨_, _, unique⟩, shaped⟩ := h.1.2 f hf
  have bound := (shaped r (List.mem_iff_getElem?.mpr ⟨j, hr⟩)).1
  have selected : index f.rows r.request = j := by
    obtain ⟨hj, rfl⟩ := List.getElem?_eq_some_iff.mp hr
    have located := unique.idxOf_getElem j (by simpa)
    rw [List.getElem_map] at located
    exact located
  exact ⟨bound, selected, by rw [lookup, selected, hr]⟩

def columns (frames : List Frame) := (frames.map Frame.width).sum

theorem routed (h : check t = true) : Routed t := by
  simp only [check, Bool.and_eq_true, gathersOK, List.all_eq_true] at h
  intro turn f hf layer
  have ops := of_decide_eq_true (h.1.1.2 (f, turn) (List.mem_zipIdx_iff_getElem?.mpr hf))
  rw [ops, List.getElem?_replicate]

/-- Recover the local transition witnessed by a physical row at an
arbitrary cut. In particular the preceding frame really is its source. -/
private theorem scan_next {before after : List Frame} {p : Frame}
    (h : scan layers pad i s past prev (before ++ p :: f :: after) = true)
    (hr : lookup f.rows i = some r) :
    transition layers pad i s (past + columns before + p.width) p.rows f r = true := by
  induction before generalizing past prev with
  | nil =>
    simp only [List.nil_append, scan, Bool.and_eq_true] at h
    have step := h.2.1
    simp only [hr, Option.isSome_some, Option.isNone_some, Option.getD_some, Bool.true_and] at step
    split at step
    · simpa [columns] using step
    · contradiction
  | cons a rest ih =>
    rw [List.cons_append, scan, Bool.and_eq_true] at h
    simpa only [columns, List.map_cons, List.sum_cons, Nat.add_assoc] using ih h.2

/-- K and V use one invocation each on the same physical parent vector.
Every entry selects an existing row owned by that request, and that row
supplies the entire retained cache. Equal measurements cannot identify a
different request as the source. -/
def Origins (t : Trace) : Prop :=
  ∀ (before : List Frame) (p f : Frame) (after : List Frame), t.frames = before ++ p :: f :: after →
    ∀ layer, layer < t.layers → ∀ (j : Nat) (r : Row), f.rows[j]? = some r →
      ∃ (parents : List Nat) (k : Nat) (old : Row), f.gathers[layer]? = some ⟨[parents], [parents]⟩ ∧
        parents.length = f.rows.length ∧ parents[j]? = some k ∧ r.parent = some k ∧
        p.rows[k]? = some old ∧ old.request = r.request ∧
        r.cache.take (columns before + p.width) = old.cache

theorem origins (h : check t = true) : Origins t := by
  intro before p f after part layer hl j r hr
  have hp : p ∈ t.frames := by rw [part]; simp
  have hf : f ∈ t.frames := by rw [part]; simp
  obtain ⟨bound, _, row⟩ := row_accounted h hf hr
  have lane := (checked_request h (List.getElem?_eq_getElem bound)).2
  rw [part] at lane
  have step := scan_next lane row
  have pos : 0 < p.width := by
    simp only [check, frameShape, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
    exact (h.1.2 p hp).1.1
  simp only [transition, Bool.and_eq_true, decide_eq_true_eq, Nat.zero_add,
    ite_eq_right (show columns before + p.width ≠ 0 by omega)] at step
  obtain ⟨⟨⟨⟨⟨⟨_, parent⟩, size⟩, _⟩, kept⟩, _⟩, _⟩ := step
  have prev : t.frames[before.length]? = some p := by
    rw [part, List.getElem?_append_right (by omega), Nat.sub_self]; rfl
  have here : t.frames[before.length + 1]? = some f := by
    rw [part, List.getElem?_append_right (by omega), Nat.add_sub_cancel_left]; rfl
  have ops := routed h _ _ here layer
  simp only [ite_eq_left hl, expectedGather, Nat.add_sub_cancel, prev, Option.map_some, Option.getD_some,
    ite_eq_right (Nat.succ_ne_zero _)] at ops
  rw [history, parent, Option.bind_some] at kept
  cases old : p.rows[index p.rows r.request]? with
  | none =>
    rw [old] at kept
    have len := congrArg List.length kept
    simp only [List.length_take, Option.getD_none, empty_cache, List.length_nil] at len
    omega
  | some a =>
    rw [old] at kept
    refine ⟨_, _, a, ops, List.length_map _, ?_, parent, old, ?_, kept⟩
    · rw [List.getElem?_map, hr]; rfl
    · obtain ⟨hk, eq⟩ := List.getElem?_eq_some_iff.mp old
      have located := List.getElem_idxOf (x := r.request) (xs := p.rows.map Row.request)
        (by simpa [index] using hk)
      rw [List.getElem_map] at located
      exact eq ▸ located

private theorem scan_frame {before after : List Frame}
    (h : scan layers pad i s past prev (before ++ f :: after) = true)
    (old : past - pad < s.steps.length →
      ((lookup prev i).getD default).cache.drop pad = s.cells.take (past - pad)) :
    ((lookup f.rows i).isSome = true ↔ past + columns before - pad < s.steps.length) ∧
      ∀ r, lookup f.rows i = some r →
        r.cache.drop pad = s.cells.take (past + columns before + f.width - pad) := by
  induction before generalizing past prev with
  | nil =>
    simp only [List.nil_append, scan, Bool.and_eq_true] at h
    simp only [columns, List.map_nil, List.sum_nil, Nat.add_zero]
    by_cases live : past - pad < s.steps.length
    · rw [ite_eq_left live, Bool.and_eq_true] at h
      refine ⟨iff_of_true h.1.1 live, ?_⟩
      intro r hr
      have inv := cache_prefix h.1.2 (old live)
      rw [hr] at inv
      exact inv
    · rw [ite_eq_right live, Option.isNone_iff_eq_none] at h
      simp [h.1, live]
  | cons x xs ih =>
    rw [List.cons_append, scan, Bool.and_eq_true] at h
    have inv : past + x.width - pad < s.steps.length →
        ((lookup x.rows i).getD default).cache.drop pad = s.cells.take (past + x.width - pad) := by
      intro ongoing
      have live : past - pad < s.steps.length := by omega
      rw [ite_eq_left live, Bool.and_eq_true] at h
      exact cache_prefix h.1.2 (old live)
    simpa only [columns, List.map_cons, List.sum_cons, Nat.add_assoc] using ih h.2 inv

/-- In any frame, live requests occupy exactly one row and finished requests
none. The entire unpadded snapshot equals the independent prefix, even the
part that will no longer be read after a request completes. -/
theorem snapshot {before after : List Frame} (h : check t = true) (hs : t.requests[i]? = some s)
    (part : t.frames = before ++ f :: after) :
    let pad := t.prefill - s.prompt
    ((lookup f.rows i).isSome = true ↔ columns before - pad < s.steps.length) ∧
      ∀ r, lookup f.rows i = some r →
        r.cache.drop pad = s.cells.take (columns before + f.width - pad) := by
  have lane := (checked_request h hs).2
  rw [part] at lane
  simpa only [Nat.zero_add] using scan_frame lane (fun _ => by simp [lookup, index])

/-- A local gather/append/mask check implies equality of the entire event
stream with a single uncached pass, separately for every request. -/
theorem decode_equivalence (h : check t = true) :
    ∀ i s, t.requests[i]? = some s → stream t i = independent t.layers s := by
  intro i s hs
  have eq := scan_events (checked_request h hs).2 (fun _ => by simp [lookup, index])
  simpa [stream, independent, List.range_eq_range'] using eq

/-- Fetch one observed attention operand by logical query, layer and
ordinal within that layer's actual read list. -/
def read (xs : List Event) (p layer k : Nat) : Option Projection :=
  xs[p]?.bind fun e => e.contexts[layer]?.bind (·[k]?)

/-- Address-level characterization, including absent future slots. No
fallback projection (for a missing layer) survives this comparison. -/
theorem read_at {p layer : Nat} (h : check t = true) (hs : t.requests[i]? = some s)
    (hp : p < s.steps.length) (hl : layer < t.layers) (k : Nat) :
    read (stream t i) p layer k =
      if k ≤ p then s.steps[k]?.bind (fun step => step.kv[layer]?) else none := by
  rw [decode_equivalence h i s hs, read, independent, List.getElem?_map, List.getElem?_range hp]
  simp only [Option.map_some, Option.bind, causal, List.getElem?_map, List.getElem?_range hl,
    List.getElem?_take, Source.cells]
  split
  · rename_i hk
    have bound : k < s.steps.length := by omega
    have shaped := (checked_request h hs).1
    simp only [sourceShape, cellShape, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at shaped
    have size := (shaped.2 s.steps[k] (List.getElem_mem _)).2.1
    have valid : layer < s.steps[k].kv.length := by omega
    rw [List.getElem?_eq_getElem bound, ite_eq_left (show k ≤ p by omega)]
    simp [atLayer, List.getElem?_eq_getElem valid]
  · rw [ite_eq_right (show ¬k ≤ p by omega)]
    rfl

/-- The exact sequence of recorded score vectors is preserved, so any
shared deterministic postprocessing of those vectors also agrees. -/
theorem logits_eq (h : check t = true) (hs : t.requests[i]? = some s) :
    (stream t i).map Event.logits = s.steps.map Step.logits := by
  rw [decode_equivalence h i s hs, independent]
  apply List.ext_getElem
  · simp
  intro j h₁ h₂
  have hj : j < s.steps.length := by simpa using h₂
  simp only [List.getElem_map, List.getElem_range, causal, List.getElem?_eq_getElem hj]
  rfl

/-- A change to other requests, the chunk boundaries, padding or physical
order cannot change a retained source's events in two accepted captures. -/
theorem reschedule {t' : Trace} {j : Nat} (h : check t = true) (h' : check t' = true)
    (depth : t.layers = t'.layers) (hs : t.requests[i]? = some s)
    (hs' : t'.requests[j]? = some s) : stream t i = stream t' j := by
  rw [decode_equivalence h i s hs, decode_equivalence h' j s hs', depth]

section Measurements

/-- Concrete counters in a full-shaped observation. Count cache words each
time they are observed, including padding and the retained history. -/
structure Metrics where
  requests : Nat
  frames : Nat
  layers : Nat
  queries : Nat
  cacheWords : Nat
  logits : Nat
  logitChanges : Nat
  greedyChanges : Nat
  deriving DecidableEq

def greedy (scores : List Int) : Option Nat :=
  (scores.zipIdx.maxOn? Prod.fst).map Prod.snd

private def changes {α : Type} [DecidableEq α] (a b : List α) :=
  ((a.zip b).filter fun (x, y) => decide (x ≠ y)).length

private def cacheWords (t : Trace) :=
  (t.frames.flatMap fun frame => frame.rows.flatMap fun row =>
    row.cache.flatMap fun cell => cell.map fun kv => kv.key.length + kv.value.length).sum

/-- Count mismatches in request order only after checking equal dimensions
per request and per query. This prevents zip from hiding a missing suffix. -/
def measure (t : Trace) : Option Metrics :=
  let rows := (List.range t.requests.length).map fun i => (stream t i).map Event.logits
  let refs := t.requests.map fun s => s.steps.map Step.logits
  if rows.map (List.map List.length) = refs.map (List.map List.length) then
    let actual := rows.flatten
    let expected := refs.flatten
    some ⟨t.requests.length, t.frames.length, t.layers, actual.length, cacheWords t,
      actual.flatten.length, changes actual.flatten expected.flatten,
      changes (actual.map greedy) (expected.map greedy)⟩
  else none

end Measurements

/-- Optional condition on the independent source. The last prompt logit
selects the first continuation token. Earlier prompt targets are unconstrained. -/
def greedySource (t : Trace) : Bool :=
  t.requests.all fun s => (List.range s.steps.length).all fun p =>
    if s.prompt ≤ p + 1 ∧ p + 1 < s.steps.length then
      decide (greedy (s.steps[p]?.getD default).logits =
        some (s.steps[p+1]?.getD default).token)
    else true

/-- Every continuation token in the cached observation agrees with the
preceding score vector, including across chunk boundaries and row swaps. -/
def GreedyRun (t : Trace) : Prop :=
  ∀ i s, t.requests[i]? = some s → ∀ p, s.prompt ≤ p + 1 → p + 1 < s.steps.length →
    ((stream t i)[p]?.bind fun e => greedy e.logits) =
      (stream t i)[p+1]?.map Event.token

/-- General cache checks also accept teacher-forced continuations. The
extra source condition proves greedy consistency when it applies. -/
theorem greedy_decode (h : check t = true) (chain : greedySource t = true) : GreedyRun t := by
  intro i s hs p continuation valid
  have current : p < s.steps.length := by omega
  simp only [greedySource, List.all_eq_true] at chain
  have selected := chain s (List.mem_iff_getElem?.mpr ⟨i, hs⟩) p (List.mem_range.mpr current)
  rw [ite_eq_left ⟨continuation, valid⟩, decide_eq_true_eq] at selected
  rw [decode_equivalence h i s hs, independent, List.getElem?_map, List.getElem?_range current,
    List.getElem?_map, List.getElem?_range valid]
  exact selected

end Packing.KV
