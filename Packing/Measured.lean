import Packing.Accumulation

/-!
A bounded, deterministic profile of the CPU embedding experiment. The inputs
are the weight exponents, tensors fed to the model, local losses and gradient
hooks, one final vector per rank, and a separate single-process measurement.
All measured coordinates are integers on the same fixed grid. Cross products
are exact: a value rounded away from the mathematical result is rejected.
-/
namespace Packing.Measured
open Accumulation

structure Local where
  inputIds : List Nat
  labels : List Int
  values : List Int
  afterBackward : List Int
  deriving Repr

structure Rank where
  rank : Nat
  values : List Int
  deriving Repr

structure Probe where
  weightBits : List Nat
  locals : List Local
  single : List Int
  ranks : List Rank
  deriving Repr

def scale : Int := 1000000000000

/-- Logits are -exponent × ln(2). Every row is a permutation of probabilities
[64, 32, 16, 8, 4, 2, 1, 1] / 128. -/
def exponent (x c : Nat) := 1 + min 6 ((x + c) % 8)
def weights := (List.range 64).map fun i => exponent (i / 8) (i % 8)
def mass (x c : Nat) : Nat := 2 ^ (7 - exponent x c)

theorem total_mass : ∀ x : Fin 8, ((List.range 8).map (mass x.val)).sum = 128 := by decide

/-- Coordinate 0 is cross-entropy in bits. Coordinates 1..64 are gradients
of the original natural-log loss w.r.t. row-major embedding entries, using
the softmax-minus-one-hot formula. The external formulas and quantization
are the model boundary, not assumptions about the measured outputs. -/
def score (k x : Nat) (y : Int) : Int :=
  if k = 0 then (exponent x y.toNat : Int) * scale
  else if (k-1) / 8 = x then
    let c := (k-1) % 8
    ((mass x c : Int) - (if (c : Int) = y then 128 else 0)) * (scale / 128)
  else 0

def batchAt (w : Window) (step rank : Nat) : Batch :=
  w.batches[w.world * (step - w.start) + rank]?.getD []

def inputs (b : Batch) : List Nat := b.flatten.map Prod.fst

def rawLabels (b : Batch) : List Int := b.flatMap fun row =>
  match row with
  | [] => []
  | _ :: rest => ignoreId :: rest.map fun (id, keep) => if keep then Int.ofNat id else ignoreId

def contribution (w : Window) (k : Nat) : Contribution := fun step rank p y =>
  score k ((inputs (batchAt w step rank))[p]?.getD 0) y

def localTerms (k : Nat) (ids : List Nat) (ys : List Int) : List Int :=
  ys.zipIdx.filterMap fun (y, i) =>
    if y == ignoreId then none else some (score k (ids[i]?.getD 0) y)

def coordinate (xs : List Int) (k : Nat) := xs[k]?.getD 0

def localCheck (w : Window) (update : Bool) (m : Micro) (l : Local) : Bool :=
  let b := batchAt w m.step m.rank
  decide (l.inputIds = inputs b) && decide (l.labels = rawLabels b) &&
  decide (shift l.labels = m.targets) && l.inputIds.all (· < 8) &&
  if update then
    m.denominator != 0 && l.values.length == 65 &&
    l.values.zipIdx.all fun (v,k) =>
      v * m.denominator == (localTerms k l.inputIds m.targets).sum * m.numerator
  else l.values.isEmpty

def aligned (w : Window) (update : Bool) : List Micro → List Local → Bool
  | [], [] => true
  | m :: ms, l :: ls => localCheck w update m l && aligned w update ms ls
  | _, _ => false

/-- The observed global outputs must be actual averages of the recorded local
vectors, not just close to one another. A skipped window has no outputs. -/
def reduced (w : Window) (update : Bool) (ls : List Local) (xs : List Int) : Bool :=
  if update then
    xs.length == 65 && xs.zipIdx.all fun (v,k) =>
      v * w.world == (ls.map fun l => coordinate l.values k).sum
  else xs.isEmpty

/-- Before the synchronization step, .grad contains the preceding local
prefix plus the current hook value. On sync it contains the rank result. -/
def expectedAfter (w : Window) (o : Observation) (p : Probe) (i : Nat) (l : Local) : List Int :=
  if !o.update then []
  else if ((o.micros[i]?).map Micro.sync).getD false then
    ((p.ranks[i % w.world]?).map Rank.values).getD [] |>.drop 1
  else if i < w.world then l.values.drop 1
  else
    let prev := ((p.locals[i-w.world]?).map Local.afterBackward).getD []
    List.zipWith (· + ·) prev (l.values.drop 1)

def stepsChecked (w : Window) (o : Observation) (p : Probe) : Bool :=
  p.locals.zipIdx.all fun (l,i) => decide (l.afterBackward = expectedAfter w o p i l)

def check (w : Window) (o : Observation) (p : Probe) : Bool :=
  Accumulation.check w o && (decide (p.weightBits = weights) && stepsChecked w o p) &&
  aligned w o.update o.micros p.locals &&
  decide (p.ranks.map Rank.rank = List.range w.world) &&
  reduced w o.update p.locals p.single &&
  p.ranks.all (fun r => reduced w o.update p.locals r.values)

private theorem cast_sum (xs : List Int) :
    (xs.map (fun z : Int => (z : Rat))).sum = (xs.sum : Rat) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => rw [List.map_cons, List.sum_cons, List.sum_cons, ih, Rat.intCast_add]

private theorem cast_local (w : Window) (k : Nat) (m : Micro) :
    (terms (contribution w k) m.step m.rank m.targets).sum =
      ((localTerms k (inputs (batchAt w m.step m.rank)) m.targets).sum : Rat) := by
  rw [← cast_sum, terms, localTerms, List.map_filterMap]
  congr 2
  funext ⟨y, i⟩
  by_cases h : y == ignoreId <;> simp [h, contribution]

private theorem get_mem {xs : List Int} {k : Nat} (hk : k < xs.length) :
    (coordinate xs k, k) ∈ xs.zipIdx := by
  apply List.mem_zipIdx_iff_getElem?.mpr
  simp [coordinate, List.getElem?_eq_getElem hk]

variable {w : Window} {o : Observation} {p : Probe} {k : Nat}

private theorem weighted_local {m : Micro} {l : Local}
    (h : localCheck w true m l = true) (hk : k < 65) :
    weighted (contribution w k) m = (coordinate l.values k : Rat) := by
  simp only [localCheck, Bool.and_eq_true, decide_eq_true_eq, ↓reduceIte, bne_iff_ne,
    beq_iff_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨ids, _⟩, _⟩, _⟩, ⟨hn, len⟩, all⟩ := h
  have eq := all _ (get_mem (xs := l.values) (k := k) (by omega))
  have nz : (m.denominator : Rat) ≠ 0 := by simp [hn]
  simp only [ids] at eq
  have eq' := congrArg (fun z : Int => (z : Rat)) eq
  simp only [Rat.intCast_mul, Rat.intCast_natCast] at eq'
  rw [weighted, cast_local, Rat.div_def, Rat.mul_assoc, Rat.mul_comm _ (m.numerator : Rat), ← Rat.mul_assoc, ← eq', ← Rat.div_def,
    Rat.mul_div_cancel nz]

private theorem accumulated {ms : List Micro} {ls : List Local}
    (h : aligned w true ms ls = true) (hk : k < 65) :
    (ms.map (weighted (contribution w k))).sum =
      ((ls.map fun l => coordinate l.values k).sum : Rat) := by
  induction ms generalizing ls with
  | nil => cases ls <;> first | rfl | contradiction
  | cons m ms ih =>
    cases ls with
    | nil => contradiction
    | cons l ls =>
      obtain ⟨head, tail⟩ := Bool.and_eq_true_iff.mp h
      rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons, Rat.intCast_add,
        weighted_local head hk, ih tail]

theorem accepted (h : check w o p = true) : Accumulation.check w o = true :=
  (by simp only [check, Bool.and_eq_true] at h; exact h.1.1.1.1.1)

theorem after_backward (h : check w o p = true) {l : Local} {i : Nat}
    (atStep : p.locals[i]? = some l) : l.afterBackward = expectedAfter w o p i l := by
  simp only [check, Bool.and_eq_true, stepsChecked, List.all_eq_true, decide_eq_true_eq] at h
  exact h.1.1.1.1.2.2 (l,i) (List.mem_zipIdx_iff_getElem?.mpr atStep)

theorem rank_coverage (h : check w o p = true) : p.ranks.map Rank.rank = List.range w.world := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.1.2

/-- A successful capture certifies all 65 measured coordinates, including
the independently executed single-process probe. The conclusion compares
each observation with the source-token mean, by the DDP algebra. -/
theorem measured_mean (h : check w o p = true) (run : o.update = true)
    {xs : List Int} (seen : xs = p.single ∨ ∃ r ∈ p.ranks, xs = r.values) (hk : k < 65) :
    xs.length = 65 ∧
    distributed w o (contribution w k) = some (coordinate xs k : Rat) ∧
    reference w (contribution w k) = some (coordinate xs k : Rat) := by
  have base := accepted h
  have nz : (w.world : Rat) ≠ 0 := by simp [Nat.ne_of_gt (schedule base).1]
  simp only [check, Bool.and_eq_true, run, List.all_eq_true] at h
  have hr : reduced w true p.locals xs = true := by
    rcases seen with rfl | ⟨r, mem, rfl⟩
    · exact h.1.2
    · exact h.2 _ mem
  simp only [reduced, ↓reduceIte, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hr
  have eq := hr.2 _ (get_mem (xs := xs) (k := k) (by omega))
  have eq' := congrArg (fun z : Int => (z : Rat)) eq
  simp only [Rat.intCast_mul, Rat.intCast_natCast] at eq'
  have observed : distributed w o (contribution w k) = some (coordinate xs k : Rat) := by
    rw [distributed, run, ite_eq_left rfl, accumulated h.1.1.1.2 hk, ← eq', Rat.mul_div_cancel nz]
  exact ⟨hr.1, observed, (normalized base _).symm.trans observed⟩

theorem skipped (h : check w o p = true) (skip : o.update = false) :
    tokens w = 0 ∧ p.single = [] ∧ (∀ r ∈ p.ranks, r.values = []) ∧
    ∀ f, reference w f = none := by
  have base := accepted h
  simp only [check, Bool.and_eq_true, skip, reduced, Bool.false_eq_true, ↓reduceIte,
    List.all_eq_true, List.isEmpty_iff] at h
  refine ⟨(skips_iff base).mp skip, h.1.2, h.2, fun f => ?_⟩
  rw [← normalized base, distributed, skip]
  rfl

/-- Evaluate successive source pairs directly. This reference knows nothing
about packed positions, synchronization, rank IDs or shifted labels. -/
def rowScores (k : Nat) : List (Nat × Bool) → List Rat
  | [] | [_] => []
  | (x,_) :: (y,keep) :: rest =>
    let tail := rowScores k ((y,keep) :: rest)
    if keep then (score k x y : Rat) :: tail else tail

def sourceScores (w : Window) (k : Nat) : List Rat :=
  w.batches.flatMap fun b => b.flatMap (rowScores k)

private def tally (k : Nat) (ids : List Nat) (ys : List Int) : List Rat :=
  (ids.zip ys).filterMap fun (x,y) =>
    if y == ignoreId then none else some (score k x y)

private theorem row_length (xs : List (Nat × Bool)) :
    (xs.map Prod.fst).length = (rowTargets xs).length := by
  cases xs <;> simp [rowTargets]

private theorem tally_row (k : Nat) (xs : List (Nat × Bool)) :
    tally k (xs.map Prod.fst) (rowTargets xs) = rowScores k xs := by
  cases xs with
  | nil => rfl
  | cons a xs =>
    induction xs generalizing a with
    | nil => rfl
    | cons b xs ih =>
      rcases a with ⟨x,t⟩
      rcases b with ⟨y,u⟩
      have nz : (y : Int) ≠ ignoreId := by unfold ignoreId; omega
      specialize ih (y,u)
      cases u <;> simp [tally, rowTargets, rowScores, nz] at ih ⊢ <;> exact ih

private theorem tally_batch (k : Nat) (b : Batch) :
    tally k (inputs b) (targets b) = b.flatMap (rowScores k) := by
  induction b with
  | nil => rfl
  | cons xs b ih =>
    unfold tally inputs targets
    rw [List.flatten_cons, List.map_append, List.map_cons, List.flatten_cons,
      List.zip_append (row_length xs), List.filterMap_append, List.flatMap_cons]
    congr 1
    · exact tally_row k xs

private theorem indexed_zip {ids : List Nat} {ys : List Int} (h : ids.length = ys.length) :
    (ys.zipIdx.map fun (y,i) => (ids[i]?.getD 0, y)) = ids.zip ys := by
  apply List.ext_getElem (by simp [h])
  intro i hi _
  have bound : i < ids.length := by simpa [h] using hi
  simp [List.getElem_zipIdx, List.getElem?_eq_getElem bound]

theorem source_terms (w : Window) (k : Nat) :
    referenceTerms w (contribution w k) = sourceScores w k := by
  rw [referenceTerms, sourceScores]
  conv => rhs; rw [← List.zipIdx_map_fst 0 w.batches, List.flatMap_map]
  rw [List.flatMap_def, List.flatMap_def]
  apply congrArg List.flatten
  apply List.map_congr_left
  rintro ⟨b,i⟩ hi
  have hb : w.batches[i]? = some b := List.mem_zipIdx_iff_getElem?.mp hi
  have len : (inputs b).length = (targets b).length := by
    simp only [inputs, targets, List.length_map, List.length_flatten, List.map_map]
    congr 1
    exact List.map_congr_left (fun row _ => (List.length_map (f := Prod.fst)).symm.trans
      (row_length row))
  simp only [terms, contribution, batchAt, Nat.add_sub_cancel_left, Nat.div_add_mod,
    hb, Option.getD_some]
  rw [← tally_batch, tally, ← indexed_zip len, List.filterMap_map]
  rfl

/-- The measured result is the exact arithmetic mean of independent,
within-row successor scores. The hypotheses contain only executable checks,
a non-skipped observation, and selection of an output coordinate. -/
theorem source_mean (h : check w o p = true) (run : o.update = true)
    {xs : List Int} (seen : xs = p.single ∨ ∃ r ∈ p.ranks, xs = r.values) (hk : k < 65) :
    0 < (sourceScores w k).length ∧
    (sourceScores w k).sum / ((sourceScores w k).length : Rat) = (coordinate xs k : Rat) := by
  have eq := (measured_mean h run seen hk).2.2
  rw [reference, source_terms] at eq
  split at eq
  · contradiction
  · exact ⟨by omega, Option.some.inj eq⟩

end Packing.Measured
