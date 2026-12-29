import Packing.Loss
import Init.Data.Rat.Lemmas

/-!
A single accumulation window in step-major, then rank-major order. Inputs
are packed samples with an independent completion bit per source token.
The reference objective sums over individual active logits in the window.
-/
namespace Packing.Accumulation

abbrev Batch := List (List (Nat × Bool))

structure Window where
  world : Nat
  accumulation : Nat
  start : Nat
  total : Nat
  batches : List Batch
  deriving Repr

structure Micro where
  step : Nat
  rank : Nat
  targets : List Int
  count : Nat
  numerator : Nat
  denominator : Nat
  sync : Bool
  deriving DecidableEq, Repr

structure Observation where
  globalCount : Nat
  update : Bool
  micros : List Micro
  deriving DecidableEq, Repr

/-- Only a successor within the same sample can contribute. -/
def rowTargets : List (Nat × Bool) → List Int
  | [] => []
  | _ :: xs => xs.map (fun (id, keep) => if keep then Int.ofNat id else ignoreId) ++ [ignoreId]

theorem successor (first : Nat × Bool) (xs : List (Nat × Bool))
    {p y : Nat} {keep : Bool} (h : xs[p]? = some (y, keep)) :
    (rowTargets (first :: xs))[p]? = some (if keep then Int.ofNat y else ignoreId) := by
  have hp := (List.getElem?_eq_some_iff.mp h).choose
  rw [rowTargets, List.getElem?_append_left (by simpa using hp), List.getElem?_map, h]
  rfl

theorem boundary (first : Nat × Bool) (xs : List (Nat × Bool)) :
    (rowTargets (first :: xs))[xs.length]? = some ignoreId := by
  simp [rowTargets]

def targets (b : Batch) := (b.map rowTargets).flatten

def size (w : Window) := min w.accumulation (w.total - w.start)

def valid (w : Window) : Bool :=
  decide (0 < w.world) && decide (0 < w.accumulation) && decide (w.start < w.total) &&
  w.start % w.accumulation == 0 && w.batches.length == size w * w.world

def tokens (w : Window) := (w.batches.map (fun b => supervised (targets b))).sum

def expected (w : Window) (n : Nat) (entry : Batch × Nat) : Micro :=
  let i := entry.2
  let ys := targets entry.1
  ⟨w.start + i / w.world, i % w.world, ys, supervised ys,
    if n == 0 then 0 else w.world, if n == 0 then 1 else n,
    n != 0 && i / w.world + 1 == size w⟩

def plan (w : Window) : Observation :=
  let n := tokens w
  ⟨n, n != 0, w.batches.zipIdx.map (expected w n)⟩

def check (w : Window) (o : Observation) := valid w && decide (o = plan w)

theorem schedule {w : Window} {o : Observation} (h : check w o = true) :
    0 < w.world ∧ 0 < w.accumulation ∧ w.start < w.total ∧
    w.start % w.accumulation = 0 ∧ w.batches.length = size w * w.world ∧ o = plan w := by
  simp only [check, valid, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  exact ⟨h.1.1.1.1.1, h.1.1.1.1.2, h.1.1.1.2, h.1.1.2, h.1.2, h.2⟩

theorem skips_iff {w : Window} {o : Observation} (h : check w o = true) :
    o.update = false ↔ tokens w = 0 := by
  simp [(schedule h).2.2.2.2.2, plan]

/-- Contributions can depend on the entire context via (step,rank,logit).
Use one such function for loss and one per parameter coordinate. -/
abbrev Contribution := Nat → Nat → Nat → Int → Rat

def terms (f : Contribution) (step rank : Nat) (ys : List Int) : List Rat :=
  ys.zipIdx.filterMap fun (y, p) => if y == ignoreId then none else some (f step rank p y)

theorem terms_count (f : Contribution) (step rank : Nat) (ys : List Int) :
    (terms f step rank ys).length = supervised ys := by
  suffices ∀ i, ((ys.zipIdx i).filterMap fun (y, p) =>
      if y == ignoreId then none else some (f step rank p y)).length = supervised ys from this 0
  induction ys with
  | nil => intro; rfl
  | cons y ys ih =>
    intro i
    by_cases hy : y = ignoreId <;>
      simp [List.zipIdx_cons, hy, supervised] at * <;> exact ih _

def referenceTerms (w : Window) (f : Contribution) : List Rat :=
  w.batches.zipIdx.flatMap fun (b, i) =>
    terms f (w.start + i / w.world) (i % w.world) (targets b)

theorem reference_count (w : Window) (f : Contribution) :
    (referenceTerms w f).length = tokens w := by
  simp only [referenceTerms, List.length_flatMap, terms_count, tokens]
  congr 1
  conv => rhs; rw [← List.zipIdx_map_fst 0 w.batches]
  rw [List.map_map]
  rfl

def weighted (f : Contribution) (m : Micro) : Rat :=
  (terms f m.step m.rank m.targets).sum / (m.denominator : Rat) * (m.numerator : Rat)

def distributed (w : Window) (o : Observation) (f : Contribution) : Option Rat :=
  if o.update then some ((o.micros.map (weighted f)).sum / (w.world : Rat)) else none

def reference (w : Window) (f : Contribution) : Option Rat :=
  let xs := referenceTerms w f
  if xs.length = 0 then none else some (xs.sum / (xs.length : Rat))

private theorem accumulate (w : Window) (f : Contribution) (n : Nat) (hn : n ≠ 0)
    (xs : List (Batch × Nat)) :
    ((xs.map (expected w n)).map (weighted f)).sum =
    (xs.flatMap fun (b, i) =>
      terms f (w.start + i / w.world) (i % w.world) (targets b)).sum /
      (n : Rat) * (w.world : Rat) := by
  induction xs with
  | nil => simp [Rat.div_def]
  | cons x xs ih =>
    rw [List.map_cons, List.map_cons, List.sum_cons, ih, List.flatMap_cons, List.sum_append]
    simp [weighted, expected, hn, Rat.div_def, Rat.add_mul]

/-- Linear accumulation and DDP averaging cancel the world-size factor. -/
theorem normalized {w : Window} {o : Observation} (h : check w o = true)
    (f : Contribution) : distributed w o f = reference w f := by
  obtain ⟨hw, _, _, _, _, rfl⟩ := schedule h
  have nz : (w.world : Rat) ≠ 0 := by simp [Nat.ne_of_gt hw]
  unfold distributed reference plan
  simp only [reference_count]
  by_cases hn : tokens w = 0
  · simp [hn]
  · simp only [hn, ↓reduceIte, bne_iff_ne, ne_eq, not_false_eq_true, accumulate w f _ hn,
      Rat.mul_div_cancel nz]
    rfl

end Packing.Accumulation
