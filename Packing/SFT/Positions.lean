import Packing.SFT.Compatibility

/-!
Two upstream algorithms connect the observed positions to the mask.
TRL 0.26.2 writes a signed reset at each cut and takes an inclusive sum.
Transformers 4.57.3 reconstructs sequence indices by accumulating adjacent
differences unequal to one. Consecutive singletons require the zero
difference to count as a boundary.
-/

namespace Packing.SFT

/-- Increment vector before the collator's cumulative sum. The next reset
cancels the final local position of the current row. -/
def increments (reset : Int) : List Nat → List Int
  | [] => []
  | n :: ns => reset :: (List.replicate (n-1) 1 ++ increments (-(Int.ofNat (n-1))) ns)

def inclusiveSum (start : Int) (ds : List Int) := (ds.scanl (· + ·) start).tail

private theorem sum_ones (p n : Nat) (ds : List Int) :
    inclusiveSum p (List.replicate n 1 ++ ds) =
      (List.range' (p+1) n).map Int.ofNat ++ inclusiveSum (Int.ofNat (p+n)) ds := by
  induction n generalizing p with
  | zero => simp
  | succ n ih =>
    rw [List.replicate_succ, List.cons_append, List.range'_succ, List.map_cons, List.cons_append]
    have step (acc : Int) (ys : List Int) :
        inclusiveSum acc (1 :: ys) = (acc+1) :: inclusiveSum (acc+1) ys := by
      cases ys <;> simp [inclusiveSum, List.scanl_cons]
    rw [step, show (p : Int)+1 = ((p+1 : Nat) : Int) by omega, ih (p+1)]
    rw [show p+1+n = p+(n+1) by omega]
    rfl

/-- Positive lengths make the collator's reset vector exactly reproduce
the concatenation of independent zero-based position ranges. -/
theorem position_scan {ns : List Nat} (pos : ∀ n ∈ ns, 0 < n) (start : Int) :
    inclusiveSum start (increments (-start) ns) = (positions ns).map Int.ofNat := by
  induction ns generalizing start with
  | nil => rfl
  | cons n ns ih =>
    have hn := pos n (by simp)
    cases n with
    | zero => contradiction
    | succ m =>
      have step (ds : List Int) :
          inclusiveSum start (-start :: ds) = 0 :: inclusiveSum 0 ds := by
        cases ds <;> simp [inclusiveSum, List.scanl_cons, show start + -start = 0 by omega]
      have hr : positions ((m+1) :: ns) = List.range (m+1) ++ positions ns := rfl
      rw [increments, step, Nat.add_sub_cancel, hr, List.range_eq_range', List.range'_succ]
      have tail := sum_ones 0 m (increments (-(Int.ofNat m)) ns)
      simp only [Nat.zero_add, Int.natCast_zero] at tail
      rw [tail, ih (fun n h => pos n (by simp [h]))]
      simp

/-- The expected next position implements the signed-difference test
without truncated subtraction. Each failed test increments the running
owner index before writing it. -/
def scanOwners (expected owner : Nat) : List Nat → List Nat
  | [] => []
  | p :: ps =>
    let i := if p = expected then owner else owner + 1
    i :: scanOwners (p+1) i ps

/-- The first difference is one by construction, even when the initial
position is nonzero. -/
def inferredOwners (pos : List Nat) := scanOwners (pos.headD 0) 0 pos

private theorem scan_run (p n i : Nat) (ps : List Nat) :
    scanOwners p i (List.range' p n ++ ps) =
      List.replicate n i ++ scanOwners (p+n) i ps := by
  induction n generalizing p with
  | zero => simp
  | succ n ih =>
    rw [List.range'_succ, List.cons_append, scanOwners, ite_eq_left rfl, ih, List.replicate_succ]
    rw [show p+1+n = p+(n+1) by omega]
    rfl

private theorem infer_rows {ns : List Nat} (pos : ∀ n ∈ ns, 0 < n) (expected i : Nat) :
    scanOwners expected i (positions ns) =
      ((ns.zipIdx (if 0 = expected then i else i+1)).map
        fun pair => List.replicate pair.1 pair.2).flatten := by
  induction ns generalizing expected i with
  | nil => rfl
  | cons n ns ih =>
    have hn := pos n (by simp)
    cases n with
    | zero => contradiction
    | succ m =>
      have hr : positions ((m+1) :: ns) = List.range (m+1) ++ positions ns := rfl
      rw [hr, List.range_eq_range', List.range'_succ, List.cons_append, scanOwners, scan_run,
        ih (fun n h => pos n (by simp [h])), ite_eq_right (show 0 ≠ 0+1+m by omega), List.zipIdx_cons, List.map_cons,
        List.flatten_cons, List.replicate_succ]
      rfl

theorem inferred_eq {ns : List Nat} (pos : ∀ n ∈ ns, 0 < n) :
    inferredOwners (positions ns) = owners ns := by
  have head : (positions ns).headD 0 = 0 := by
    cases ns with
    | nil => rfl
    | cons n ns =>
      have hn := pos n (by simp)
      cases n with
      | zero => contradiction
      | succ m => simp [positions, List.range_succ_eq_map]
  rw [inferredOwners, head, infer_rows pos, ite_eq_left rfl]
  rfl

/-- Equality of inferred sequence IDs in addition to causality. -/
def InferredVisible (pos : List Nat) (q k : Nat) :=
  k ≤ q ∧ ∃ s, (inferredOwners pos)[q]? = some s ∧ (inferredOwners pos)[k]? = some s

theorem owner_iff {ns : List Nat} {i s : Nat} :
    (owners ns)[i]? = some s ↔ InRow (cu ns) s i := by
  constructor
  · intro hi
    have bound := (List.getElem?_eq_some_iff.mp hi).choose
    rw [owners_length] at bound
    obtain ⟨r, p, hr, rfl⟩ := cover bound
    have eq := Option.some.inj ((owner_at hr).symm.trans hi)
    exact inRow_iff.mpr ⟨p, eq ▸ hr, by rw [eq]⟩
  · intro hi
    obtain ⟨p, hp, rfl⟩ := inRow_iff.mp hi
    exact owner_at hp

variable {src : Source} {t : Trace}

theorem checked_positive (h : check src t = true) : ∀ n ∈ src.ns, 0 < n := by
  intro n hn
  obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hn
  exact (check_iff.mp h).1.ordered_inputs.positive row hr

theorem checked_position_scan (h : check src t = true) :
    inclusiveSum 0 (increments 0 src.ns) = t.positionIds.map Int.ofNat := by
  have eq := position_scan (checked_positive h) 0
  rw [Int.neg_zero] at eq
  rw [(check_iff.mp h).2]
  exact eq

theorem checked_inferred_owners (h : check src t = true) :
    inferredOwners t.positionIds = owners src.ns := by
  rw [(check_iff.mp h).2]
  exact inferred_eq (checked_positive h)

/-- For every index pair, including out-of-range ones, the pinned
position-based inference rule gives the observed contiguous support. -/
theorem checked_visible_iff_inferred (h : check src t = true) (q k : Nat) :
    Visible t.firstKey q k ↔ InferredVisible t.positionIds q k := by
  simp only [InferredVisible, checked_inferred_owners h, owner_iff]
  rw [(check_iff.mp h).2]
  exact visible_iff_attends

/-- With only the global causal triangle, every earlier-row key becomes
visible at a later-row query. This quantifies the all-ones control. -/
theorem global_causal_leak {s r p u : Nat} (h : check src t = true)
    (hq : Address src.ns s p) (hk : Address src.ns r u) (earlier : r < s) :
    base src.ns r + u ≤ base src.ns s + p ∧
    ¬Visible t.firstKey (base src.ns s + p) (base src.ns r + u) := by
  have before := hk.before earlier
  rw [checked_attention h hq hk]
  omega

end Packing.SFT
