import Packing.Check

/-!
Whole-sample packing. A bin lists original row indices in execution order.
The witness may come from any packer. The checker verifies its coverage,
shape and capacity, independently of the heuristic used to generate it.
-/

namespace Packing.SFT

structure Sample where
  inputIds : List Nat
  completionMask : List Nat
  assistantMasks : List Nat
  deriving DecidableEq, Inhabited, Repr

structure Source where
  samples : List Sample
  bins : List (List Nat)
  maxLength : Nat
  deriving DecidableEq, Repr

def Source.order (src : Source) : List Nat := src.bins.flatten

/-- The default branch is unreachable on any index in an accepted plan. -/
def gather (samples : List Sample) (indices : List Nat) : List Sample :=
  let table := samples.toArray
  indices.map (fun i => table[i]?.getD default)

def Source.ordered (src : Source) := gather src.samples src.order

def Source.binned (src : Source) : List (List Sample) :=
  let table := src.samples.toArray
  src.bins.map (List.map fun i => table[i]?.getD default)

def ids (rows : List Sample) : Samples := rows.map Sample.inputIds

def tokenCount (rows : List Sample) := (lengths (ids rows)).sum

def Sample.Aligned (x : Sample) : Prop :=
  x.completionMask.length = x.inputIds.length ∧
  x.assistantMasks.length = x.inputIds.length ∧
  (∀ c ∈ x.completionMask, c ≤ 1) ∧ (∀ a ∈ x.assistantMasks, a ≤ 1)

def Sample.aligned (x : Sample) : Bool :=
  x.completionMask.length == x.inputIds.length &&
  x.assistantMasks.length == x.inputIds.length &&
  x.completionMask.all (· ≤ 1) && x.assistantMasks.all (· ≤ 1)

/-- Kernel-reducible comparison for replaying small concrete witnesses. -/
def covers (order : List Nat) (n : Nat) : Bool := order.isPerm (List.range n)

/-- Sorting permits a near-linear coverage test even with many short rows.
Comparing token buffers alone would miss duplicated identical samples. -/
def sortedCover (order : List Nat) (n : Nat) : Bool :=
  order.mergeSort (fun a b => decide (a ≤ b)) == List.range n

structure Admissible (src : Source) : Prop where
  inputs : Packing.Admissible (ids src.samples)
  masks : ∀ x ∈ src.samples, x.Aligned
  limit : 0 < src.maxLength ∧ src.maxLength ≤ maxI32
  permutation : src.order.Perm (List.range src.samples.length)
  capacity : ∀ b ∈ src.binned, b ≠ [] ∧ tokenCount b ≤ src.maxLength

def validSource (src : Source) : Bool :=
  validInput (ids src.samples) &&
  src.samples.all Sample.aligned &&
  (decide (0 < src.maxLength) && decide (src.maxLength ≤ maxI32)) &&
  covers src.order src.samples.length &&
  src.binned.all (fun b => !b.isEmpty && decide (tokenCount b ≤ src.maxLength))

variable {src : Source} {order : List Nat} {n : Nat}

theorem covers_iff : covers order n = true ↔ order.Perm (List.range n) := List.isPerm_iff

theorem sortedCover_iff : sortedCover order n = true ↔ order.Perm (List.range n) := by
  let le := fun a b : Nat => decide (a ≤ b)
  have sorted : (order.mergeSort le).Pairwise (· ≤ ·) := by
    have p := List.pairwise_mergeSort (le := le)
      (by simp [le]; omega) (by simp [le]; omega) order
    simpa [le] using p
  have perm := List.mergeSort_perm order le
  rw [sortedCover, beq_iff_eq]
  constructor
  · intro h
    exact perm.symm.trans (List.Perm.of_eq h)
  · intro h
    exact List.Perm.eq_of_pairwise (fun _ _ _ _ => Nat.le_antisymm) sorted
      (List.pairwise_lt_range.imp Nat.le_of_lt) (perm.trans h)

/-- Use the faster implementation only after establishing identical results. -/
@[csimp] theorem covers_eq_sorted : covers = sortedCover := by
  funext indices k
  rw [Bool.eq_iff_iff, covers_iff, sortedCover_iff]

theorem aligned_iff {x : Sample} : x.aligned = true ↔ x.Aligned := by
  simp [Sample.aligned, Sample.Aligned, List.all_eq_true, and_assoc]

theorem validSource_iff : validSource src = true ↔ Admissible src := by
  simp only [validSource, Bool.and_eq_true, validInput_iff, List.all_eq_true, aligned_iff,
    decide_eq_true_eq, covers_iff, Bool.not_eq_true', List.isEmpty_eq_false_iff]
  exact ⟨fun ⟨⟨⟨⟨h, m⟩, l⟩, p⟩, c⟩ => ⟨h, m, l, p, c⟩,
    fun h => ⟨⟨⟨⟨h.inputs, h.masks⟩, h.limit⟩, h.permutation⟩, h.capacity⟩⟩

/-- Exact multiplicity of every source index, even for equal samples. -/
theorem Admissible.index_count (h : Admissible src) (i : Nat) :
    src.order.count i = if i < src.samples.length then 1 else 0 := by
  simp only [h.permutation.count_eq i, List.nodup_range.count, List.mem_range]

theorem gather_range (rows : List Sample) :
    gather rows (List.range rows.length) = rows := by
  apply List.ext_getElem?
  intro i
  by_cases hi : i < rows.length
  · rw [gather, List.getElem?_map, List.getElem?_range hi, Option.map_some,
      List.getElem?_toArray, List.getElem?_eq_getElem hi]
    rfl
  · have hn : rows.length ≤ i := by omega
    rw [List.getElem?_eq_none (l := rows) hn,
      List.getElem?_eq_none (by simpa [gather] using hn)]

theorem Admissible.rows_perm (h : Admissible src) : src.ordered.Perm src.samples := by
  have p : src.ordered.Perm (gather src.samples (List.range src.samples.length)) :=
    h.permutation.map _
  rw [gather_range] at p
  exact p

theorem Admissible.ordered_masks (h : Admissible src) {x : Sample} (hx : x ∈ src.ordered) :
    x.Aligned := h.masks x (h.rows_perm.mem_iff.mp hx)

theorem Admissible.origin (h : Admissible src) {s i : Nat} (hi : src.order[s]? = some i) :
    i < src.samples.length ∧ src.ordered[s]? = src.samples[i]? := by
  have lt := List.mem_range.mp (h.permutation.mem_iff.mp (List.mem_of_getElem? hi))
  refine ⟨lt, ?_⟩
  rw [Source.ordered, gather, List.getElem?_map, hi, Option.map_some,
    List.getElem?_toArray, List.getElem?_eq_getElem lt]
  rfl

theorem flatten_bins (src : Source) : src.binned.flatten = src.ordered := by
  rw [Source.ordered, gather, Source.order, List.map_flatten]
  rfl

end Packing.SFT
