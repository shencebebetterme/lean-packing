import Packing.Layout

/-!
For causal self-attention the query and key partitions coincide.
A row of the allowed-key mask can be encoded in O(1) space as the lower
endpoint of a closed interval ending at the query. This representation
only describes contiguous causal support, not arbitrary sparse masks.
-/

namespace Packing

def positions (ns : List Nat) := (ns.map List.range).flatten

def owners (ns : List Nat) :=
  (ns.zipIdx.map fun pair => List.replicate pair.1 pair.2).flatten

/-- Reconstruct each first visible key from the local position IDs. -/
def starts (pos : List Nat) := List.zipWith (· - ·) (List.range pos.length) pos

def Visible (lo : List Nat) (q k : Nat) := ∃ l, lo[q]? = some l ∧ l ≤ k ∧ k ≤ q

/-- Block-diagonal causal relation, defined using cumulative lengths alone. -/
def Attends (cuts : List Nat) (q k : Nat) :=
  k ≤ q ∧ ∃ s, InRow cuts s q ∧ InRow cuts s k

variable {ns : List Nat} {s r p u q k : Nat}

private theorem position_lengths : lengths (ns.map List.range) = ns := by
  simp [lengths, Function.comp_def]

private theorem owner_lengths :
    lengths (ns.zipIdx.map fun pair => List.replicate pair.1 pair.2) = ns := by
  simp [lengths, Function.comp_def, List.zipIdx_map_fst]

@[simp] theorem positions_length : (positions ns).length = ns.sum :=
  List.length_flatten.trans (congrArg List.sum position_lengths)

@[simp] theorem owners_length : (owners ns).length = ns.sum :=
  List.length_flatten.trans (congrArg List.sum owner_lengths)

@[simp] theorem starts_length (pos : List Nat) : (starts pos).length = pos.length := by
  simp [starts]

theorem position_at (h : Address ns s p) : (positions ns)[base ns s + p]? = some p := by
  obtain ⟨m, hm, hp⟩ := h
  have hr : (ns.map List.range)[s]? = some (List.range m) := by
    rw [List.getElem?_map, hm]
    rfl
  have get := flatten_token hr (p := p) (by simpa using hp)
  rw [position_lengths, List.getElem?_range hp] at get
  exact get

theorem owner_at (h : Address ns s p) : (owners ns)[base ns s + p]? = some s := by
  obtain ⟨m, hm, hp⟩ := h
  have hr : (ns.zipIdx.map fun pair => List.replicate pair.1 pair.2)[s]? =
      some (List.replicate m s) := by
    simp only [List.getElem?_map, List.getElem?_zipIdx, hm, Option.map_some, Nat.zero_add]
  have get := flatten_token hr (p := p) (by simpa using hp)
  rw [owner_lengths, List.getElem?_replicate, ite_eq_left hp] at get
  exact get

theorem start_at (h : Address ns s p) :
    (starts (positions ns))[base ns s + p]? = some (base ns s) := by
  rw [starts, List.getElem?_zipWith, positions_length, List.getElem?_range h.bound, position_at h]
  simp

/-- Isolation and completeness. Each within-row causal edge is retained. -/
theorem attends_iff_local (hq : Address ns s p) (hk : Address ns r u) :
    Attends (cu ns) (base ns s + p) (base ns r + u) ↔ s = r ∧ u ≤ p := by
  have query := (inRow_iff (t := base ns s + p)).mpr ⟨_, hq, rfl⟩
  have key := (inRow_iff (t := base ns r + u)).mpr ⟨_, hk, rfl⟩
  constructor
  · rintro ⟨hle, j, hjq, hjk⟩
    have eq := (unique_row query hjq).trans (unique_row hjk key)
    subst r
    exact ⟨rfl, by omega⟩
  · rintro ⟨rfl, hle⟩
    exact ⟨by omega, s, query, key⟩

/-- The compact support checked in the trace agrees with the cut-based
mask on every pair of natural indices, including out-of-range queries. -/
theorem visible_iff_attends :
    Visible (starts (positions ns)) q k ↔ Attends (cu ns) q k := by
  constructor
  · rintro ⟨l, hl, hlow, hhigh⟩
    have hq := (List.getElem?_eq_some_iff.mp hl).choose
    rw [starts_length, positions_length] at hq
    obtain ⟨s, p, hp, rfl⟩ := cover hq
    have hbase := Option.some.inj (hl.symm.trans (start_at hp))
    refine ⟨hhigh, s, inRow_iff.mpr ⟨_, hp, rfl⟩, inRow_iff.mpr ?_⟩
    obtain ⟨n, hn, hpn⟩ := hp
    exact ⟨k - l, ⟨_, hn, by omega⟩, by omega⟩
  · rintro ⟨hhigh, s, hq, hk⟩
    obtain ⟨p, hp, rfl⟩ := inRow_iff.mp hq
    obtain ⟨u, _, rfl⟩ := inRow_iff.mp hk
    exact ⟨_, start_at hp, by omega, hhigh⟩

/-- The tokens a causal query may read, in key order. -/
def context (tokens lo : List Nat) (q : Nat) : List Nat :=
  match lo[q]? with
  | none => []
  | some l => (tokens.drop l).take (q+1-l)

/-- Equality of whole ordered input prefixes, sufficient for any deterministic
function of local position and prefix. No arithmetic on logits is assumed. -/
theorem context_eq_prefix {rows : Samples} {row : List Nat}
    (hs : rows[s]? = some row) (hp : p < row.length) :
    context rows.flatten (starts (positions (lengths rows))) (base (lengths rows) s + p) =
      row.take (p+1) := by
  rw [context, start_at (address_of_row hs hp)]
  simp only [flatten_at_base hs, Nat.add_assoc, Nat.add_sub_cancel_left]
  exact List.take_append_of_le_length hp

end Packing
