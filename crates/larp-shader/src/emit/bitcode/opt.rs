//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::hash::{Hash, Hasher};

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Backward intra-block elision of dead-when-false masked selects.
/// Currently gated to Wave32 hosts in `shader::Shader::finish` until AMD RDNA
/// Wave64 runtime validation is added.
pub const MASKED_SELECT: u32 = 128;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | MASKED_SELECT;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

/// [`Module::heap_index_kinds`]: the index of a heap handle that is not marked non-uniform.
const UNIFORM_INDEX: u8 = 1;
/// [`Module::heap_index_kinds`]: the index of a heap handle marked non-uniform.
const NON_UNIFORM_INDEX: u8 = 2;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Per-instruction budget multiplier for intra-block backward walks in
/// [`Module::elide_masked_selects`]. Ties total work within any basic block
/// linearly to `blk.body.len()` so pathological interleaved predicate chains
/// (`c0..c(N-1), c0..c(N-1)`) cannot cause `O(N^2)` work.
const ELIDE_SELECT_WALK_BUDGET_PER_INST: usize = 32;
/// Minimum per-block walk budget so small blocks with a handful of selects are
/// never throttled.
const ELIDE_SELECT_MIN_BLOCK_BUDGET: usize = 64;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct ElideSelectStats {
    changed: bool,
    walk_steps: usize,
    resolve_steps: usize,
    budget_exhausted_blocks: usize,
}

/// Maximum instruction-ID hole tolerated inside a single dense [`SpanLut`] run.
/// Keeping gaps `<= 16` guarantees `lut.len() <= 16 * tracked_len` strictly
/// (`O(M)`, independent of `Module::insts.len()`) while turning candidate ID
/// lookups from `O(log M)` binary searches into a single L1-cached array load.
const SPAN_LUT_MAX_GAP: u32 = 16;

/// Segmented direct-indexed lookup table mapping sorted tracked instruction IDs
/// to compact local indices `0..tracked_len`.
#[derive(Default)]
struct SpanLut {
    /// Sorted disjoint `(base_id, end_id_inclusive, lut_offset)` runs.
    runs: Vec<(u32, u32, u32)>,
    /// Direct lookup slots holding `local_idx` or [`EMPTY_SLOT`].
    lut: Vec<u32>,
}

impl SpanLut {
    fn build(&mut self, sorted_insts: &[(u32, u32)]) {
        self.runs.clear();
        self.lut.clear();
        let Some(&(first_id, first_li)) = sorted_insts.first() else {
            return;
        };
        let last_id = sorted_insts[sorted_insts.len() - 1].0;
        let total_span = (last_id - first_id) as usize + 1;
        // Pack into one direct-indexed table whenever total span fits within the
        // same O(M) budget (`<= SPAN_LUT_MAX_GAP * M`), avoiding multi-run dispatch
        // across intra-block impure gaps or nearby candidate blocks.
        if total_span <= (SPAN_LUT_MAX_GAP as usize).saturating_mul(sorted_insts.len()) {
            self.lut.resize(total_span, EMPTY_SLOT);
            for &(id, li) in sorted_insts {
                self.lut[(id - first_id) as usize] = li;
            }
            self.runs.push((first_id, last_id, 0));
            return;
        }
        let mut run_base = first_id;
        let mut run_end = first_id;
        let mut run_off = 0u32;
        self.lut.push(first_li);
        for &(id, li) in &sorted_insts[1..] {
            let gap = id - run_end;
            if gap <= SPAN_LUT_MAX_GAP {
                if gap > 1 {
                    self.lut.resize(self.lut.len() + (gap - 1) as usize, EMPTY_SLOT);
                }
                self.lut.push(li);
                run_end = id;
            } else {
                self.runs.push((run_base, run_end, run_off));
                run_base = id;
                run_end = id;
                run_off = self.lut.len() as u32;
                self.lut.push(li);
            }
        }
        self.runs.push((run_base, run_end, run_off));
    }

    #[inline(always)]
    fn get(&self, id: u32) -> Option<u32> {
        let runs = self.runs.as_slice();
        match runs {
            [] => None,
            &[(base, end, off)] => {
                let delta = id.wrapping_sub(base);
                if delta <= end - base {
                    let v = self.lut[(off + delta) as usize];
                    if v != EMPTY_SLOT {
                        return Some(v);
                    }
                }
                None
            }
            _ if runs.len() <= 4 => {
                for &(base, end, off) in runs {
                    if id < base {
                        return None;
                    }
                    if id <= end {
                        let v = self.lut[(off + (id - base)) as usize];
                        return (v != EMPTY_SLOT).then_some(v);
                    }
                }
                None
            }
            _ => {
                let idx = runs.partition_point(|&(base, ..)| base <= id);
                if idx == 0 {
                    return None;
                }
                let (base, end, off) = runs[idx - 1];
                if id <= end {
                    let v = self.lut[(off + (id - base)) as usize];
                    if v != EMPTY_SLOT {
                        return Some(v);
                    }
                }
                None
            }
        }
    }
}

/// Reusable, hash-free scratch arena for [`Module::elide_masked_selects`].
///
/// Every container is a plain `Vec` (so per-block `clear()` is strictly `O(1)`)
/// reused across fixpoint rounds of [`Module::optimise`] with zero whole-module
/// `self.insts.len()` arrays. Peak scratch scales as
/// `O(M + max S_blk + B_total + F)` — tracked pure span instructions (`M`),
/// maximum per-block `Select` count across inspected blocks including rejected
/// ones (`max S_blk`), total block count (`B_total`, including unreachable
/// blocks in the reachability bitmap), and declared functions (`F`) — keeping
/// unrelated non-select ALU filler instructions out of heap allocation.
#[derive(Default)]
struct ElideSelectScratch {
    reached: Vec<bool>,
    reach_stack: Vec<usize>,
    /// Precomputed per-function purity tag (`0` = impure, `1..=5` = pure DXIL op class)
    /// sized to `self.funcs.len()` to avoid string matching inside hot loops.
    func_pure_kind: Vec<u8>,
    /// `(blk_id, first_sel_pos, last_sel_pos, sels_start, sels_end, local_start, local_end)`
    /// for reachable blocks with at least one triggerable predicate (`sel_count >= 2`
    /// or intra-block `i1 and` predicate implication).
    cand_blocks: Vec<(usize, u32, u32, u32, u32, u32, u32)>,
    /// Sorted `(inst_id, local_idx)` pairs for tracked pure instructions inside
    /// candidate `[first_sel..=last_sel]` spans, indexed via [`SpanLut`].
    sorted_insts: Vec<(u32, u32)>,
    span_lut: SpanLut,
    total_uses: Vec<u32>,
    /// Pre-sorted per-candidate-block selects `(cond_id, body_pos, sid)` collected
    /// once in Step 1 (`[sels_start..sels_end]` per block) so Step 4 never re-scans
    /// or re-sorts block bodies.
    all_sels: Vec<(u32, u32, u32)>,
    /// Distinct sorted predicate instruction IDs in the current block (`0..P`).
    blk_cond_ids: Vec<u32>,
    /// `(first_body_pos, ci)` ordering predicates deterministically by first use.
    blk_cond_order: Vec<(u32, u32)>,
    /// Contiguous `[start, end)` slices into `blk_sels` for each `ci in 0..P`.
    sel_range: Vec<(u32, u32)>,
    /// Per-block `i1 and` predicate descendant pairs `(anc_ci, depth, k_ci)`
    /// sorted by `(anc_ci, depth, k_ci)` so the 63-descendant cap always keeps
    /// shallowest descendants first.
    desc_pairs: Vec<(u32, u8, u32)>,
    /// Contiguous `[start, end)` slices into `desc_pairs` for each `anc_ci in 0..P`
    /// (length capped at 63 so `valid_cs.len() <= 64`).
    desc_range: Vec<(u32, u32)>,
    in_valid: Vec<u32>,
    valid_cs: Vec<u32>,
    /// Per-block backward-walk state sized only to `local_end - local_start`.
    rem_gen: Vec<u32>,
    rem_val: Vec<u32>,
    masked_gen: Vec<u32>,
    replaced_in_blk: Vec<bool>,
    queue: Vec<u32>,
    /// Indices into `cand_blocks` that committed at least one replacement.
    modified_cands: Vec<usize>,
    /// Sparse replacement & path-compression tables sized only to replaced selects.
    repl_pairs: Vec<(u32, V)>,
    resolved: Vec<Option<V>>,
    resolve_mark: Vec<u32>,
    chain: Vec<u32>,
    /// Dense local-index map (`0..tracked_len`) populated only when `repl_pairs`
    /// is non-empty for `O(1)` scoped operand rewrites.
    resolved_by_local: Vec<Option<V>>,
}

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn inst_key_hash(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            h.add(2);
            h.add(u64::from(*p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            for a in args {
                a.hash(&mut h);
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(insts: &[Inst], types: &[TypeDef], a_idx: u32, b_idx: u32) -> bool {
    let ia = &insts[a_idx as usize];
    let ib = &insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => p1 == p2 && x1 == x2 && y1 == y2,
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => f1 == f2 && args1 == args2,
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, insts: &[Inst], types: &[TypeDef], i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(insts, types, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(insts, types, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
        }
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & MASKED_SELECT != 0 {
            self.optimise_masked(passes);
            return;
        }
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..4 {
                let mut changed = self.merge(passes);
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
    }

    fn optimise_masked(&mut self, passes: u32) {
        let needs_merge = passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0;
        let mut scratch = ElideSelectScratch::default();
        for _ in 0..4 {
            let mut changed = needs_merge && self.merge(passes);
            if passes & FOLD != 0 {
                changed |= self.prune();
            }
            let reached = if passes & DEAD != 0 {
                Some(self.drop_dead_insts())
            } else {
                None
            };
            changed |= self.elide_masked_selects_with_scratch(&mut scratch, reached.as_deref());
            if !changed {
                break;
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
    }

    fn fill_func_pure_kind(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(self.funcs.len());
        for f in &self.funcs {
            let kind = match f.name.as_str() {
                "dx.op.unary.f32" | "dx.op.unary.f16" => 1,
                "dx.op.unaryBits.i32" => 2,
                "dx.op.binary.f32" | "dx.op.binary.f16" | "dx.op.binary.i32" => 3,
                "dx.op.tertiary.f32" | "dx.op.tertiary.f16" | "dx.op.tertiary.i32" => 4,
                "dx.op.legacyF32ToF16" | "dx.op.legacyF16ToF32" => 5,
                _ => 0,
            };
            out.push(kind);
        }
    }

    /// Whether instruction `id` is a strictly pure, total, per-lane scalar op
    /// whose inactive-lane inputs can never trap, read/write memory, or leak
    /// across lanes/quads. Explicitly excludes quad derivatives (`83..=86`),
    /// wave/quad intrinsics, memory/texture/handle/barrier/atomic/discard ops,
    /// `Phi`, `Extract`, integer division/remainder, float-to-int casts, and
    /// non-constant or out-of-range shifts.
    #[inline]
    fn is_pure_lane_scalar_op(&self, id: u32, func_pure_kind: &[u8]) -> bool {
        let inst = &self.insts[id as usize];
        match &inst.op {
            Op::Bin(op, _, b) => match op {
                Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor => true,
                Bin::UDiv | Bin::SDiv => {
                    matches!(self.types[inst.ty.0 as usize], TypeDef::Float | TypeDef::Double)
                }
                Bin::URem => false,
                Bin::Shl | Bin::LShr | Bin::AShr => self
                    .int_bits(inst.ty)
                    .is_some_and(|w| self.int_k(*b).is_some_and(|(_, k)| k < u64::from(w))),
            },
            Op::Cast(
                Cast::Bitcast
                | Cast::Trunc
                | Cast::ZExt
                | Cast::SExt
                | Cast::UiToFp
                | Cast::SiToFp,
                _,
            ) => true,
            Op::Cmp(..) | Op::Select(..) => true,
            Op::Call(f, args) => {
                let kind = func_pure_kind[*f as usize];
                if kind == 0 {
                    return false;
                }
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return false;
                };
                match kind {
                    // Pure per-lane scalar unary float ops ONLY (FAbs=6 .. Round_z=29);
                    // strictly excludes DerivCoarse/Fine (83..=86). Enforce exact arity
                    // so every queued pure op visits at most 4 operands.
                    1 => args.len() == 2 && (6..=29).contains(&code),
                    2 => args.len() == 2 && (30..=34).contains(&code),
                    3 => args.len() == 3 && (35..=40).contains(&code),
                    4 => args.len() == 4 && (46..=53).contains(&code),
                    5 => args.len() == 2 && matches!(code, 130 | 131),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Bit-exact intra-block backward elimination of predicated `select(c, t, f)`
    /// temporaries whose every reachable consumer lives in the same basic block
    /// and ignores the value whenever `c == false`.
    ///
    /// Confining propagation strictly to intra-block uses guarantees
    /// `delta cross-block live-in <= 0` (replacing `s = select(c, t, f)` with `t`
    /// inside `s`'s own block never adds any value to any block's `live-in` set,
    /// while killing dead `f` live ranges and collapsing chained predicated
    /// arithmetic directly).
    #[cfg(test)]
    fn elide_masked_selects_inner(&mut self) -> ElideSelectStats {
        let mut scratch = ElideSelectScratch::default();
        self.elide_masked_selects_with_scratch_stats(&mut scratch, None)
    }

    fn elide_masked_selects_with_scratch(
        &mut self,
        scratch: &mut ElideSelectScratch,
        known_reached: Option<&[bool]>,
    ) -> bool {
        self.elide_masked_selects_with_scratch_stats(scratch, known_reached)
            .changed
    }

    #[inline(never)]
    fn elide_masked_selects_with_scratch_stats(
        &mut self,
        scratch: &mut ElideSelectScratch,
        known_reached: Option<&[bool]>,
    ) -> ElideSelectStats {
        let mut stats = ElideSelectStats::default();
        if self.blocks.is_empty() || self.insts.is_empty() {
            return stats;
        }
        let single_block = self.blocks.len() == 1;
        let reached_slice: &[bool] = if single_block {
            &[true]
        } else {
            match known_reached {
                Some(r) if r.len() == self.blocks.len() => r,
                _ => {
                    self.fill_reached(&mut scratch.reached, &mut scratch.reach_stack);
                    &scratch.reached
                }
            }
        };

        // 1. Identify reachable candidate blocks that actually have at least one
        //    triggerable predicate (`sel_count >= 2` or an intra-block `i1 and`
        //    implication edge). Filtering unrelated-predicate blocks here avoids
        //    both Step 2 span indexing and the Step 3 module-wide use scan, and
        //    retains pre-sorted `all_sels` slices so Step 4 never re-scans or re-sorts.
        scratch.cand_blocks.clear();
        scratch.all_sels.clear();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached_slice[b] || blk.body.len() < 2 {
                continue;
            }
            let sels_start = scratch.all_sels.len();
            let mut first_sel = u32::MAX;
            let mut last_sel = 0u32;
            for (pos, &id) in blk.body.iter().enumerate() {
                if let Op::Select(V::Inst(c), _, _) = self.insts[id as usize].op {
                    let p = pos as u32;
                    if first_sel == u32::MAX {
                        first_sel = p;
                    }
                    last_sel = p;
                    scratch.all_sels.push((c, p, id));
                }
            }
            if scratch.all_sels.len() - sels_start < 2 {
                scratch.all_sels.truncate(sels_start);
                continue;
            }
            let blk_sels = &mut scratch.all_sels[sels_start..];
            blk_sels.sort_unstable_by_key(|&(c, pos, _)| (c, pos));
            let mut has_trigger = false;
            for w in blk_sels.windows(2) {
                if w[0].0 == w[1].0 {
                    has_trigger = true;
                    break;
                }
            }
            if !has_trigger {
                // Distinct predicates only: check whether any `i1 and` condition
                // has an ancestor (depth <= 4) among the block's predicates.
                scratch.blk_cond_ids.clear();
                let mut any_and = false;
                for &(c, _, _) in blk_sels.iter() {
                    scratch.blk_cond_ids.push(c);
                    if matches!(self.insts[c as usize].op, Op::Bin(Bin::And, _, _))
                        && self.int_bits(self.insts[c as usize].ty) == Some(1)
                    {
                        any_and = true;
                    }
                }
                if any_and {
                    'probe: for &k_id in &scratch.blk_cond_ids {
                        if !matches!(self.insts[k_id as usize].op, Op::Bin(Bin::And, _, _)) {
                            continue;
                        }
                        let mut anc_q: [(u32, u8); 31] = [(0, 0); 31];
                        anc_q[0] = (k_id, 0);
                        let mut q_head = 0usize;
                        let mut q_len = 1usize;
                        while q_head < q_len {
                            let (cur, depth) = anc_q[q_head];
                            q_head += 1;
                            if depth >= 4 || self.int_bits(self.insts[cur as usize].ty) != Some(1) {
                                continue;
                            }
                            let Op::Bin(Bin::And, a, b_op) = self.insts[cur as usize].op else {
                                continue;
                            };
                            for op in [a, b_op] {
                                let V::Inst(parent) = op else { continue };
                                if scratch.blk_cond_ids.binary_search(&parent).is_ok() {
                                    has_trigger = true;
                                    break 'probe;
                                }
                                if !anc_q[..q_len].iter().any(|&(id, _)| id == parent)
                                    && q_len < anc_q.len()
                                {
                                    anc_q[q_len] = (parent, depth + 1);
                                    q_len += 1;
                                }
                            }
                        }
                    }
                }
            }
            if has_trigger {
                scratch.cand_blocks.push((
                    b,
                    first_sel,
                    last_sel,
                    sels_start as u32,
                    scratch.all_sels.len() as u32,
                    0,
                    0,
                ));
            } else {
                scratch.all_sels.truncate(sels_start);
            }
        }
        if scratch.cand_blocks.is_empty() {
            return stats;
        }

        // 2. Index ONLY pure instructions inside candidate `[first_sel..=last_sel]`
        //    spans in exact block-body order, and build the segmented O(M) `SpanLut`.
        if scratch.func_pure_kind.len() != self.funcs.len() {
            self.fill_func_pure_kind(&mut scratch.func_pure_kind);
        }
        scratch.sorted_insts.clear();
        let mut next_local = 0u32;
        let mut min_cand_id = u32::MAX;
        let mut max_cand_id = 0u32;
        let mut is_sorted = true;
        let mut prev_id = 0u32;
        for entry in &mut scratch.cand_blocks {
            let (b, first_sel, last_sel, _, _, ref mut local_start, ref mut local_end) = *entry;
            *local_start = next_local;
            for &id in &self.blocks[b].body[first_sel as usize..=last_sel as usize] {
                if self.is_pure_lane_scalar_op(id, &scratch.func_pure_kind) {
                    if next_local > 0 && id < prev_id {
                        is_sorted = false;
                    }
                    prev_id = id;
                    scratch.sorted_insts.push((id, next_local));
                    next_local += 1;
                    min_cand_id = min_cand_id.min(id);
                    max_cand_id = max_cand_id.max(id);
                }
            }
            *local_end = next_local;
        }
        if !is_sorted {
            scratch.sorted_insts.sort_unstable_by_key(|&(id, _)| id);
        }
        scratch.span_lut.build(&scratch.sorted_insts);

        let tracked_len = next_local as usize;
        scratch.total_uses.clear();
        scratch.total_uses.resize(tracked_len, 0);

        // 3. Count exact module-wide uses ONLY for tracked candidate instructions
        //    using O(1) `SpanLut` indexing (specializing the dominant single-run case
        //    and skipping the unreachable prefix `[0..first_sel]` on acyclic
        //    single-block modules).
        let single_acyclic_start = if single_block {
            let blk0 = &self.blocks[0];
            let self_edge = matches!(
                blk0.term,
                Some(Term::Br(0) | Term::CondBr(_, 0, _) | Term::CondBr(_, _, 0))
            );
            if !self_edge && blk0.phis.is_empty() {
                Some(scratch.cand_blocks[0].1 as usize)
            } else {
                None
            }
        } else {
            None
        };
        if let &[(base, end, off)] = scratch.span_lut.runs.as_slice() {
            let lut =
                &scratch.span_lut.lut[off as usize..off as usize + (end - base) as usize + 1];
            let total_uses = &mut scratch.total_uses;
            let mut bump = |v: V| {
                if let V::Inst(id) = v
                    && let Some(&li) = lut.get(id.wrapping_sub(base) as usize)
                    && li != EMPTY_SLOT
                {
                    total_uses[li as usize] = total_uses[li as usize].saturating_add(1);
                }
            };
            if let Some(start_pos) = single_acyclic_start {
                let blk = &self.blocks[0];
                for &id in &blk.body[start_pos..] {
                    for_each_operand(&self.insts[id as usize].op, &mut bump);
                }
                if let Some(Term::CondBr(c, ..)) = blk.term {
                    bump(c);
                }
            } else {
                for (b, blk) in self.blocks.iter().enumerate() {
                    if !reached_slice[b] {
                        continue;
                    }
                    for &p in &blk.phis {
                        for_each_operand(&self.insts[p as usize].op, &mut bump);
                    }
                    for &id in &blk.body {
                        for_each_operand(&self.insts[id as usize].op, &mut bump);
                    }
                    if let Some(Term::CondBr(c, ..)) = blk.term {
                        bump(c);
                    }
                }
            }
        } else {
            let span_lut = &scratch.span_lut;
            let total_uses = &mut scratch.total_uses;
            let mut bump = |v: V| {
                if let V::Inst(id) = v
                    && id >= min_cand_id
                    && id <= max_cand_id
                    && let Some(li) = span_lut.get(id)
                {
                    total_uses[li as usize] = total_uses[li as usize].saturating_add(1);
                }
            };
            if let Some(start_pos) = single_acyclic_start {
                let blk = &self.blocks[0];
                for &id in &blk.body[start_pos..] {
                    for_each_operand(&self.insts[id as usize].op, &mut bump);
                }
                if let Some(Term::CondBr(c, ..)) = blk.term {
                    bump(c);
                }
            } else {
                for (b, blk) in self.blocks.iter().enumerate() {
                    if !reached_slice[b] {
                        continue;
                    }
                    for &p in &blk.phis {
                        for_each_operand(&self.insts[p as usize].op, &mut bump);
                    }
                    for &id in &blk.body {
                        for_each_operand(&self.insts[id as usize].op, &mut bump);
                    }
                    if let Some(Term::CondBr(c, ..)) = blk.term {
                        bump(c);
                    }
                }
            }
        }

        scratch.repl_pairs.clear();
        scratch.modified_cands.clear();
        let mut min_repl_id = u32::MAX;
        let mut max_repl_id = 0u32;

        // 4. Process each candidate block independently using compact, hash-free
        //    per-block tables (`Vec::clear()` is O(1) across blocks).
        for cand_i in 0..scratch.cand_blocks.len() {
            let (blk_id, _first_sel, _last_sel, sels_start, sels_end, local_start, local_end) =
                scratch.cand_blocks[cand_i];
            let blk_pure = (local_end - local_start) as usize;
            let blk = &self.blocks[blk_id];

            scratch.blk_cond_ids.clear();
            scratch.blk_cond_order.clear();
            scratch.sel_range.clear();

            // `all_sels[sels_start..sels_end]` is already grouped by `(cond_id, body_pos)` from Step 1.
            let mut sel_pos = sels_start as usize;
            let sel_limit = sels_end as usize;
            while sel_pos < sel_limit {
                let (c, first_pos, _) = scratch.all_sels[sel_pos];
                let start = sel_pos;
                sel_pos += 1;
                while sel_pos < sel_limit && scratch.all_sels[sel_pos].0 == c {
                    sel_pos += 1;
                }
                let ci = scratch.blk_cond_ids.len() as u32;
                scratch.blk_cond_ids.push(c);
                scratch.blk_cond_order.push((first_pos, ci));
                scratch.sel_range.push((start as u32, sel_pos as u32));
            }
            // Preserve block-body predicate encounter order deterministically.
            scratch.blk_cond_order.sort_unstable_by_key(|&(pos, _)| pos);

            let cond_len = scratch.blk_cond_ids.len();
            scratch.desc_pairs.clear();
            scratch.desc_range.clear();
            scratch.desc_range.resize(cond_len, (0, 0));

            let mut budget = blk
                .body
                .len()
                .saturating_mul(ELIDE_SELECT_WALK_BUDGET_PER_INST)
                .max(ELIDE_SELECT_MIN_BLOCK_BUDGET);
            let mut consume = || -> bool {
                if budget == 0 {
                    return false;
                }
                budget -= 1;
                stats.walk_steps += 1;
                true
            };

            // Build per-block `i1 and` implication edges (depth <= 4) by walking
            // upward from each select condition in `blk_id` (<= 31 nodes on stack,
            // zero module-sized adjacency arrays, O(log P) sorted lookup). Sorting
            // by `(anc_ci, depth, k_ci)` ensures the 63-descendant cap prefers
            // shallowest descendants over deeper ones regardless of instruction ID.
            let mut block_exhausted = false;
            for k_ci in 0..cond_len {
                let k_id = scratch.blk_cond_ids[k_ci];
                let mut anc_q: [(u32, u8); 31] = [(0, 0); 31];
                anc_q[0] = (k_id, 0);
                let mut q_head = 0usize;
                let mut q_len = 1usize;
                while q_head < q_len {
                    let (cur, depth) = anc_q[q_head];
                    q_head += 1;
                    if depth >= 4 {
                        continue;
                    }
                    if self.int_bits(self.insts[cur as usize].ty) != Some(1) {
                        continue;
                    }
                    let Op::Bin(Bin::And, a, b_op) = self.insts[cur as usize].op else {
                        continue;
                    };
                    for op in [a, b_op] {
                        let V::Inst(parent) = op else {
                            continue;
                        };
                        if !consume() {
                            block_exhausted = true;
                            break;
                        }
                        if anc_q[..q_len].iter().any(|&(id, _)| id == parent) {
                            continue;
                        }
                        let next_depth = depth + 1;
                        if q_len < anc_q.len() {
                            anc_q[q_len] = (parent, next_depth);
                            q_len += 1;
                        }
                        if let Ok(anc) = scratch.blk_cond_ids.binary_search(&parent) {
                            scratch.desc_pairs.push((anc as u32, next_depth, k_ci as u32));
                        }
                    }
                    if block_exhausted {
                        break;
                    }
                }
                if block_exhausted {
                    break;
                }
            }
            if block_exhausted {
                stats.budget_exhausted_blocks += 1;
                continue;
            }
            scratch.desc_pairs.sort_unstable();
            let mut dp = 0usize;
            while dp < scratch.desc_pairs.len() {
                let anc = scratch.desc_pairs[dp].0 as usize;
                let start = dp;
                dp += 1;
                while dp < scratch.desc_pairs.len() && scratch.desc_pairs[dp].0 as usize == anc {
                    dp += 1;
                }
                let end = start + (dp - start).min(63);
                scratch.desc_range[anc] = (start as u32, end as u32);
            }

            scratch.in_valid.clear();
            scratch.in_valid.resize(cond_len, 0);
            scratch.rem_gen.clear();
            scratch.rem_gen.resize(blk_pure, 0);
            scratch.rem_val.clear();
            scratch.rem_val.resize(blk_pure, 0);
            scratch.masked_gen.clear();
            scratch.masked_gen.resize(blk_pure, 0);
            scratch.replaced_in_blk.clear();
            scratch.replaced_in_blk.resize(blk_pure, false);
            let mut stamp = 0u32;

            let mut blk_modified = false;
            for order_i in 0..scratch.blk_cond_order.len() {
                let ci = scratch.blk_cond_order[order_i].1 as usize;
                let (sel_start, sel_end) = scratch.sel_range[ci];
                let (desc_start, desc_end) = scratch.desc_range[ci];
                if sel_end - sel_start < 2 && desc_start == desc_end {
                    continue;
                }
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    scratch.in_valid.fill(0);
                    scratch.rem_gen.fill(0);
                    scratch.masked_gen.fill(0);
                    stamp = 1;
                }
                scratch.valid_cs.clear();
                scratch.in_valid[ci] = stamp;
                scratch.valid_cs.push(ci as u32);

                let mut exhausted = false;
                for di in desc_start..desc_end {
                    if !consume() {
                        exhausted = true;
                        break;
                    }
                    let k_ci = scratch.desc_pairs[di as usize].2;
                    if scratch.in_valid[k_ci as usize] != stamp {
                        scratch.in_valid[k_ci as usize] = stamp;
                        scratch.valid_cs.push(k_ci);
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                scratch.queue.clear();
                // `blk_sels[sel_start..sel_end]` is sorted in block-body order,
                // so `first_sid` is the earliest instruction in `blk_id` that
                // can be rewritten for `c`. Since non-phi operands in a basic
                // block strictly precede their users, walking before `min_local`
                // can never reach any target select of `c`.
                let first_sid = scratch.all_sels[sel_start as usize].2;
                let min_local = scratch
                    .span_lut
                    .get(first_sid)
                    .expect("select in candidate span");

                // Strict intra-block guard: only decrement uses of pure
                // instructions defined in `blk_id` within `[min_local..local_end)`.
                // Any cross-block use is never decremented, so instructions with
                // cross-block uses (or defined outside `blk_id`) can never reach
                // `rem == 0` -> guarantees delta cross-block live-in <= 0.
                let dec_use = |op_id: u32,
                               span_lut: &SpanLut,
                               total_uses: &[u32],
                               local_start: u32,
                               local_end: u32,
                               min_local: u32,
                               rem_gen: &mut [u32],
                               rem_val: &mut [u32],
                               masked_gen: &mut [u32],
                               queue: &mut Vec<u32>,
                               stamp: u32| {
                    if op_id < min_cand_id || op_id > max_cand_id {
                        return;
                    }
                    let Some(li) = span_lut.get(op_id) else {
                        return;
                    };
                    if li < min_local || li >= local_end {
                        return;
                    }
                    let total = total_uses[li as usize];
                    if total == 0 || total == u32::MAX {
                        return;
                    }
                    let bi = (li - local_start) as usize;
                    if rem_gen[bi] != stamp {
                        rem_gen[bi] = stamp;
                        rem_val[bi] = total;
                    }
                    if rem_val[bi] > 0 {
                        rem_val[bi] -= 1;
                        if rem_val[bi] == 0 && masked_gen[bi] != stamp {
                            masked_gen[bi] = stamp;
                            if li > min_local {
                                queue.push(op_id);
                            }
                        }
                    }
                };

                // Seed direct `Select(uc, t, _)` mask sinks within `blk_id`
                // (each edge visited once). Only `Select` is a poison barrier in
                // LLVM IR (`select(false, poison, f) == f`), so `and i1 c, x` is
                // intentionally NOT treated as a mask sink.
                'seed: for &uci in &scratch.valid_cs {
                    let (u_start, u_end) = scratch.sel_range[uci as usize];
                    for sel_i in u_start..u_end {
                        if !consume() {
                            exhausted = true;
                            break 'seed;
                        }
                        let sid = scratch.all_sels[sel_i as usize].2;
                        if let Op::Select(_, V::Inst(t_id), _) = self.insts[sid as usize].op {
                            dec_use(
                                t_id,
                                &scratch.span_lut,
                                &scratch.total_uses,
                                local_start,
                                local_end,
                                min_local,
                                &mut scratch.rem_gen,
                                &mut scratch.rem_val,
                                &mut scratch.masked_gen,
                                &mut scratch.queue,
                                stamp,
                            );
                        }
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                // Propagate backward through strictly pure intra-block per-lane
                // scalar ops (each queued op has <= 4 operands).
                while let Some(u) = scratch.queue.pop() {
                    if !consume() {
                        exhausted = true;
                        break;
                    }
                    match &self.insts[u as usize].op {
                        Op::Select(uc, _, uf)
                            if matches!(
                                *uc,
                                V::Inst(k)
                                    if scratch
                                        .blk_cond_ids
                                        .binary_search(&k)
                                        .is_ok_and(|ki| scratch.in_valid[ki] == stamp)
                            ) =>
                        {
                            if let V::Inst(k) = *uc {
                                dec_use(
                                    k,
                                    &scratch.span_lut,
                                    &scratch.total_uses,
                                    local_start,
                                    local_end,
                                    min_local,
                                    &mut scratch.rem_gen,
                                    &mut scratch.rem_val,
                                    &mut scratch.masked_gen,
                                    &mut scratch.queue,
                                    stamp,
                                );
                            }
                            if let V::Inst(fi) = *uf {
                                dec_use(
                                    fi,
                                    &scratch.span_lut,
                                    &scratch.total_uses,
                                    local_start,
                                    local_end,
                                    min_local,
                                    &mut scratch.rem_gen,
                                    &mut scratch.rem_val,
                                    &mut scratch.masked_gen,
                                    &mut scratch.queue,
                                    stamp,
                                );
                            }
                        }
                        op => {
                            for_each_operand(op, |v| {
                                if let V::Inst(op_id) = v {
                                    dec_use(
                                        op_id,
                                        &scratch.span_lut,
                                        &scratch.total_uses,
                                        local_start,
                                        local_end,
                                        min_local,
                                        &mut scratch.rem_gen,
                                        &mut scratch.rem_val,
                                        &mut scratch.masked_gen,
                                        &mut scratch.queue,
                                        stamp,
                                    );
                                }
                            });
                        }
                    }
                }
                if exhausted {
                    // Keep original operands for this predicate and the rest of the block.
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                // Commit replacements ONLY for `c`'s own selects (`sel_start..sel_end`),
                // never for stronger descendant predicates in `valid_cs`.
                // `masked_gen[bi] == stamp` proves `sid` is unobservable when
                // `c == false`; since `sid` itself tests `c`, replacing `sid`
                // with its true arm is exact for both `c == true` and `c == false`.
                for sel_i in sel_start..sel_end {
                    let sid = scratch.all_sels[sel_i as usize].2;
                    let bi = (scratch
                        .span_lut
                        .get(sid)
                        .expect("select in candidate span")
                        - local_start) as usize;
                    if scratch.masked_gen[bi] == stamp
                        && !scratch.replaced_in_blk[bi]
                        && let Op::Select(_, t, _) = self.insts[sid as usize].op
                    {
                        scratch.replaced_in_blk[bi] = true;
                        scratch.repl_pairs.push((sid, t));
                        min_repl_id = min_repl_id.min(sid);
                        max_repl_id = max_repl_id.max(sid);
                        blk_modified = true;
                    }
                }
            }
            if blk_modified {
                scratch.modified_cands.push(cand_i);
            }
        }

        let r_len = scratch.repl_pairs.len();
        if r_len == 0 {
            return stats;
        }
        scratch.repl_pairs.sort_unstable_by_key(|&(sid, _)| sid);
        // Resolve each replacement chain once with path compression so every
        // operand rewrite below uses a scoped `SpanLut` lookup (`O(1)` for
        // bounded run counts, `O(log runs)` fallback) rather than whole-module
        // scans or `O(N^2)` prefix walks on chained replacements.
        scratch.resolved.clear();
        scratch.resolved.resize(r_len, None);
        scratch.resolve_mark.clear();
        scratch.resolve_mark.resize(r_len, 0);
        let mut resolve_stamp = 0u32;
        for start_idx in 0..r_len {
            if scratch.resolved[start_idx].is_some() {
                continue;
            }
            resolve_stamp = resolve_stamp.wrapping_add(1);
            if resolve_stamp == 0 {
                scratch.resolve_mark.fill(0);
                resolve_stamp = 1;
            }
            scratch.chain.clear();
            let mut cur_idx = start_idx;
            let target = loop {
                if let Some(done) = scratch.resolved[cur_idx] {
                    break done;
                }
                if scratch.resolve_mark[cur_idx] == resolve_stamp {
                    // Defensive cycle break (SSA intra-block chains are acyclic).
                    break V::Inst(scratch.repl_pairs[cur_idx].0);
                }
                scratch.resolve_mark[cur_idx] = resolve_stamp;
                scratch.chain.push(cur_idx as u32);
                stats.resolve_steps += 1;
                match scratch.repl_pairs[cur_idx].1 {
                    V::Inst(nid) if nid >= min_repl_id && nid <= max_repl_id => {
                        if let Ok(next_idx) =
                            scratch.repl_pairs.binary_search_by_key(&nid, |&(sid, _)| sid)
                        {
                            cur_idx = next_idx;
                        } else {
                            break V::Inst(nid);
                        }
                    }
                    other => break other,
                }
            };
            for &idx in &scratch.chain {
                scratch.resolved[idx as usize] = Some(target);
            }
        }

        // Every replaced select `sid` reached `rem_val == 0` strictly from
        // intra-block consumers inside `blk.body[first_sel..=last_sel]`, so
        // zero reachable uses exist in other blocks, phis, terminators, or
        // outside the modified candidate spans.
        scratch.resolved_by_local.clear();
        scratch.resolved_by_local.resize(tracked_len, None);
        for (idx, &(sid, _)) in scratch.repl_pairs.iter().enumerate() {
            if let Some(li) = scratch.span_lut.get(sid) {
                scratch.resolved_by_local[li as usize] = scratch.resolved[idx];
            }
        }
        let span_lut = &scratch.span_lut;
        let resolved_by_local = &scratch.resolved_by_local;
        let resolve = |v: V| match v {
            V::Inst(id) if id >= min_repl_id && id <= max_repl_id => span_lut
                .get(id)
                .and_then(|li| resolved_by_local[li as usize])
                .unwrap_or(v),
            _ => v,
        };
        for &cand_i in &scratch.modified_cands {
            let (blk_id, first_sel, last_sel, ..) = scratch.cand_blocks[cand_i];
            for &id in &self.blocks[blk_id].body[first_sel as usize..=last_sel as usize] {
                map_operands(&mut self.insts[id as usize].op, resolve);
            }
        }
        stats.changed = true;
        stats
    }

    fn fill_reached(&self, seen: &mut Vec<bool>, stack: &mut Vec<usize>) {
        seen.clear();
        seen.resize(self.blocks.len(), false);
        if self.blocks.is_empty() {
            return;
        }
        stack.clear();
        stack.push(0);
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, depth - 1);
                self.learn(b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, depth - 1);
                self.learn(b, false, facts, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    facts.compares_undo.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                let mut inner = false;
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// Per instruction: how the handles `createHandleFromHeap` makes with it as their index
    /// take it, [`UNIFORM_INDEX`] and [`NON_UNIFORM_INDEX`] (0: none does).
    ///
    /// A buffer's size query gets a handle of its own with a non-uniform index (the lowering's
    /// `size_view_handle`: AMD's `amdxc64` crashes, null read at 0x8, when a `getDimensions`
    /// shares a uniform heap handle with the buffer's loads). Its index is computed apart from
    /// the loads' handle's, the same way: one value for both, after a merge of the two, crashes
    /// the same compiler again (22 compute programs of the title on an RX 9070 XT, 25.x
    /// drivers). [`Self::merge`] keeps two such indices apart.
    fn heap_index_kinds(&self) -> Vec<u8> {
        let mut kinds = vec![0u8; self.insts.len()];
        for inst in &self.insts {
            let Op::Call(f, args) = &inst.op else { continue };
            if !self.funcs[*f as usize].name.starts_with("dx.op.createHandleFromHeap") {
                continue;
            }
            // (opcode, index, samplerHeap, nonUniformIndex)
            let (Some(&V::Inst(index)), Some(&flag)) = (args.get(1), args.get(3)) else {
                continue;
            };
            kinds[index as usize] |= match self.int_k(flag) {
                Some((_, 0)) => UNIFORM_INDEX,
                _ => NON_UNIFORM_INDEX,
            };
        }
        kinds
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut index_kinds = self.heap_index_kinds();
        // Two values that index handles of different kinds stay two (see
        // `heap_index_kinds`); a merge makes the kept one index both kinds.
        let kinds_apart = |kinds: &[u8], i: u32, first: V| {
            let V::Inst(f) = first else { return false };
            let (a, b) = (kinds[i as usize], kinds[f as usize]);
            a != 0 && b != 0 && a != b
        };
        // A value kept apart from the first of its key (by kind, above) is the
        // first of its own kind for that key: later equal values of that kind
        // merge into it rather than each staying apart. One map for `known`
        // (undone as the walk leaves a block, like `known`), one for the
        // block's reads and one for its joins (both cleared with theirs).
        let mut alt_known: FxHashMap<(u32, u8), u32> = FxHashMap::default();
        let mut alt_known_undo: Vec<(u32, u8)> = Vec::new();
        let mut alt_read: FxHashMap<(u32, u8), u32> = FxHashMap::default();
        let mut alt_joins: FxHashMap<(u32, u8), u32> = FxHashMap::default();
        let effects = self.effects();
        let tree = self.dominator_tree();
        let fixed = (passes & FIXED != 0).then(|| (!self.stores_to_buffers(), self.fixed_funcs()));
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, bits_mark, cmp_mark, alt_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for key in alt_known_undo.drain(alt_mark..) {
                        alt_known.remove(&key);
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            let alt_mark = alt_known_undo.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, 8);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            read.clear();
            alt_read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                alt_joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) if !kinds_apart(&index_kinds, p, first) => {
                            if let V::Inst(f) = first {
                                index_kinds[f as usize] |= index_kinds[p as usize];
                            }
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        Some(&first) => {
                            // Apart by kind: the first of this kind, if any.
                            let V::Inst(f) = first else { unreachable!() };
                            let slot = (f, index_kinds[p as usize]);
                            match alt_joins.get(&slot) {
                                Some(&r) => {
                                    repl[p as usize] = Some(V::Inst(r));
                                    changed = true;
                                }
                                None => {
                                    alt_joins.insert(slot, p);
                                }
                            }
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed
                        .as_ref()
                        .is_some_and(|(every, ff)| self.fixed_read(i, *every, ff)),
                    _ => false,
                };
                if unchanging {
                    match known.get_or_insert(&self.insts, &self.types, i) {
                        Lookup::Hit(first) if !kinds_apart(&index_kinds, i, first) => {
                            if let V::Inst(f) = first {
                                index_kinds[f as usize] |= index_kinds[i as usize];
                            }
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        Lookup::Hit(first) => {
                            // Apart by kind: the first of this kind, if any.
                            let V::Inst(f) = first else { unreachable!() };
                            let slot = (f, index_kinds[i as usize]);
                            if let Some(&r) = alt_known.get(&slot) {
                                repl[i as usize] = Some(V::Inst(r));
                                changed = true;
                                continue;
                            }
                            alt_known.insert(slot, i);
                            alt_known_undo.push(slot);
                        }
                        Lookup::Inserted(hash) => known_undo.push((hash, i)),
                        Lookup::Unkeyable => {}
                    }
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Lookup::Hit(first) = read.get_or_insert(&self.insts, &self.types, i)
                {
                    if !kinds_apart(&index_kinds, i, first) {
                        if let V::Inst(f) = first {
                            index_kinds[f as usize] |= index_kinds[i as usize];
                        }
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    // Apart by kind: the first of this kind, if any.
                    let V::Inst(f) = first else { unreachable!() };
                    let slot = (f, index_kinds[i as usize]);
                    if let Some(&r) = alt_read.get(&slot) {
                        repl[i as usize] = Some(V::Inst(r));
                        changed = true;
                        continue;
                    }
                    alt_read.insert(slot, i);
                }
                if class == Effect::Writes {
                    read.clear();
                    alt_read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = resolve(&repl, c);
                let c = if has_bits { known_bit(&facts.bits, c) } else { c };
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, bits_mark, cmp_mark, alt_mark));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        self.drop_dead_insts();
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    fn drop_dead_insts(&mut self) -> Vec<bool> {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        reached
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    fn ref_key(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<RefKey> {
        let inst = &insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => RefKey::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => RefKey::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));

        // Build a diverse pool of instructions covering all 8 keyable Op variants
        // (including commutative int vs non-commutative float Bin, duplicate Calls/Geps)
        // plus unkeyable Phi/Store.
        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    // Commutative int Add (reversed on round 1 -> must collide!)
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative float Add (reversed -> must NOT collide when a != b!)
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative int Sub
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                // Remove from arbitrary position to exercise backward-shift across wrap boundaries.
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, &types, idx);
                match (set.get_or_insert(&insts, &types, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        // Drain everything in reverse (LIFO dominator-tree pattern).
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    #[test]
    fn elide_masked_selects_and_strict_purity_guards() {
        use crate::emit::shader::Shader;

        // Build a shader with predicate `c` (and optional sub-condition `c2 = c & p`)
        // and return the surviving `Op::Select` count after `optimise(passes)`.
        let run_case = |passes: u32, case: u8| -> usize {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let k2 = s.m.i32(2);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let h_in = s.root_srv_handle(0);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let m15 = s.m.i8(15);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let x = s.m.extract(b, r, 0);
            let y = s.m.extract(b, r, 1);
            let old1 = s.m.extract(b, r, 2);
            let old2 = s.m.extract(b, r, 3);
            let xi = s.m.cast(b, Cast::Bitcast, x, i32t);
            let yi = s.m.cast(b, Cast::Bitcast, y, i32t);
            let old1i = s.m.cast(b, Cast::Bitcast, old1, i32t);
            let c = s.m.cmp(b, pred::NE, xi, k0);
            let p = s.m.cmp(b, pred::NE, yi, k1);
            let c2 = s.m.bin(b, Bin::And, c, p);
            let u = s.root_uav_handle(0);

            if case == 4 {
                // Negative 4: Phi consuming `s1` across blocks must not elide `s1`.
                let s1 = s.m.select(b, c, x, old1);
                let b_then = s.m.new_block();
                let b_else = s.m.new_block();
                let b_join = s.m.new_block();
                s.m.terminate(b, Term::CondBr(p, b_then, b_else));
                s.m.terminate(b_then, Term::Br(b_join));
                s.m.terminate(b_else, Term::Br(b_join));
                let ph = s.m.phi(b_join, f32t);
                s.m.set_phi(ph, vec![(s1, b_then), (y, b_else)]);
                let out = s.m.select(b_join, c, ph, old2);
                let _ = s.op(
                    b_join,
                    "rawBufferStore.f32",
                    Attr::NoUnwind,
                    s.t.void,
                    140,
                    &[u, k0, iu, out, fu, fu, fu, m1, k4],
                );
                s.m.terminate(b_join, Term::Ret);
                s.m.optimise(passes);
                return s
                    .m
                    .blocks
                    .iter()
                    .flat_map(|blk| &blk.body)
                    .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                    .count();
            }

            let out = match case {
                // Positive 0: 3-step chain `s1 -> fadd -> s2 -> fmad -> s3`:
                // `s1` and `s2` are dead when `c == false`; only final `s3` survives.
                0 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, y);
                    let s2 = s.m.select(b, c, sum, old2);
                    let mad = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[s2, s1, x]);
                    s.m.select(b, c, mad, old1)
                }
                // Positive 1: Sub-condition `c2 = c & p` absorbs `s1 = select(c, ...)`.
                1 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, x);
                    s.m.select(b, c2, sum, old2)
                }
                // Negative 2: Boolean `and(c, fcmp(s1, y))` is NOT a poison barrier in LLVM IR
                // (`and(false, poison) == poison`), so `s1 = select(c, ...)` must be preserved.
                2 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let cmp = s.m.cmp(b, pred::OGT, s1, y);
                    let masked_cmp = s.m.bin(b, Bin::And, c, cmp);
                    s.m.select(b, masked_cmp, x, old2)
                }
                // Negative 3: Quad derivative `DerivCoarseX` (opcode 83) reads neighbor lanes -> keep `s1`.
                3 => {
                    let s1 = s.m.select(b, c, x, old1);
                    let ddx = s.op(b, "unary.f32", Attr::ReadNone, f32t, 83, &[s1]);
                    s.m.select(b, c, ddx, old2)
                }
                // Negative 5: `WaveReadLaneFirst` (opcode 118) reads cross-lane -> keep `s1`.
                5 => {
                    let s1 = s.m.select(b, c, xi, old1i);
                    let w1 = s.op(b, "waveReadLaneFirst.i32", Attr::ReadNone, i32t, 118, &[s1]);
                    let wf = s.m.cast(b, Cast::Bitcast, w1, f32t);
                    s.m.select(b, c, wf, old2)
                }
                // Negative 6: Memory load using `s1` as offset -> keep `s1`.
                6 => {
                    let s1 = s.m.select(b, c, xi, old1i);
                    let ld = s.op(
                        b,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        s.t.res_ret,
                        139,
                        &[h_in, s1, iu, m1, k4],
                    );
                    let lv = s.m.extract(b, ld, 0);
                    s.m.select(b, c, lv, old2)
                }
                // Negative 7: `s1` used in false arm of unrelated select `select(p, sum, s1)` -> keep `s1`.
                7 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, y);
                    s.m.select(b, p, sum, s1)
                }
                // Negative 8: Integer `UDiv` (div-by-0 hazard) -> keep `s1`.
                8 => {
                    let nz = s.m.bin(b, Bin::Or, old1i, k2);
                    let s1 = s.m.select(b, c, xi, nz);
                    let q = s.m.bin(b, Bin::UDiv, yi, s1);
                    let qf = s.m.cast(b, Cast::Bitcast, q, f32t);
                    s.m.select(b, c, qf, old2)
                }
                // Negative 9: Non-constant shift amount (shift >= width poison hazard) -> keep `s1`.
                9 => {
                    let s1 = s.m.select(b, c, xi, k1);
                    let sh = s.m.bin(b, Bin::Shl, yi, s1);
                    let sf = s.m.cast(b, Cast::Bitcast, sh, f32t);
                    s.m.select(b, c, sf, old2)
                }
                // Negative 10: Float-to-int cast `FpToSi` (out-of-range poison hazard) -> keep `s1`.
                10 => {
                    let s1 = s.m.select(b, c, x, old1);
                    let ci = s.m.cast(b, Cast::FpToSi, s1, i32t);
                    let cf = s.m.cast(b, Cast::Bitcast, ci, f32t);
                    s.m.select(b, c, cf, old2)
                }
                // Negative 11: Stronger inner predicate `c2 = c & p` under weaker
                // outer `select(c, inner, old2)`. When `c=true, p=false`, `out`
                // observes `inner`'s false arm `old1`, so `inner` must NOT be
                // replaced with `x`.
                _ => {
                    let inner = s.m.select(b, c2, x, old1);
                    s.m.select(b, c, inner, old2)
                }
            };
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, out, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);
            s.m.optimise(passes);
            s.m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count()
        };

        let p = FOLD | MASKED_SELECT | DEAD;
        assert_eq!(run_case(p, 0), 1, "3-step chain must drop 2 inner masked selects");
        assert_eq!(run_case(p, 1), 1, "conjunction sub-condition c2 = c & p must drop inner select");
        assert_eq!(run_case(p, 2), 2, "boolean and(c, cmp(s1)) is not a poison barrier and must preserve inner select");
        assert_eq!(run_case(p, 3), 2, "DerivCoarseX (quad cross-lane) must preserve inner select");
        assert_eq!(run_case(p, 4), 2, "Phi across blocks must preserve inner select");
        assert_eq!(run_case(p, 5), 2, "WaveReadLaneFirst must preserve inner select");
        assert_eq!(run_case(p, 6), 2, "rawBufferLoad address must preserve inner select");
        assert_eq!(run_case(p, 7), 2, "false-arm escape must preserve inner select");
        assert_eq!(run_case(p, 8), 2, "integer UDiv must preserve inner select");
        assert_eq!(run_case(p, 9), 2, "dynamic shift must preserve inner select");
        assert_eq!(run_case(p, 10), 2, "FpToSi must preserve inner select");
        assert_eq!(
            run_case(p, 11),
            2,
            "stronger inner select(c & p, x, old1) under weaker outer select(c, inner, old2) must be preserved"
        );
        assert_eq!(run_case(FOLD | DEAD, 0), 3, "optimise without MASKED_SELECT must leave masked selects untouched");
        assert_eq!(run_case(DEAD, 0), 3, "optimise without MASKED_SELECT/FOLD must leave masked selects untouched");
    }

    #[test]
    fn masked_select_gate_disables_pass_on_wave64_hosts() {
        use crate::emit::lower::TEST_HOST_WAVE32;
        use crate::emit::shader::effective_module_passes;

        let prev = TEST_HOST_WAVE32.replace(Some(false));
        let wave64_passes = effective_module_passes(MODULE);
        assert_eq!(
            wave64_passes & MASKED_SELECT,
            0,
            "Wave64 host must mask out MASKED_SELECT until Wave64 runtime A/B is verified"
        );
        assert_eq!(wave64_passes, MODULE & !MASKED_SELECT);

        TEST_HOST_WAVE32.set(Some(true));
        let wave32_passes = effective_module_passes(MODULE);
        assert_ne!(
            wave32_passes & MASKED_SELECT,
            0,
            "Wave32 host must keep MASKED_SELECT enabled"
        );
        TEST_HOST_WAVE32.set(prev);
    }

    #[test]
    fn elide_masked_selects_linear_work_on_long_chains() {
        use crate::emit::shader::Shader;

        // 1) Interleaved 2N select chain (`c0..c(N-1), c0..c(N-1)`), where each
        //    select consumes the previous select on its true arm and only the
        //    final result escapes. Without a per-block walk budget, each of the
        //    N predicates walks >= N nodes back to its earlier select -> O(N^2).
        let run_interleaved = |n: usize| -> (ElideSelectStats, usize, Vec<u8>) {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let mut cur = s.m.extract(b, r, 0);
            let fallback = s.m.extract(b, r, 1);
            let xf = s.m.extract(b, r, 2);
            let xi = s.m.cast(b, Cast::Bitcast, xf, i32t);

            let mut conds = Vec::with_capacity(n);
            for i in 0..n {
                let ki = s.m.i32(i as u32);
                conds.push(s.m.cmp(b, pred::NE, xi, ki));
            }
            let mut first_half = Vec::with_capacity(n);
            for &c in &conds {
                cur = s.m.select(b, c, cur, fallback);
                first_half.push(cur);
            }
            let mut second_half = Vec::with_capacity(n);
            for &c in &conds {
                cur = s.m.select(b, c, cur, fallback);
                second_half.push(cur);
            }
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);

            // Snapshot original operands of all selects so we verify that once
            // budget is exhausted at some predicate `k`, `first_half[k]` and
            // every subsequent predicate keep their original operands intact.
            let select_args = |m: &Module, id: usize| -> (V, V, V) {
                match m.insts[id].op {
                    Op::Select(c, t, f) => (c, t, f),
                    _ => unreachable!(),
                }
            };
            let first_ids: Vec<usize> = first_half
                .iter()
                .map(|&v| match v {
                    V::Inst(id) => id as usize,
                    _ => unreachable!(),
                })
                .collect();
            let orig_first: Vec<(V, V, V)> = first_ids
                .iter()
                .map(|&id| select_args(&s.m, id))
                .collect();
            let tail_snapshot: Vec<(usize, (V, V, V))> = second_half[n - 8..]
                .iter()
                .map(|&v| {
                    let V::Inst(id) = v else { unreachable!() };
                    (id as usize, select_args(&s.m, id as usize))
                })
                .collect();

            let stats = s.m.elide_masked_selects_inner();
            // Every predicate past the exhausted point must keep its select
            // unreplaced (so the next select in `first_half` still references
            // its original `t` operand) and the tail selects must stay intact.
            let mut saw_unreplaced = false;
            for idx in 0..n - 1 {
                let next_id = first_ids[idx + 1];
                let expected_t = first_half[idx];
                let next_still_uses_cur = select_args(&s.m, next_id).1 == expected_t;
                if next_still_uses_cur {
                    saw_unreplaced = true;
                } else {
                    assert!(
                        !saw_unreplaced,
                        "predicate {idx} after budget exhaustion must not be rewritten"
                    );
                }
            }
            assert!(saw_unreplaced, "exhausted chain must leave a suffix of selects unreplaced");
            for idx in (n - 8)..n {
                assert_eq!(
                    select_args(&s.m, first_ids[idx]), orig_first[idx],
                    "budget-exhausted first-half select {idx} must keep original operands"
                );
            }
            for &(id, orig_args) in &tail_snapshot {
                assert_eq!(
                    select_args(&s.m, id), orig_args,
                    "budget-exhausted second-half select must keep original operands"
                );
            }
            s.m.optimise(DEAD);
            let remaining_selects = s
                .m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            // Full pipeline must remain bounded and emit bitcode with valid magic.
            s.m.optimise(ALL);
            s.m.single_latches();
            let bc = s.m.write();
            (stats, remaining_selects, bc)
        };

        let (st_i128, rem_i128, _) = run_interleaved(128);
        let (st_i256, rem_i256, _) = run_interleaved(256);
        let (st_i512, rem_i512, bc_i512) = run_interleaved(512);
        assert_eq!(st_i128.budget_exhausted_blocks, 1, "N=128 interleaved chain must hit per-block walk budget");
        assert_eq!(st_i256.budget_exhausted_blocks, 1, "N=256 interleaved chain must hit per-block walk budget");
        assert_eq!(st_i512.budget_exhausted_blocks, 1, "N=512 interleaved chain must hit per-block walk budget");
        // Doubling N must scale walk_steps linearly (~2x), never quadratically (~4x).
        assert!(
            st_i256.walk_steps * 10 <= st_i128.walk_steps * 22,
            "interleaved walk_steps grew super-linearly from 128 to 256: {} -> {}",
            st_i128.walk_steps,
            st_i256.walk_steps,
        );
        assert!(
            st_i512.walk_steps * 10 <= st_i256.walk_steps * 22,
            "interleaved walk_steps grew super-linearly from 256 to 512: {} -> {}",
            st_i256.walk_steps,
            st_i512.walk_steps,
        );
        // When the walk budget is exhausted, remaining selects must stay intact.
        assert!(rem_i128 > 128 && rem_i256 > 256 && rem_i512 > 512);
        assert!(bc_i512.starts_with(b"BC\xC0\xDE"));

        // 2) Monotonically strengthening predicate chain (`c[i+1] = c[i] & p[i]`),
        //    where every select except the final sink is replaced in one round.
        //    Path-compressed resolution must take exactly 1 step per replacement
        //    (O(N), not O(N^2)) and collapse the entire chain to 1 sink select.
        let run_strengthening = |n: usize| -> (ElideSelectStats, usize, Vec<u8>) {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let init = s.m.extract(b, r, 0);
            let fallback = s.m.extract(b, r, 1);
            let xf = s.m.extract(b, r, 2);
            let xi = s.m.cast(b, Cast::Bitcast, xf, i32t);

            let mut cond = s.m.cmp(b, pred::NE, xi, k0);
            let mut cur = s.m.select(b, cond, init, fallback);
            for i in 1..n {
                let ki = s.m.i32(i as u32);
                let p = s.m.cmp(b, pred::NE, xi, ki);
                cond = s.m.bin(b, Bin::And, cond, p);
                cur = s.m.select(b, cond, cur, fallback);
            }
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);

            let stats = s.m.elide_masked_selects_inner();
            s.m.optimise(DEAD);
            let remaining_selects = s
                .m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            // Final surviving select must read `init` directly on its true arm.
            let sink = s
                .m
                .blocks
                .iter()
                .rev()
                .flat_map(|blk| blk.body.iter().rev())
                .find_map(|&id| match s.m.insts[id as usize].op {
                    Op::Select(_, t, _) => Some(t),
                    _ => None,
                })
                .expect("final sink select must remain");
            assert_eq!(sink, init, "flattened replacement chain must point directly to initial value");
            s.m.single_latches();
            let bc = s.m.write();
            (stats, remaining_selects, bc)
        };

        let (st_s128, rem_s128, _) = run_strengthening(128);
        let (st_s256, rem_s256, _) = run_strengthening(256);
        let (st_s512, rem_s512, bc_s512) = run_strengthening(512);
        assert_eq!(rem_s128, 1);
        assert_eq!(rem_s256, 1);
        assert_eq!(rem_s512, 1);
        assert_eq!(st_s128.budget_exhausted_blocks, 0);
        assert_eq!(st_s256.budget_exhausted_blocks, 0);
        assert_eq!(st_s512.budget_exhausted_blocks, 0);
        // Each replacement entry is traversed at most once during path compression.
        assert_eq!(st_s128.resolve_steps, 127);
        assert_eq!(st_s256.resolve_steps, 255);
        assert_eq!(st_s512.resolve_steps, 511);
        assert!(
            st_s256.walk_steps * 10 <= st_s128.walk_steps * 22,
            "strengthening walk_steps grew super-linearly from 128 to 256: {} -> {}",
            st_s128.walk_steps,
            st_s256.walk_steps,
        );
        assert!(
            st_s512.walk_steps * 10 <= st_s256.walk_steps * 22,
            "strengthening walk_steps grew super-linearly from 256 to 512: {} -> {}",
            st_s256.walk_steps,
            st_s512.walk_steps,
        );
        assert!(bc_s512.starts_with(b"BC\xC0\xDE"));

        // 3) Multi-block chain with N entry-defined predicates and 1 select per
        //    block across N reachable blocks. With flat instruction-indexed
        //    per-block grouping (zero hashing), no hash-bucket collision path
        //    exists and no walks are even triggered.
        let run_multi_block = |n: usize| -> ElideSelectStats {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let entry = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                entry,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let mut cur = s.m.extract(entry, r, 0);
            let fallback = s.m.extract(entry, r, 1);
            let xf = s.m.extract(entry, r, 2);
            let xi = s.m.cast(entry, Cast::Bitcast, xf, i32t);
            let mut conds = Vec::with_capacity(n);
            for i in 0..n {
                let ki = s.m.i32(i as u32);
                conds.push(s.m.cmp(entry, pred::NE, xi, ki));
            }
            let mut prev_blk = entry;
            for &c in &conds {
                let blk = s.m.new_block();
                s.m.terminate(prev_blk, Term::Br(blk));
                cur = s.m.select(blk, c, cur, fallback);
                prev_blk = blk;
            }
            let _ = s.op(
                prev_blk,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(prev_blk, Term::Ret);
            s.m.elide_masked_selects_inner()
        };
        let st_mb512 = run_multi_block(512);
        assert!(!st_mb512.changed);
        assert_eq!(st_mb512.walk_steps, 0);
        assert_eq!(st_mb512.resolve_steps, 0);
        assert_eq!(st_mb512.budget_exhausted_blocks, 0);
    }

    #[test]
    fn elide_masked_selects_unlocked_by_dce() {
        use crate::emit::shader::Shader;
        for passes in [ALL, MASKED_SELECT | DEAD] {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let xf = s.m.extract(b, r, 0);
            let yf = s.m.extract(b, r, 1);
            let zf = s.m.extract(b, r, 2);
            let x = s.m.cast(b, Cast::Bitcast, xf, i32t);
            let y = s.m.cast(b, Cast::Bitcast, yf, i32t);
            let z = s.m.cast(b, Cast::Bitcast, zf, i32t);
            let c = s.m.cmp(b, pred::NE, x, k0);
            // `dead = xor(s, z)` initially blocks eliding `s`; DCE drops `dead`
            // first so `elide_masked_selects` elides `s` in the same round.
            let sel = s.m.select(b, c, x, y);
            let _dead = s.m.bin(b, Bin::Xor, sel, z);
            let add = s.m.bin(b, Bin::Add, sel, z);
            let out_i = s.m.select(b, c, add, y);
            let out_f = s.m.cast(b, Cast::Bitcast, out_i, f32t);
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, out_f, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);

            s.m.optimise(passes);
            let selects = s.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            assert_eq!(
                selects, 1,
                "DCE-unlocked inner select must be elided under passes={passes:#x}"
            );
        }

        // Two-round DCE cascade across independent predicates `c` and `d`:
        // round 1 elides `t = select(d, x, s)` (whose false arm still read `s`),
        // round 2 DCE drops dead `t`, unlocking `s = select(c, x, y)`.
        for passes in [ALL, MASKED_SELECT | DEAD] {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m3 = s.m.i8(3);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let xf = s.m.extract(b, r, 0);
            let yf = s.m.extract(b, r, 1);
            let zf = s.m.extract(b, r, 2);
            let x = s.m.cast(b, Cast::Bitcast, xf, i32t);
            let y = s.m.cast(b, Cast::Bitcast, yf, i32t);
            let z = s.m.cast(b, Cast::Bitcast, zf, i32t);
            let c = s.m.cmp(b, pred::NE, x, k0);
            let d = s.m.cmp(b, pred::NE, y, k0);
            let sel_s = s.m.select(b, c, x, y);
            let sel_t = s.m.select(b, d, x, sel_s);
            let add = s.m.bin(b, Bin::Add, sel_s, z);
            let xor = s.m.bin(b, Bin::Xor, sel_t, z);
            let out1_i = s.m.select(b, c, add, y);
            let out2_i = s.m.select(b, d, xor, y);
            let out1 = s.m.cast(b, Cast::Bitcast, out1_i, f32t);
            let out2 = s.m.cast(b, Cast::Bitcast, out2_i, f32t);
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, out1, out2, fu, fu, m3, k4],
            );
            s.m.terminate(b, Term::Ret);

            s.m.optimise(passes);
            let selects = s.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            assert_eq!(
                selects, 2,
                "two-round DCE cascade must elide both inner selects under passes={passes:#x}"
            );
        }
    }

    mod test_alloc {
        use std::alloc::{GlobalAlloc, Layout, System};
        use std::cell::Cell;

        struct CountingAlloc;

        thread_local! {
            static TRACKING: Cell<bool> = const { Cell::new(false) };
            static NET_BYTES: Cell<isize> = const { Cell::new(0) };
            static PEAK_NET_BYTES: Cell<isize> = const { Cell::new(0) };
            static GROSS_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
            static TOTAL_ALLOCS: Cell<usize> = const { Cell::new(0) };
        }

        #[global_allocator]
        static ALLOC: CountingAlloc = CountingAlloc;

        #[inline]
        fn record_alloc(size: usize) {
            let _ = TRACKING.try_with(|t| {
                if t.get() {
                    TOTAL_ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
                    GROSS_ALLOC_BYTES.with(|g| g.set(g.get().saturating_add(size)));
                    NET_BYTES.with(|net| {
                        let next = net.get().saturating_add(size as isize);
                        net.set(next);
                        PEAK_NET_BYTES.with(|peak| {
                            if next > peak.get() {
                                peak.set(next);
                            }
                        });
                    });
                }
            });
        }

        unsafe impl GlobalAlloc for CountingAlloc {
            unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
                let ptr = unsafe { System.alloc(layout) };
                if !ptr.is_null() {
                    record_alloc(layout.size());
                }
                ptr
            }

            unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
                let ptr = unsafe { System.alloc_zeroed(layout) };
                if !ptr.is_null() {
                    record_alloc(layout.size());
                }
                ptr
            }

            unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
                let out = unsafe { System.realloc(ptr, layout, new_size) };
                if !out.is_null() {
                    let _ = TRACKING.try_with(|t| {
                        if t.get() {
                            TOTAL_ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
                            let old_size = layout.size();
                            if out == ptr {
                                // In-place resize: no simultaneous old+new buffer overlap.
                                GROSS_ALLOC_BYTES.with(|g| {
                                    g.set(g.get().saturating_add(new_size.saturating_sub(old_size)))
                                });
                                NET_BYTES.with(|net| {
                                    let next = net
                                        .get()
                                        .saturating_add(new_size as isize - old_size as isize);
                                    net.set(next);
                                    PEAK_NET_BYTES.with(|peak| {
                                        if next > peak.get() {
                                            peak.set(next);
                                        }
                                    });
                                });
                            } else {
                                // Moved reallocation: old and new buffers overlapped live.
                                GROSS_ALLOC_BYTES
                                    .with(|g| g.set(g.get().saturating_add(new_size)));
                                NET_BYTES.with(|net| {
                                    let transient = net.get().saturating_add(new_size as isize);
                                    let next = net
                                        .get()
                                        .saturating_add(new_size as isize - old_size as isize);
                                    net.set(next);
                                    PEAK_NET_BYTES.with(|peak| {
                                        let hi = transient.max(next);
                                        if hi > peak.get() {
                                            peak.set(hi);
                                        }
                                    });
                                });
                            }
                        }
                    });
                }
                out
            }

            unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
                let _ = TRACKING.try_with(|t| {
                    if t.get() {
                        NET_BYTES.with(|net| {
                            net.set(net.get().saturating_sub(layout.size() as isize));
                        });
                    }
                });
                unsafe { System.dealloc(ptr, layout) };
            }
        }

        pub(super) struct AllocReport {
            pub peak_live_bytes: usize,
            pub gross_alloc_bytes: usize,
            pub total_allocs: usize,
        }

        pub(super) fn measure<R>(f: impl FnOnce() -> R) -> (R, AllocReport) {
            struct Reset;
            impl Drop for Reset {
                fn drop(&mut self) {
                    TRACKING.with(|t| t.set(false));
                }
            }
            NET_BYTES.with(|n| n.set(0));
            PEAK_NET_BYTES.with(|p| p.set(0));
            GROSS_ALLOC_BYTES.with(|g| g.set(0));
            TOTAL_ALLOCS.with(|c| c.set(0));
            TRACKING.with(|t| t.set(true));
            let _reset = Reset;
            let out = f();
            TRACKING.with(|t| t.set(false));
            let report = AllocReport {
                peak_live_bytes: PEAK_NET_BYTES.with(|p| p.get().max(0) as usize),
                gross_alloc_bytes: GROSS_ALLOC_BYTES.with(|g| g.get()),
                total_allocs: TOTAL_ALLOCS.with(|c| c.get()),
            };
            (out, report)
        }
    }

    #[test]
    fn elide_masked_selects_large_module_peak_allocation() {
        use crate::emit::shader::Shader;

        // Build a synthetic large module with `filler_blocks * insts_per_block`
        // non-select ALU instructions and one small 2-select candidate pattern.
        // True thread-local heap allocation measured through `GlobalAlloc` around
        // `Module::optimise(MASKED_SELECT)` (and incremental delta on `ALL`) must
        // stay bounded to the tiny candidate span rather than scaling with
        // `self.insts.len()`.
        let build_large = |filler_blocks: usize, insts_per_block: usize| -> Shader {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                s.entry,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let seed_f = s.m.extract(s.entry, r, 0);
            let mut acc = s.m.cast(s.entry, Cast::Bitcast, seed_f, i32t);
            let fallback = s.m.extract(s.entry, r, 1);
            let c = s.m.cmp(s.entry, pred::NE, acc, k0);

            let mut cur_blk = s.entry;
            for blk_idx in 0..filler_blocks {
                if blk_idx > 0 {
                    let next = s.m.new_block();
                    s.m.terminate(cur_blk, Term::Br(next));
                    cur_blk = next;
                }
                for _ in 0..insts_per_block {
                    acc = s.m.bin(cur_blk, Bin::Add, acc, k1);
                }
            }

            let cand = if filler_blocks > 1 {
                let b = s.m.new_block();
                s.m.terminate(cur_blk, Term::Br(b));
                b
            } else {
                cur_blk
            };
            let val_f = s.m.cast(cand, Cast::Bitcast, acc, f32t);
            let one_f = s.m.f32(1.0f32.to_bits());
            let inner = s.m.select(cand, c, val_f, fallback);
            let stepped = s.m.bin(cand, Bin::Add, inner, one_f);
            let outer = s.m.select(cand, c, stepped, fallback);
            let _ = s.op(
                cand,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, outer, fu, fu, fu, m1, k4],
            );
            s.m.terminate(cand, Term::Ret);
            s
        };

        // 1) Multi-block large module through `Module::optimise(MASKED_SELECT)`:
        //    4x larger module (16k vs 64k instructions) with one small candidate
        //    block must record identical, tiny peak & gross heap allocation.
        let mut s16 = build_large(8, 2_048);
        let mut s64 = build_large(8, 8_192);
        assert!(s16.m.insts.len() >= 16_384);
        assert!(s64.m.insts.len() >= 65_536);

        let ((), rep16) = test_alloc::measure(|| s16.m.optimise(MASKED_SELECT));
        let ((), rep64) = test_alloc::measure(|| s64.m.optimise(MASKED_SELECT));
        assert_eq!(
            rep16.peak_live_bytes, rep64.peak_live_bytes,
            "optimise(MASKED_SELECT) peak live heap must not scale with unrelated module size: 16k={} B vs 64k={} B",
            rep16.peak_live_bytes, rep64.peak_live_bytes,
        );
        assert_eq!(
            rep16.gross_alloc_bytes, rep64.gross_alloc_bytes,
            "optimise(MASKED_SELECT) gross allocs must not scale with unrelated module size: 16k={} B vs 64k={} B",
            rep16.gross_alloc_bytes, rep64.gross_alloc_bytes,
        );
        assert!(
            rep64.peak_live_bytes <= 4 * 1024 && rep64.gross_alloc_bytes <= 8 * 1024,
            "optimise(MASKED_SELECT) heap usage for 64k-inst module too large: peak={} B gross={} B",
            rep64.peak_live_bytes, rep64.gross_alloc_bytes,
        );
        s64.m.optimise(DEAD);
        let remaining_s64 = s64
            .m
            .blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&id| matches!(s64.m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(remaining_s64, 1, "inner masked select must be eliminated");

        // 2) Combined production `Module::optimise(ALL)` vs `ALL & !MASKED_SELECT`
        //    on identical 64k-inst modules: adding `MASKED_SELECT` (including
        //    retained scratch overlapping `merge` on later rounds) adds <= 8 KiB
        //    to peak live heap rather than O(N) megabytes. (`gross_alloc_bytes`
        //    naturally includes the extra DCE/fixpoint pass triggered because
        //    `MASKED_SELECT` succeeds and marks the inner select dead.)
        let mut s_all_off = build_large(8, 8_192);
        let mut s_all_on = build_large(8, 8_192);
        let ((), rep_all_off) = test_alloc::measure(|| s_all_off.m.optimise(ALL & !MASKED_SELECT));
        let ((), rep_all_on) = test_alloc::measure(|| s_all_on.m.optimise(ALL));
        let delta_peak = rep_all_on
            .peak_live_bytes
            .saturating_sub(rep_all_off.peak_live_bytes);
        assert!(
            delta_peak <= 8 * 1024,
            "combined ALL peak live heap overhead from MASKED_SELECT too large: peak {}->{} (+{} B)",
            rep_all_off.peak_live_bytes,
            rep_all_on.peak_live_bytes,
            delta_peak,
        );

        // 3) Single giant block (32k non-select instructions + small tail select
        //    cluster): span scoping `[first_sel..=last_sel]` keeps real peak &
        //    gross heap allocation O(1), and reusing the arena on round 2 makes
        //    zero heap allocations.
        let mut s_single = build_large(1, 32_768);
        assert!(s_single.m.insts.len() >= 32_768);
        let mut scratch = ElideSelectScratch::default();
        let (st_r1, rep_r1) = test_alloc::measure(|| {
            s_single
                .m
                .elide_masked_selects_with_scratch_stats(&mut scratch, None)
        });
        assert!(st_r1.changed);
        assert!(
            rep_r1.peak_live_bytes <= 4 * 1024 && rep_r1.gross_alloc_bytes <= 8 * 1024,
            "single-block 32k-inst heap usage too large: peak={} B gross={} B",
            rep_r1.peak_live_bytes, rep_r1.gross_alloc_bytes,
        );
        let (st_r2, rep_r2) = test_alloc::measure(|| {
            s_single
                .m
                .elide_masked_selects_with_scratch_stats(&mut scratch, None)
        });
        assert!(!st_r2.changed);
        assert_eq!(
            rep_r2.total_allocs, 0,
            "reused scratch arena must perform zero heap allocations on fixpoint round 2 (got {} allocs / peak={} B / gross={} B)",
            rep_r2.total_allocs, rep_r2.peak_live_bytes, rep_r2.gross_alloc_bytes,
        );
        assert_eq!(rep_r2.peak_live_bytes, 0);
        assert_eq!(rep_r2.gross_alloc_bytes, 0);

        // 4) Shallowest-first descendant cap regression: 63 lower-ID depth-2
        //    descendants of `c` must NOT crowd out a higher-ID direct depth-1
        //    child `c_direct = c & p_direct` that guards the sole use of `inner`.
        let mut s_cap = Shader::new(true);
        let i32t = s_cap.t.i32;
        let f32t = s_cap.t.f32;
        let b = s_cap.entry;
        let k0 = s_cap.m.i32(0);
        let k4 = s_cap.m.i32(4);
        let m1 = s_cap.m.i8(1);
        let m15 = s_cap.m.i8(15);
        let iu = s_cap.m.undef(i32t);
        let fu = s_cap.m.undef(f32t);
        let h_in = s_cap.root_srv_handle(0);
        let u = s_cap.root_uav_handle(0);
        let r = s_cap.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s_cap.t.res_ret,
            139,
            &[h_in, k0, iu, m15, k4],
        );
        let val = s_cap.m.extract(b, r, 0);
        let fallback = s_cap.m.extract(b, r, 1);
        let xf = s_cap.m.extract(b, r, 2);
        let xi = s_cap.m.cast(b, Cast::Bitcast, xf, i32t);
        let c = s_cap.m.cmp(b, pred::NE, xi, k0);
        // Intermediate `i1 and` not itself used as a select condition.
        let k999 = s_cap.m.i32(999);
        let p_mid = s_cap.m.cmp(b, pred::NE, xi, k999);
        let mid = s_cap.m.bin(b, Bin::And, c, p_mid);
        // Create 63 lower-ID depth-2 select predicates (`mid & p_i`) with decoy selects.
        let mut sink_acc = fallback;
        for i in 1..=63u32 {
            let ki = s_cap.m.i32(i);
            let pi = s_cap.m.cmp(b, pred::NE, xi, ki);
            let d2 = s_cap.m.bin(b, Bin::And, mid, pi);
            sink_acc = s_cap.m.select(b, d2, sink_acc, fallback);
        }
        // Now create a higher-ID direct depth-1 child `c_direct = c & p_direct`
        // that guards the sole consumer of `inner = select(c, val, fallback)`.
        let k1000 = s_cap.m.i32(1000);
        let p_dir = s_cap.m.cmp(b, pred::NE, xi, k1000);
        let c_direct = s_cap.m.bin(b, Bin::And, c, p_dir);
        let inner = s_cap.m.select(b, c, val, fallback);
        let outer = s_cap.m.select(b, c_direct, inner, sink_acc);
        let _ = s_cap.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s_cap.t.void,
            140,
            &[u, k0, iu, outer, fu, fu, fu, m1, k4],
        );
        s_cap.m.terminate(b, Term::Ret);
        let st_cap = s_cap.m.elide_masked_selects_inner();
        assert!(st_cap.changed, "depth-1 child must not be evicted by 63 depth-2 descendants");
        let V::Inst(outer_id) = outer else { unreachable!() };
        assert!(
            matches!(s_cap.m.insts[outer_id as usize].op, Op::Select(_, t, _) if t == val),
            "outer select must read `val` directly after inner select elision",
        );
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders × 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    /// Two equal indices, one for a handle marked non-uniform and one for a handle that is
    /// not (when `second_non_uniform` is false): the index arguments of the two handles after
    /// [`REUSE`].
    fn handle_indices(second_non_uniform: bool) -> (V, V) {
        let mut m = Module::default();
        let (i32t, void) = (m.int(32), m.void());
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(tid_ty);
        let tid = m.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);
        let bool_t = m.int(1);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, bool_t, bool_t]);
        m.ptr(heap_ty);
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let (k95, k0, k1, k218) = (m.i32(95), m.i32(0), m.i32(1), m.i32(218));
        let (no, yes) = (m.bool(false), m.bool(true));
        let lane = m.call(b, tid, vec![k95, k0]);
        let a = m.bin(b, Bin::Add, lane, k1);
        let first = m.call(b, heap, vec![k218, a, no, yes]);
        let again = m.bin(b, Bin::Add, lane, k1);
        let flag = m.bool(second_non_uniform);
        let second = m.call(b, heap, vec![k218, again, no, flag]);
        m.call(b, sink, vec![k0, first, second]);
        m.terminate(b, Term::Ret);
        m.optimise(REUSE);
        let index = |m: &Module, h: V| {
            let V::Inst(i) = h else { panic!() };
            let Op::Call(_, args) = &m.insts[i as usize].op else { panic!() };
            args[1]
        };
        (index(&m, first), index(&m, second))
    }

    /// The index of each of three heap handles made from one value computed three times, the
    /// handles' non-uniform marks `flags`, after [`REUSE`].
    fn three_handle_indices(flags: [bool; 3]) -> [V; 3] {
        let mut m = Module::default();
        let (i32t, void) = (m.int(32), m.void());
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(tid_ty);
        let tid = m.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);
        let bool_t = m.int(1);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, bool_t, bool_t]);
        m.ptr(heap_ty);
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t, i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let (k95, k0, k1, k218) = (m.i32(95), m.i32(0), m.i32(1), m.i32(218));
        let no = m.bool(false);
        let lane = m.call(b, tid, vec![k95, k0]);
        let mut handles = Vec::new();
        for flag in flags {
            let index = m.bin(b, Bin::Add, lane, k1);
            let flag = m.bool(flag);
            handles.push(m.call(b, heap, vec![k218, index, no, flag]));
        }
        m.call(b, sink, vec![k0, handles[0], handles[1], handles[2]]);
        m.terminate(b, Term::Ret);
        m.optimise(REUSE);
        let index = |m: &Module, h: V| {
            let V::Inst(i) = h else { panic!() };
            let Op::Call(_, args) = &m.insts[i as usize].op else { panic!() };
            args[1]
        };
        [index(&m, handles[0]), index(&m, handles[1]), index(&m, handles[2])]
    }

    #[test]
    fn indices_of_one_kind_still_merge_after_one_of_the_other_kind() {
        // Uniform, then two non-uniform: the two non-uniform indices are one value, apart from
        // the uniform one (not one value each).
        let [u, n1, n2] = three_handle_indices([false, true, true]);
        assert_ne!(u, n1);
        assert_eq!(n1, n2);
        // The other way round.
        let [n, u1, u2] = three_handle_indices([true, false, false]);
        assert_ne!(n, u1);
        assert_eq!(u1, u2);
        // All of one kind: one value.
        let [a, b, c] = three_handle_indices([true, true, true]);
        assert!(a == b && b == c);
    }

    #[test]
    fn the_index_of_a_non_uniform_heap_handle_is_kept_apart_from_an_equal_uniform_one() {
        // A size query's handle and the loads' handle of one buffer (amdxc64 crash).
        let (a, b) = handle_indices(false);
        assert_ne!(a, b);
        // Of one kind: merged as before.
        let (a, b) = handle_indices(true);
        assert_eq!(a, b);
    }
}
