//! Frame compositor: keeps several updates in flight at once.
//!
//! Upstream processed one update at a time: every phase of update A was
//! emitted before update B could start, so a pen stroke made of many
//! small updates queued up behind itself (25 DU phases x ~12 ms each).
//!
//! Here each admitted update is an [`Active`] item with its own phase
//! counter. [`Compositor::render_frame`] emits ONE phase of EVERY active
//! item into the same pan-buffer slot, so a new update starts on the
//! next frame regardless of what else is still being driven.
//!
//! Correctness rule: a pixel is driven by at most one item at a time.
//!
//! - `resting[p]` is the gray level pixel `p` physically settled at
//!   (what upstream called the change-tracking buffer).
//! - `busy[p]` is [`IDLE`] or the target gray of the item driving `p`.
//!
//! On admission each pixel of an update is classified:
//!
//! - idle and `tgt == resting`  -> nothing to do, masked out
//! - busy and `tgt == busy`     -> someone already drives it there, masked out
//! - idle and `tgt != resting`  -> this item owns it (`busy[p] = tgt`)
//! - busy and `tgt != busy`     -> conflict: the whole update waits
//!
//! Consecutive pen-stroke segments overlap only where the ink is already
//! (going) black, so they never conflict and all run concurrently. The
//! waveform played for each owned pixel is exactly the vendor waveform,
//! start to finish, from its true resting level — nothing is retargeted
//! mid-flight, so DC balance is whatever the `.wbf` gives.
//!
//! Pure and single-threaded: owned by the generator thread, unit-tested
//! here without any fb or threads.

extern crate alloc;
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::constants::{PAN_LINE_SIZE, SCREEN_HEIGHT, SCREEN_WIDTH};
use crate::strip_encoder::build_phase_cmd_lut;
use crate::waveform::PhaseTable;

/// `busy` value for a pixel no item is driving.
pub const IDLE: u8 = 0xFF;

/// Rectangle in panel coordinates. `row_min`/`row_max` must be 8-aligned
/// (`row_min & 7 == 0`, `row_max & 7 == 7`): the encoder packs 8 rows
/// per cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PanelRect {
    pub row_min: u16,
    pub row_max: u16,
    pub col_min: u16,
    pub col_max: u16,
}

impl PanelRect {
    fn overlaps(&self, o: &PanelRect) -> bool {
        self.row_min <= o.row_max && o.row_min <= self.row_max
            && self.col_min <= o.col_max && o.col_min <= self.col_max
    }
}

/// One update request.
pub struct UpdateMsg {
    pub rect: PanelRect,
    /// Target gray, one byte per pixel (low nibble used). Layout:
    /// `buffer[col_offset * width + row_offset]`.
    pub buffer: Vec<u8>,
    /// Number of panel rows in the rect (`row_max - row_min + 1`).
    pub width: u16,
    pub waveform: Arc<PhaseTable>,
    /// Optional cap on emitted phases ("preview"). The resting buffer is
    /// not updated for a capped update.
    pub phase_limit: Option<u32>,
}

/// An update plus bookkeeping the runtime attaches at submit time.
pub struct Queued {
    pub id: u64,
    pub submit_ns: u64,
    pub msg: UpdateMsg,
}

/// Timing record of one finished update. Phase numbers are pan phases
/// (slot-ring counters); the runtime resolves them to pan timestamps.
#[derive(Debug, Clone)]
pub struct Done {
    pub id: u64,
    pub submit_ns: u64,
    pub admit_ns: u64,
    /// Pan phase of the first/last frame carrying this update, or `None`
    /// if nothing needed driving.
    pub first_phase: Option<i32>,
    pub last_phase: Option<i32>,
    pub phases: u32,
    pub changed_pixels: u32,
}

struct Active {
    id: u64,
    submit_ns: u64,
    admit_ns: u64,
    msg: UpdateMsg,
    /// Per (col_offset, strip): which 2-bit lanes this item owns.
    strip_mask: Vec<u16>,
    strips: usize,
    phase: u32,
    total: u32,
    first_phase: Option<i32>,
    changed_pixels: u32,
}

pub struct Compositor {
    resting: Vec<u8>,
    busy: Vec<u8>,
    pending: VecDeque<Queued>,
    active: Vec<Active>,
}

/// Index of panel pixel (col, row) in `resting` / `busy`.
#[inline]
fn px(col: usize, row: usize) -> usize {
    (SCREEN_WIDTH - 1 - col) * SCREEN_HEIGHT + row
}

/// Mask of the 2-bit lane for row-in-strip `lane` (0..8).
#[inline]
fn lane_mask(lane: usize) -> u16 {
    0b11 << ((7 - lane) * 2)
}

/// Frames with at least this many strips in flight are encoded on two
/// threads. Below it the thread hand-off costs more than it saves.
const PARALLEL_STRIPS: usize = 16 * 1024;

/// 8 pixels -> one 16-bit cell from their lookup indices.
#[inline]
fn encode_pairs(idx: &[u8; 8], lut: &[u8; 256]) -> u16 {
    // Flat areas (all 8 pixels making the same transition) are the bulk
    // of large updates: one lookup, replicated to every lane.
    if u64::from_ne_bytes(*idx) == (idx[0] as u64).wrapping_mul(0x0101_0101_0101_0101) {
        return (lut[idx[0] as usize] as u16) * 0x5555;
    }
    ((lut[idx[0] as usize] as u16) << 14)
        | ((lut[idx[1] as usize] as u16) << 12)
        | ((lut[idx[2] as usize] as u16) << 10)
        | ((lut[idx[3] as usize] as u16) << 8)
        | ((lut[idx[4] as usize] as u16) << 6)
        | ((lut[idx[5] as usize] as u16) << 4)
        | ((lut[idx[6] as usize] as u16) << 2)
        | (lut[idx[7] as usize] as u16)
}

/// Encode the current phase of `items` for panel columns `lo..hi`.
/// `slot` starts at the slot's first line when `lo == 0`, else at the
/// line of column `lo`; `dirty` starts at column `lo`.
fn render_cols(items: &[Active], luts: &[[u8; 256]], slot: &mut [u8], dirty: &mut [u8],
               lo: usize, hi: usize) {
    let slot_base = if lo == 0 { 0 } else { (4 + lo) * PAN_LINE_SIZE };
    for (item, lut) in items.iter().zip(luts) {
        let m = &item.msg;
        let width = m.width as usize;
        let row0 = m.rect.row_min as usize;
        let c_lo = (m.rect.col_min as usize).max(lo);
        let c_hi = (m.rect.col_max as usize + 1).min(hi);
        let cell0 = (26 + (row0 >> 3)) * 4;

        for col in c_lo..c_hi {
            let c = col - m.rect.col_min as usize;
            let masks = &item.strip_mask[c * item.strips..(c + 1) * item.strips];
            let pairs = &m.buffer[c * width..(c + 1) * width];
            let line = (4 + col) * PAN_LINE_SIZE - slot_base + cell0;
            // Low 16 bits of each u32 cell (little-endian); the high 16
            // are static panel control flags.
            let cells = &mut slot[line..line + item.strips * 4];
            let mut any = false;
            for ((&mask, idx), cell) in masks.iter()
                .zip(pairs.chunks_exact(8))
                .zip(cells.chunks_exact_mut(4))
            {
                if mask == 0 { continue; }
                any = true;
                let idx: &[u8; 8] = idx.try_into().unwrap();
                let packed = encode_pairs(idx, lut) & mask;
                cell[0] |= packed as u8;
                cell[1] |= (packed >> 8) as u8;
            }
            if any { dirty[col - lo] = 1; }
        }
    }
}

impl Default for Compositor {
    fn default() -> Self { Self::new() }
}

impl Compositor {
    pub fn new() -> Self {
        let n = SCREEN_WIDTH * SCREEN_HEIGHT;
        Self {
            // After the INIT clear the panel is white (gray 15); stored
            // as `v | v << 4` like upstream.
            resting: alloc::vec![0xFF; n],
            busy: alloc::vec![IDLE; n],
            pending: VecDeque::new(),
            active: Vec::new(),
        }
    }

    pub fn enqueue(&mut self, q: Queued) { self.pending.push_back(q); }

    pub fn has_active(&self) -> bool { !self.active.is_empty() }
    pub fn active_count(&self) -> usize { self.active.len() }
    pub fn pending_count(&self) -> usize { self.pending.len() }

    /// Resting gray (0..=15) of a panel pixel. For tests/diagnostics.
    pub fn resting_at(&self, col: usize, row: usize) -> u8 {
        self.resting[px(col, row)] & 0xF
    }

    /// Admit every pending update that can start now, in submit order.
    /// An update is held back if it conflicts with an in-flight item, or
    /// if its rect overlaps an earlier update that is itself still
    /// waiting (so overlapping updates never reorder).
    ///
    /// Updates with nothing to drive complete immediately and are
    /// returned.
    pub fn admit_pending(&mut self, now_ns: u64) -> Vec<Done> {
        let mut done = Vec::new();
        let mut waiting: VecDeque<Queued> = VecDeque::new();
        while let Some(q) = self.pending.pop_front() {
            let blocked = waiting.iter().any(|w| w.msg.rect.overlaps(&q.msg.rect))
                || self.conflicts(&q.msg);
            if blocked {
                waiting.push_back(q);
                continue;
            }
            let item = self.claim(q, now_ns);
            if item.changed_pixels == 0 || item.total == 0 {
                self.release(&item);
                done.push(Done {
                    id: item.id, submit_ns: item.submit_ns, admit_ns: item.admit_ns,
                    first_phase: None, last_phase: None, phases: 0,
                    changed_pixels: item.changed_pixels,
                });
            } else {
                self.active.push(item);
            }
        }
        self.pending = waiting;
        done
    }

    fn conflicts(&self, m: &UpdateMsg) -> bool {
        let width = m.width as usize;
        let row0 = m.rect.row_min as usize;
        for col in m.rect.col_min as usize..=m.rect.col_max as usize {
            let off = (col - m.rect.col_min as usize) * width;
            let base = px(col, row0);
            let busy = &self.busy[base..base + width];
            let tgt = &m.buffer[off..off + width];
            for i in 0..width {
                let b = busy[i];
                if b != IDLE && b != (tgt[i] & 0xF) {
                    return true;
                }
            }
        }
        false
    }

    /// Take ownership of the pixels this update changes.
    fn claim(&mut self, mut q: Queued, now_ns: u64) -> Active {
        let mut pair = core::mem::take(&mut q.msg.buffer);
        let m = &q.msg;
        let width = m.width as usize;
        let strips = width / 8;
        let cols = (m.rect.col_max - m.rect.col_min) as usize + 1;
        let row0 = m.rect.row_min as usize;
        let mut strip_mask = alloc::vec![0u16; cols * strips];
        let mut changed = 0u32;

        for c in 0..cols {
            let col = m.rect.col_min as usize + c;
            let base = px(col, row0);
            for i in 0..width {
                let t = pair[c * width + i] & 0xF;
                let p = base + i;
                let r = self.resting[p] & 0xF;
                if self.busy[p] == IDLE && r != t {
                    self.busy[p] = t;
                    strip_mask[c * strips + (i >> 3)] |= lane_mask(i & 7);
                    changed += 1;
                    // From here on the buffer holds the waveform lookup
                    // index `(src << 4) | tgt` for owned pixels: the
                    // source level cannot change while we own the pixel,
                    // so the per-frame loop needs one load per pixel.
                    pair[c * width + i] = (r << 4) | t;
                }
            }
        }
        q.msg.buffer = pair;

        let m = &q.msg;
        let mut total = m.waveform.phase_count;
        if let Some(limit) = m.phase_limit {
            total = total.min(limit);
        }

        Active {
            id: q.id, submit_ns: q.submit_ns, admit_ns: now_ns,
            strip_mask, strips, phase: 0, total,
            first_phase: None, changed_pixels: changed,
            msg: q.msg,
        }
    }

    /// Give the item's pixels back. `settled`: they reached the target.
    fn finish_pixels(&mut self, item: &Active, settled: bool) {
        let m = &item.msg;
        let width = m.width as usize;
        let cols = (m.rect.col_max - m.rect.col_min) as usize + 1;
        let row0 = m.rect.row_min as usize;
        for c in 0..cols {
            let col = m.rect.col_min as usize + c;
            let base = px(col, row0);
            for s in 0..item.strips {
                let mask = item.strip_mask[c * item.strips + s];
                if mask == 0 { continue; }
                for lane in 0..8 {
                    if mask & lane_mask(lane) == 0 { continue; }
                    let i = s * 8 + lane;
                    let p = base + i;
                    self.busy[p] = IDLE;
                    if settled {
                        let t = m.buffer[c * width + i] & 0xF;
                        self.resting[p] = t | (t << 4);
                    }
                }
            }
        }
    }

    fn release(&mut self, item: &Active) {
        // Preview (phase-limited) updates leave `resting` untouched so a
        // follow-up full update still drives from the original level.
        self.finish_pixels(item, item.msg.phase_limit.is_none());
    }

    /// Emit one phase of every active item into `slot` (one pan-buffer
    /// slot, already holding the zero-content template in the columns we
    /// touch). Marks touched columns in `dirty_row`. Returns the items
    /// that just emitted their last phase.
    ///
    /// Items own disjoint pixels, so their 2-bit commands are OR-ed into
    /// shared cells without interfering. Big frames are split by panel
    /// column across two threads (the rM2 has two cores); columns map to
    /// disjoint lines of the slot.
    pub fn render_frame(&mut self, slot: &mut [u8], dirty_row: &mut [u8], slot_phase: i32) -> Vec<Done> {
        let luts: Vec<[u8; 256]> = self.active.iter().map(|item| {
            let pt = &item.msg.waveform;
            let table: &[u16; 256] = pt.phase_byte_slice((item.phase >> 3) as usize)
                .try_into().unwrap();
            build_phase_cmd_lut(table, item.phase & 7)
        }).collect();

        let work: usize = self.active.iter().map(|it| it.strip_mask.len()).sum();
        let items = &self.active[..];
        if work >= PARALLEL_STRIPS {
            let mid = SCREEN_WIDTH / 2;
            let (slot_a, slot_b) = slot.split_at_mut((4 + mid) * PAN_LINE_SIZE);
            let (dirty_a, dirty_b) = dirty_row.split_at_mut(mid);
            let luts = &luts[..];
            std::thread::scope(|sc| {
                sc.spawn(move || render_cols(items, luts, slot_b, dirty_b, mid, SCREEN_WIDTH));
                render_cols(items, luts, slot_a, dirty_a, 0, mid);
            });
        } else {
            render_cols(items, &luts, slot, dirty_row, 0, SCREEN_WIDTH);
        }

        for item in self.active.iter_mut() {
            if item.first_phase.is_none() { item.first_phase = Some(slot_phase); }
            item.phase += 1;
        }

        let mut done = Vec::new();
        let mut i = 0;
        while i < self.active.len() {
            if self.active[i].phase >= self.active[i].total {
                let item = self.active.swap_remove(i);
                self.release(&item);
                done.push(Done {
                    id: item.id, submit_ns: item.submit_ns, admit_ns: item.admit_ns,
                    first_phase: item.first_phase, last_phase: Some(slot_phase),
                    phases: item.total, changed_pixels: item.changed_pixels,
                });
            } else {
                i += 1;
            }
        }
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::PAN_BUFFER_SIZE;
    use crate::strip_encoder::encode_strip_scalar;

    const SLOT: usize = PAN_BUFFER_SIZE * PAN_LINE_SIZE;

    /// Phase table where every (src != tgt) transition gets a nonzero
    /// 2-bit command that depends on the phase, and src == tgt gets 0.
    fn table(phases: u32) -> Arc<PhaseTable> {
        let bytes = ((phases + 7) >> 3) as usize;
        let mut data = alloc::vec![0u16; bytes * 256];
        for pb in 0..bytes {
            for s in 0..16usize {
                for t in 0..16usize {
                    if s == t { continue; }
                    let mut v = 0u16;
                    for lane in 0..8 {
                        let cmd = 1 + ((pb * 8 + lane + s + t) % 3) as u16;
                        v |= cmd << (lane * 2);
                    }
                    data[pb * 256 + ((s << 4) | t)] = v;
                }
            }
        }
        Arc::new(PhaseTable { phase_count: phases, data })
    }

    fn msg(col: u16, cols: u16, row: u16, rows: u16, gray: u8, phases: u32) -> UpdateMsg {
        assert!(row % 8 == 0 && rows % 8 == 0);
        UpdateMsg {
            rect: PanelRect { row_min: row, row_max: row + rows - 1,
                              col_min: col, col_max: col + cols - 1 },
            buffer: alloc::vec![gray; cols as usize * rows as usize],
            width: rows,
            waveform: table(phases),
            phase_limit: None,
        }
    }

    fn q(id: u64, m: UpdateMsg) -> Queued { Queued { id, submit_ns: 0, msg: m } }

    fn cell(slot: &[u8], col: usize, row: usize) -> u16 {
        let off = (4 + col) * PAN_LINE_SIZE + (26 + (row >> 3)) * 4;
        slot[off] as u16 | (slot[off + 1] as u16) << 8
    }

    /// Run frames until nothing is active; returns (frames, done list).
    fn run(c: &mut Compositor) -> (u32, Vec<Done>) {
        let mut slot = alloc::vec![0u8; SLOT];
        let mut dirty = alloc::vec![0u8; SCREEN_WIDTH];
        let mut frames = 0;
        let mut all = c.admit_pending(0);
        while c.has_active() {
            slot.fill(0);
            all.extend(c.render_frame(&mut slot, &mut dirty, frames as i32));
            frames += 1;
            all.extend(c.admit_pending(0));
            assert!(frames < 10_000);
        }
        (frames, all)
    }

    #[test]
    fn single_update_matches_serial_encoder() {
        let mut c = Compositor::new();
        let m = msg(100, 2, 16, 16, 0, 10);
        let wf = m.waveform.clone();
        c.enqueue(q(1, m));
        assert!(c.admit_pending(0).is_empty());

        let mut slot = alloc::vec![0u8; SLOT];
        let mut dirty = alloc::vec![0u8; SCREEN_WIDTH];
        for phase in 0..10u32 {
            slot.fill(0);
            let done = c.render_frame(&mut slot, &mut dirty, phase as i32);
            let t: &[u16; 256] = wf.phase_byte_slice((phase >> 3) as usize).try_into().unwrap();
            let lut = build_phase_cmd_lut(t, phase & 7);
            let want = encode_strip_scalar(&[15; 8], &[0; 8], &lut);
            assert_ne!(want, 0);
            for col in [100, 101] {
                assert_eq!(cell(&slot, col, 16), want, "phase {phase}");
                assert_eq!(cell(&slot, col, 24), want, "phase {phase}");
                assert_eq!(cell(&slot, col, 32), 0);
            }
            assert_eq!(cell(&slot, 102, 16), 0);
            assert_eq!(done.len(), usize::from(phase == 9));
        }
        assert_eq!(c.resting_at(100, 16), 0);
        assert_eq!(c.resting_at(100, 32), 15);
        assert!(dirty[100] == 1 && dirty[101] == 1 && dirty[102] == 0);
    }

    #[test]
    fn disjoint_updates_run_concurrently() {
        let mut c = Compositor::new();
        c.enqueue(q(1, msg(100, 4, 0, 8, 0, 20)));
        c.enqueue(q(2, msg(500, 4, 800, 8, 0, 20)));
        let (frames, done) = run(&mut c);
        assert_eq!(frames, 20, "both updates must share the same 20 frames");
        assert_eq!(done.len(), 2);
    }

    #[test]
    fn late_update_starts_next_frame() {
        let mut c = Compositor::new();
        c.enqueue(q(1, msg(100, 4, 0, 8, 0, 20)));
        c.admit_pending(0);
        let mut slot = alloc::vec![0u8; SLOT];
        let mut dirty = alloc::vec![0u8; SCREEN_WIDTH];
        for f in 0..5 { slot.fill(0); c.render_frame(&mut slot, &mut dirty, f); }

        c.enqueue(q(2, msg(500, 4, 800, 8, 0, 20)));
        c.admit_pending(0);
        slot.fill(0);
        c.render_frame(&mut slot, &mut dirty, 5);
        assert_ne!(cell(&slot, 500, 800), 0, "new update must be in the very next frame");
        assert_ne!(cell(&slot, 100, 0), 0, "old update keeps going");
        assert_eq!(c.active_count(), 2);
    }

    #[test]
    fn overlapping_pen_segments_do_not_wait() {
        // Two black segments sharing columns 104..108: the second finds
        // the shared pixels already heading to black and only drives the
        // new ones.
        let mut c = Compositor::new();
        c.enqueue(q(1, msg(100, 8, 0, 8, 0, 20)));
        c.admit_pending(0);
        let mut slot = alloc::vec![0u8; SLOT];
        let mut dirty = alloc::vec![0u8; SCREEN_WIDTH];
        for f in 0..3 { slot.fill(0); c.render_frame(&mut slot, &mut dirty, f); }

        c.enqueue(q(2, msg(104, 8, 0, 8, 0, 20)));
        c.admit_pending(0);
        assert_eq!(c.active_count(), 2, "second segment admitted immediately");
        assert_eq!(c.pending_count(), 0);

        // Shared column 105 must carry exactly item 1's phase-3 command
        // (not doubled), new column 110 item 2's phase-0 command.
        slot.fill(0);
        c.render_frame(&mut slot, &mut dirty, 3);
        let wf = table(20);
        let t: &[u16; 256] = wf.phase_byte_slice(0).try_into().unwrap();
        assert_eq!(cell(&slot, 105, 0), encode_strip_scalar(&[15; 8], &[0; 8], &build_phase_cmd_lut(t, 3)));
        assert_eq!(cell(&slot, 110, 0), encode_strip_scalar(&[15; 8], &[0; 8], &build_phase_cmd_lut(t, 0)));

        let (_, done) = run(&mut c);
        assert_eq!(done.len(), 2);
        for col in 100..112 { assert_eq!(c.resting_at(col, 0), 0); }
    }

    #[test]
    fn conflicting_update_waits_then_drives_from_new_level() {
        let mut c = Compositor::new();
        c.enqueue(q(1, msg(100, 4, 0, 8, 0, 10)));  // to black
        c.enqueue(q(2, msg(100, 4, 0, 8, 15, 10))); // back to white
        c.admit_pending(0);
        assert_eq!(c.active_count(), 1);
        assert_eq!(c.pending_count(), 1, "opposite target must wait");
        let (frames, done) = run(&mut c);
        assert_eq!(frames, 20, "serialized: 10 + 10");
        assert_eq!(done.iter().map(|d| d.id).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(c.resting_at(100, 0), 15);
    }

    #[test]
    fn overlapping_updates_keep_submit_order() {
        // 1 in flight; 2 conflicts with 1; 3 overlaps 2's rect but not
        // 1's pixels. 3 must not jump ahead of 2.
        let mut c = Compositor::new();
        c.enqueue(q(1, msg(100, 4, 0, 8, 0, 10)));
        c.enqueue(q(2, msg(100, 8, 0, 8, 15, 10)));
        c.enqueue(q(3, msg(104, 4, 0, 8, 0, 10)));
        c.admit_pending(0);
        assert_eq!(c.active_count(), 1);
        assert_eq!(c.pending_count(), 2);
        let (_, done) = run(&mut c);
        assert_eq!(done.len(), 3);
        assert_eq!(c.resting_at(100, 0), 15);
        assert_eq!(c.resting_at(105, 0), 0);
    }

    #[test]
    fn no_change_update_completes_without_frames() {
        let mut c = Compositor::new();
        c.enqueue(q(1, msg(100, 4, 0, 8, 15, 10))); // already white
        let done = c.admit_pending(7);
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].phases, 0);
        assert!(done[0].first_phase.is_none());
        assert!(!c.has_active());
    }

    #[test]
    fn preview_does_not_move_resting_level() {
        let mut c = Compositor::new();
        let mut m = msg(100, 4, 0, 8, 0, 10);
        m.phase_limit = Some(3);
        c.enqueue(q(1, m));
        let (frames, _) = run(&mut c);
        assert_eq!(frames, 3);
        assert_eq!(c.resting_at(100, 0), 15);
        // Pixels are free again: a full update is admitted and drives.
        c.enqueue(q(2, msg(100, 4, 0, 8, 0, 10)));
        let (frames, _) = run(&mut c);
        assert_eq!(frames, 10);
        assert_eq!(c.resting_at(100, 0), 0);
    }

    /// Deterministic noise in 0..16.
    fn noise(n: usize, seed: u32) -> Vec<u8> {
        let mut x = seed;
        (0..n).map(|_| { x = x.wrapping_mul(1664525).wrapping_add(1013904223); ((x >> 24) & 0xF) as u8 }).collect()
    }

    #[test]
    fn mixed_gray_strip_matches_scalar_reference() {
        let mut c = Compositor::new();
        let tgt = noise(8, 7);
        let m = UpdateMsg {
            rect: PanelRect { row_min: 8, row_max: 15, col_min: 300, col_max: 300 },
            buffer: tgt.clone(), width: 8, waveform: table(6), phase_limit: None,
        };
        let wf = m.waveform.clone();
        c.enqueue(q(1, m));
        c.admit_pending(0);
        let mut slot = alloc::vec![0u8; SLOT];
        let mut dirty = alloc::vec![0u8; SCREEN_WIDTH];
        for phase in 0..6u32 {
            slot.fill(0);
            c.render_frame(&mut slot, &mut dirty, phase as i32);
            let t: &[u16; 256] = wf.phase_byte_slice(0).try_into().unwrap();
            let lut = build_phase_cmd_lut(t, phase);
            // Reference: scalar encoder, with lanes already at target
            // (white, 15) forced to "no drive".
            let tgt8: [u8; 8] = tgt.clone().try_into().unwrap();
            let mut want = encode_strip_scalar(&[15; 8], &tgt8, &lut);
            for lane in 0..8 { if tgt8[lane] == 15 { want &= !lane_mask(lane); } }
            assert_eq!(cell(&slot, 300, 8), want, "phase {phase}");
        }
        for lane in 0..8 { assert_eq!(c.resting_at(300, 8 + lane), tgt[lane]); }
    }

    #[test]
    fn full_screen_two_thread_path_matches_single_thread() {
        let n = SCREEN_WIDTH * SCREEN_HEIGHT;
        let full = PanelRect { row_min: 0, row_max: SCREEN_HEIGHT as u16 - 1,
                               col_min: 0, col_max: SCREEN_WIDTH as u16 - 1 };
        let mk = || UpdateMsg { rect: full, buffer: noise(n, 99), width: SCREEN_HEIGHT as u16,
                                waveform: table(4), phase_limit: None };
        let mut c = Compositor::new();
        c.enqueue(q(1, mk()));
        c.admit_pending(0);
        assert!(c.active[0].strip_mask.len() >= PARALLEL_STRIPS);

        let mut dirty = alloc::vec![0u8; SCREEN_WIDTH];
        for phase in 0..4u32 {
            // Single-thread reference of this phase, before it advances.
            let mut want = alloc::vec![0u8; SLOT];
            let mut want_dirty = alloc::vec![0u8; SCREEN_WIDTH];
            let t: &[u16; 256] = c.active[0].msg.waveform.phase_byte_slice(0).try_into().unwrap();
            let lut = [build_phase_cmd_lut(t, phase)];
            render_cols(&c.active, &lut, &mut want, &mut want_dirty, 0, SCREEN_WIDTH);

            let mut slot = alloc::vec![0u8; SLOT];
            dirty.fill(0);
            c.render_frame(&mut slot, &mut dirty, phase as i32);
            assert!(slot == want, "phase {phase}: two-thread output differs");
            assert_eq!(dirty, want_dirty);
            assert!(slot.iter().any(|&b| b != 0));
        }
        assert!(!c.has_active());
    }
}
