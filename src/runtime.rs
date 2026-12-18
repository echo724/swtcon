//! Generator + vsync threads, the load-bearing concurrency piece.
//!
//! All cross-thread state lives in one [`SharedState`] behind an `Arc`:
//!
//! - **Slot ring** (`current_pan_phase`, `last_pan_phase`,
//!   `previous_pan_phase`) — the generator advances `last_pan_phase` as
//!   it fills slots; vsync chases it via `current_pan_phase`. The
//!   modular slot index is `phase & 0xf`. Back-pressure caps the gap at
//!   `max_ring_gap` so the generator never aliases vsync's in-flight
//!   slot.
//! - **Queue** — external callers push [`UpdateMsg`]s; the generator
//!   moves them into its [`Compositor`], which keeps any number of them
//!   in flight at once (see `compositor.rs`).
//! - **Vsync wait** — `vsync_cond` wakes vsync on any of: new pan
//!   produced, clear request, shutdown, or blank-delay timeout.
//! - **Generator wait** — `gen_cond` wakes the generator on any of: new
//!   msg enqueued, vsync drained the ring (back-pressure relief), or
//!   shutdown.
//!
//! Each loop of the generator produces exactly one frame (one pan
//! slot) holding one phase of every in-flight update. Pending updates
//! are taken in right before the frame is encoded, so the wait between
//! `submit` and the panel is: ring depth (`max_ring_gap` frames at
//! most) plus one frame.
//!
//! The fb is accessed via the [`crate::fb::FbStorage`] trait so this
//! module is testable with a mock backend.

extern crate alloc;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::compositor::{Compositor, Done, Queued, FRAME_CELLS, FRAME_STRIPS};
pub use crate::compositor::{PanelRect, UpdateMsg};
use crate::constants::{PAN_BUFFER_SIZE, PAN_BUFFERS_COUNT, PAN_LINE_SIZE, SCREEN_WIDTH};
// PAN_BUFFER_SIZE is referenced only from tests today.
#[allow(dead_code)]
const _: usize = PAN_BUFFER_SIZE;
use crate::fb::{FbStorage, fill_pan_buffer};

/// Upstream's slot-ring depth: the generator may run this many frames
/// ahead of vsync. Deep = robust against scheduling hiccups, but every
/// queued frame is ~12 ms of latency for the next update.
pub const MAX_RING_GAP: i32 = 14;

/// Largest depth [`Options::max_ring_gap`] accepts. Kept below
/// [`MAX_RING_GAP`] so a slot is never refilled while vsync may still be
/// clearing it.
pub const RING_GAP_LIMIT: i32 = 12;

/// Index of the "spare" idle slot — vsync pans here when there's nothing
/// to drive, so the panel hardware doesn't repeat-display a stale slot.
const IDLE_SLOT: u32 = PAN_BUFFERS_COUNT as u32;

/// How many pan timestamps / finished-update records are kept.
const PAN_LOG: usize = 256;
const TRACE_LOG: usize = 1024;

/// Runtime tuning knobs.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Frames the generator may queue ahead of vsync (1..=12). Lower is
    /// lower latency; too low and a late generator makes vsync idle for
    /// a frame mid-waveform.
    pub max_ring_gap: i32,
    /// Run both threads under `SCHED_FIFO` (needs root; silently stays
    /// on the normal scheduler if refused).
    pub realtime: bool,
    /// Build each frame as late as possible: when a frame is already
    /// queued, wait until shortly before the panel needs the next one,
    /// so input that arrives in the meantime still gets in. Only makes
    /// sense with `realtime`, which keeps the wake-up on time.
    pub late_build: bool,
}

impl Default for Options {
    fn default() -> Self { Self { max_ring_gap: 3, realtime: false, late_build: false } }
}

/// Frame period of the rM2 panel as measured on a device (22 DU phases
/// in 250 ms). Used until the runtime has measured it itself.
const DEFAULT_FRAME_NS: u64 = 11_900_000;

/// Where the time of one finished update went. Durations are measured
/// from `submit`.
#[derive(Debug, Clone)]
pub struct UpdateTiming {
    pub id: u64,
    /// `submit` -> the generator took it in (queue wait + conflicts).
    pub admitted: Duration,
    /// `submit` -> the pan ioctl for its first frame returned (the
    /// panel starts driving the pixels). `None` if nothing was driven
    /// or the timestamp has already been overwritten.
    pub first_pan: Option<Duration>,
    /// `submit` -> the pan ioctl for its last frame returned.
    pub last_pan: Option<Duration>,
    pub phases: u32,
    pub changed_pixels: u32,
}

/// A `Send + Sync` wrapper around exclusive-ownership-by-slot raw
/// storage. Used for `dirty_columns` (split per-slot between generator
/// and vsync via the ring invariant).
struct UnsafeStorage {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for UnsafeStorage {}
unsafe impl Sync for UnsafeStorage {}

impl UnsafeStorage {
    fn new(len: usize) -> Self {
        let mut v: Vec<u8> = vec![0; len];
        let ptr = v.as_mut_ptr();
        core::mem::forget(v);
        Self { ptr, len }
    }

    /// SAFETY: caller guarantees no other thread is concurrently
    /// accessing the same byte range.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice_mut(&self, offset: usize, len: usize) -> &mut [u8] {
        debug_assert!(offset + len <= self.len);
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(offset), len) }
    }
}

impl Drop for UnsafeStorage {
    fn drop(&mut self) {
        unsafe {
            let _ = Vec::from_raw_parts(self.ptr, self.len, self.len);
        }
    }
}

/// State shared between the generator + vsync threads + external
/// producers. Constructed once, wrapped in `Arc`, cloned to each thread.
pub struct SharedState {
    // ---- Slot ring (atomics; multi-thread read/write) ----
    pub current_pan_phase:  AtomicI32,
    pub last_pan_phase:     AtomicI32,
    pub previous_pan_phase: AtomicI32,
    pub is_blanked:         AtomicBool,
    pub max_ring_gap:       AtomicI32,

    // ---- Shutdown flags ----
    pub vsync_shutdown:     AtomicBool,
    pub generator_shutdown: AtomicBool,

    // ---- Vsync's request inputs ----
    pub vsync_clear_request: AtomicBool,
    /// Optional auto-blank delay (seconds). `0` = blank immediately when
    /// nothing to drive.
    pub vsync_blank_delay:   AtomicU32,

    // ---- Message queue ----
    msg_queue: Mutex<VecDeque<Queued>>,
    next_id: AtomicU64,
    /// Updates submitted and not yet finished (queued, waiting, or in
    /// flight).
    unfinished: AtomicUsize,

    // ---- Generator wait condition ----
    /// Single condvar for all generator wakeup reasons. All predicates
    /// must be checked while holding `gen_lock`; all notifiers lock it
    /// before broadcasting, so no wakeup is missed.
    gen_cond: Condvar,
    gen_lock: Mutex<()>,

    // ---- Vsync wait condition (same pattern) ----
    vsync_cond: Condvar,
    vsync_lock: Mutex<()>,

    // ---- Encoder-shared storage ----
    dirty_columns:   UnsafeStorage,  // SCREEN_WIDTH * (PAN_BUFFERS_COUNT + 1) bytes
    /// Pre-built content-template line (`fill_line(value=0)` output) used
    /// by `clear_dirty_buffer` to reset slot lines. Must include the panel
    /// control flags in the high 16 bits of each cell.
    zero_content_line: Vec<u8>,

    // ---- Timing ----
    /// Set by the generator with each frame: more frames will follow.
    late_build: AtomicBool,
    /// When the last pan ioctl returned (ns since `epoch`), and the
    /// measured time between two back-to-back pans.
    last_pan_ns: AtomicU64,
    frame_ns: AtomicU64,
    more_frames: AtomicBool,
    /// Times vsync ran out of frames while updates were still in flight
    /// (the generator was late). Each one pauses every waveform for at
    /// least a frame.
    pub underruns: AtomicU64,
    /// Where frame time goes: accumulated ns and counts, see [`FrameStats`].
    pub stats: [AtomicU64; 12],
    epoch: Instant,
    /// `pan_done_ns[phase % PAN_LOG]`: when the pan ioctl for that pan
    /// phase returned (ns since `epoch`), tagged with the phase so a
    /// stale entry is not mistaken for a newer one.
    pan_done: Vec<(AtomicI32, AtomicU64)>,
    traces: Mutex<VecDeque<Done>>,
}

impl SharedState {
    pub fn new() -> Arc<Self> { Self::with_options(Options::default()) }

    pub fn with_options(opts: Options) -> Arc<Self> {
        let dirty_len  = SCREEN_WIDTH * (PAN_BUFFERS_COUNT + 1);

        // Build the zero-content line by initializing a full pan buffer
        // and copying out its row 3 (the content template).
        let mut tmp = vec![0u8; PAN_BUFFER_SIZE * PAN_LINE_SIZE];
        fill_pan_buffer(&mut tmp, 0);
        let zero_content_line = tmp[3 * PAN_LINE_SIZE .. 4 * PAN_LINE_SIZE].to_vec();

        Arc::new(Self {
            current_pan_phase:  AtomicI32::new(0),
            last_pan_phase:     AtomicI32::new(0),
            previous_pan_phase: AtomicI32::new(-1),
            is_blanked:         AtomicBool::new(true),
            max_ring_gap:       AtomicI32::new(opts.max_ring_gap.clamp(1, RING_GAP_LIMIT)),
            vsync_shutdown:     AtomicBool::new(false),
            generator_shutdown: AtomicBool::new(false),
            vsync_clear_request: AtomicBool::new(false),
            vsync_blank_delay:   AtomicU32::new(0),
            msg_queue: Mutex::new(VecDeque::new()),
            next_id: AtomicU64::new(1),
            unfinished: AtomicUsize::new(0),
            gen_cond:   Condvar::new(),
            gen_lock:   Mutex::new(()),
            vsync_cond: Condvar::new(),
            vsync_lock: Mutex::new(()),
            dirty_columns:   UnsafeStorage::new(dirty_len),
            zero_content_line,
            late_build: AtomicBool::new(opts.late_build),
            last_pan_ns: AtomicU64::new(0),
            frame_ns: AtomicU64::new(DEFAULT_FRAME_NS),
            more_frames: AtomicBool::new(false),
            underruns: AtomicU64::new(0),
            stats: Default::default(),
            epoch: Instant::now(),
            pan_done: (0..PAN_LOG).map(|_| (AtomicI32::new(-1), AtomicU64::new(0))).collect(),
            traces: Mutex::new(VecDeque::new()),
        })
    }

    fn now_ns(&self) -> u64 { self.epoch.elapsed().as_nanos() as u64 }

    /// Externally enqueue a msg. Wakes the generator. Returns the id the
    /// update's [`UpdateTiming`] will carry.
    pub fn submit(&self, msg: UpdateMsg) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let submit_ns = self.now_ns();
        self.unfinished.fetch_add(1, Ordering::SeqCst);
        self.msg_queue.lock().unwrap().push_back(Queued { id, submit_ns, msg });
        self.notify_generator();
        id
    }

    /// Number of updates submitted but not yet fully encoded.
    pub fn pending_count(&self) -> usize {
        self.unfinished.load(Ordering::SeqCst)
    }

    /// Change the ring depth at runtime (clamped to 1..=12).
    pub fn set_max_ring_gap(&self, gap: i32) {
        self.max_ring_gap.store(gap.clamp(1, RING_GAP_LIMIT), Ordering::SeqCst);
        self.notify_generator();
    }

    /// Wake the generator (queue change OR back-pressure relief).
    pub fn notify_generator(&self) {
        let _g = self.gen_lock.lock().unwrap();
        self.gen_cond.notify_all();
    }

    /// Wake vsync (new pan produced OR shutdown OR clear).
    pub fn notify_vsync(&self) {
        let _g = self.vsync_lock.lock().unwrap();
        self.vsync_cond.notify_all();
    }

    /// Request shutdown of both threads. Caller is responsible for joining
    /// the JoinHandles afterward.
    pub fn request_shutdown(&self) {
        self.generator_shutdown.store(true, Ordering::SeqCst);
        self.vsync_shutdown.store(true, Ordering::SeqCst);
        self.notify_generator();
        self.notify_vsync();
    }

    /// `continuous`: the previous pan was the frame right before this
    /// one, so the gap between them is one frame period.
    fn record_pan(&self, phase: i32, continuous: bool) {
        let now = self.now_ns();
        let prev = self.last_pan_ns.swap(now, Ordering::SeqCst);
        if continuous && prev != 0 {
            let dt = now - prev;
            // Ignore outliers (a pan that returned late or early).
            if (DEFAULT_FRAME_NS * 3 / 4..DEFAULT_FRAME_NS * 5 / 4).contains(&dt) {
                let old = self.frame_ns.load(Ordering::Relaxed);
                self.frame_ns.store((old * 7 + dt) / 8, Ordering::Relaxed);
            }
        }
        let (tag, ns) = &self.pan_done[phase as usize % PAN_LOG];
        ns.store(now, Ordering::SeqCst);
        tag.store(phase, Ordering::SeqCst);
    }

    fn pan_time(&self, phase: i32) -> Option<u64> {
        let (tag, ns) = &self.pan_done[phase as usize % PAN_LOG];
        (tag.load(Ordering::SeqCst) == phase).then(|| ns.load(Ordering::SeqCst))
    }

    fn record_done(&self, done: Vec<Done>) {
        if done.is_empty() { return; }
        let mut t = self.traces.lock().unwrap();
        for d in done {
            if t.len() == TRACE_LOG { t.pop_front(); }
            t.push_back(d);
            self.unfinished.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Drain the timing records of finished updates. Call after
    /// `flush` so the pan timestamps of the last frames are in.
    fn stat(&self, i: usize, since_ns: u64) {
        self.stats[i].fetch_add(self.now_ns() - since_ns, Ordering::Relaxed);
        self.stats[i + 1].fetch_add(1, Ordering::Relaxed);
    }

    /// Accumulated per-step costs since the last call (resets them).
    pub fn take_frame_stats(&self) -> FrameStats {
        let v: Vec<u64> = self.stats.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
        FrameStats {
            admit_ns: v[0], render_ns: v[2], write_ns: v[4], frames: v[5],
            pan_ns: v[6], pans: v[7], idle_pan_ns: v[8], idle_pans: v[9],
            clear_ns: v[10], clears: v[11],
        }
    }

    pub fn take_timings(&self) -> Vec<UpdateTiming> {
        let done: Vec<Done> = self.traces.lock().unwrap().drain(..).collect();
        done.into_iter().map(|d| {
            let since = |ns: u64| Duration::from_nanos(ns.saturating_sub(d.submit_ns));
            UpdateTiming {
                id: d.id,
                admitted: since(d.admit_ns),
                first_pan: d.first_phase.and_then(|p| self.pan_time(p)).map(since),
                last_pan: d.last_phase.and_then(|p| self.pan_time(p)).map(since),
                phases: d.phases,
                changed_pixels: d.changed_pixels,
            }
        }).collect()
    }
}

/// Modular slot index for a phase counter.
fn norm_phase(phase: i32) -> u32 { (phase & 0xf) as u32 }

/// Best-effort `SCHED_FIFO` for the calling thread.
fn set_realtime(priority: i32) {
    #[cfg(target_os = "linux")]
    unsafe {
        // Zeroed then set: musl's `sched_param` has extra fields.
        let mut param: libc::sched_param = core::mem::zeroed();
        param.sched_priority = priority;
        if libc::pthread_setschedparam(libc::pthread_self(), libc::SCHED_FIFO, &param) != 0 {
            log::warn!("swtcon: SCHED_FIFO refused; staying on the normal scheduler");
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = priority;
}

// ---------------------------------------------------------------------
// Generator thread
// ---------------------------------------------------------------------

/// Spawn the generator thread.
pub fn spawn_generator(
    state: Arc<SharedState>,
    fb: Arc<dyn FbStorage>,
    realtime: bool,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name("swtcon-generator".into())
        .spawn(move || {
            if realtime { set_realtime(10); }
            generator_main(state, fb)
        })
        .expect("spawn generator")
}

/// Accumulated cost of each step of the frame pipeline (ns totals and
/// how many times each ran). `frames` counts frames built and written.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameStats {
    pub admit_ns: u64, pub render_ns: u64, pub write_ns: u64, pub frames: u64,
    pub pan_ns: u64, pub pans: u64,
    pub idle_pan_ns: u64, pub idle_pans: u64,
    pub clear_ns: u64, pub clears: u64,
}

fn generator_main(state: Arc<SharedState>, fb: Arc<dyn FbStorage>) {
    let mut comp = Compositor::new();
    // Frames are composed here, in ordinary memory, and the touched
    // columns copied out: the panel framebuffer is very slow to read.
    let mut frame = vec![0u16; FRAME_CELLS];
    let mut dirty = vec![0u8; SCREEN_WIDTH];
    // Recent cost of building one frame, for `late_build`.
    let mut build_ns: u64 = 0;
    loop {
        // Sleep until there is something to take in or something in
        // flight. Predicates are checked under `gen_lock`, which every
        // notifier takes before broadcasting.
        {
            let mut g = state.gen_lock.lock().unwrap();
            while !comp.has_active()
                && comp.pending_count() == 0
                && state.msg_queue.lock().unwrap().is_empty()
                && !state.generator_shutdown.load(Ordering::SeqCst)
            {
                g = state.gen_cond.wait(g).unwrap();
            }
        }
        if state.generator_shutdown.load(Ordering::SeqCst) {
            return;
        }

        // Wait for a free slot BEFORE taking updates in, so whatever
        // arrives while we wait still makes it into this frame.
        if !wait_for_ring_room(&state) {
            return;
        }
        if state.late_build.load(Ordering::Relaxed) && !wait_until_needed(&state, build_ns) {
            return;
        }

        let t0 = state.now_ns();
        {
            let mut q = state.msg_queue.lock().unwrap();
            while let Some(m) = q.pop_front() {
                comp.enqueue(m);
            }
        }
        state.record_done(comp.admit_pending(state.now_ns()));
        state.stat(0, t0);
        if !comp.has_active() {
            continue;
        }

        // Emit one phase of everything in flight into the slot for pan
        // phase `last`. Vsync pans slots `current..last`, so the frame
        // becomes visible to it once `last` is bumped past it.
        //
        // (Upstream wrote slot `last + 1` here. Vsync never pans slot
        // `last` itself, so each update's final phase sat unshown until
        // the next update pushed `last` forward, and an empty slot was
        // shown first instead.)
        let slot_pan_phase = state.last_pan_phase.load(Ordering::SeqCst);
        let slot_idx = norm_phase(slot_pan_phase);

        let t1 = state.now_ns();
        let done = comp.render_frame(&mut frame, &mut dirty, slot_pan_phase);
        state.stat(2, t1);
        let t2 = state.now_ns();

        // SAFETY: the ring invariant gives the generator exclusive use
        // of this slot (and its dirty row) until `last_pan_phase` is
        // bumped below: vsync only touches phases below `last`, and with
        // `max_ring_gap <= RING_GAP_LIMIT` the phase that last used this
        // slot (`last - 16`) was panned and cleared long ago.
        let slot_dirty = unsafe {
            state.dirty_columns.slice_mut(slot_idx as usize * SCREEN_WIDTH, SCREEN_WIDTH)
        };
        unsafe {
            write_frame(fb.slot_ptr(slot_idx).as_ptr(), &mut frame, &mut dirty, slot_dirty);
        }
        state.stat(4, t2);

        state.more_frames.store(comp.has_active(), Ordering::SeqCst);
        state.last_pan_phase.store(slot_pan_phase + 1, Ordering::SeqCst);
        state.notify_vsync();
        state.record_done(done);

        let dt = state.now_ns() - t0;
        build_ns = if dt > build_ns { dt } else { (build_ns * 3 + dt) / 4 };
    }
}

/// Copy the touched columns of `frame` into a pan-buffer slot and reset
/// them in `frame`. Only writes to the slot: each cell's low 16 bits
/// (little-endian) take the drive word; the high 16 are static panel
/// control flags and stay as the slot template has them. A touched
/// column is written whole — the template's drive words are zero.
///
/// # Safety
/// `slot` must point to a pan-buffer slot the caller owns exclusively.
unsafe fn write_frame(slot: *mut u8, frame: &mut [u16], dirty: &mut [u8], slot_dirty: &mut [u8]) {
    for col in 0..SCREEN_WIDTH {
        if dirty[col] == 0 { continue; }
        dirty[col] = 0;
        slot_dirty[col] = 1;
        let cells = &mut frame[col * FRAME_STRIPS..(col + 1) * FRAME_STRIPS];
        // Cell 26 is the first content cell of a line; lines 0..4 are
        // preamble. Cells are 4 bytes, so the u16 writes are aligned.
        let line = unsafe { slot.add((4 + col) * PAN_LINE_SIZE + 26 * 4) };
        for (s, cell) in cells.iter_mut().enumerate() {
            unsafe { (line.add(s * 4) as *mut u16).write_volatile(cell.to_le()); }
            *cell = 0;
        }
    }
}

/// `late_build`: if frames are already queued for the panel, sleep until
/// just before the next one is needed. Returns `false` on shutdown.
///
/// With `q` frames queued and vsync blocked in the pan of the first of
/// them since `last_pan`, the frame we are about to build is picked up
/// at about `last_pan + q * period`. We aim to finish a little before
/// that.
fn wait_until_needed(state: &SharedState, build_ns: u64) -> bool {
    // Margin for the wake-up and for the build itself taking longer
    // than last time. Missing the deadline costs a whole idle frame, so
    // this is generous.
    let budget = 2_500_000 + build_ns * 2;
    let mut g = state.gen_lock.lock().unwrap();
    loop {
        if state.generator_shutdown.load(Ordering::SeqCst) {
            return false;
        }
        let queued = state.last_pan_phase.load(Ordering::SeqCst)
            - state.current_pan_phase.load(Ordering::SeqCst);
        if queued <= 0 {
            return true; // panel is waiting for us
        }
        let period = state.frame_ns.load(Ordering::Relaxed);
        let needed_at = state.last_pan_ns.load(Ordering::SeqCst) + queued as u64 * period;
        let now = state.now_ns();
        if now + budget >= needed_at {
            return true;
        }
        let sleep = Duration::from_nanos(needed_at - budget - now);
        g = state.gen_cond.wait_timeout(g, sleep).unwrap().0;
    }
}

/// Block until ring has room or shutdown. Returns `true` if room is
/// available, `false` if we're shutting down.
fn wait_for_ring_room(state: &SharedState) -> bool {
    let mut g = state.gen_lock.lock().unwrap();
    loop {
        if state.generator_shutdown.load(Ordering::SeqCst) {
            return false;
        }
        let last = state.last_pan_phase.load(Ordering::SeqCst);
        let cur  = state.current_pan_phase.load(Ordering::SeqCst);
        if (last - cur) < state.max_ring_gap.load(Ordering::SeqCst) {
            return true;
        }
        g = state.gen_cond.wait(g).unwrap();
    }
}

// ---------------------------------------------------------------------
// Vsync thread
// ---------------------------------------------------------------------

/// Spawn the vsync thread.
pub fn spawn_vsync(
    state: Arc<SharedState>,
    fb: Arc<dyn FbStorage>,
    realtime: bool,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name("swtcon-vsync".into())
        .spawn(move || {
            if realtime { set_realtime(20); }
            vsync_main(state, fb)
        })
        .expect("spawn vsync")
}

fn vsync_main(state: Arc<SharedState>, fb: Arc<dyn FbStorage>) {
    loop {
        // Drain produced slots: chase last_pan_phase.
        while state.current_pan_phase.load(Ordering::SeqCst)
            < state.last_pan_phase.load(Ordering::SeqCst)
        {
            let cur = state.current_pan_phase.load(Ordering::SeqCst);
            let prev = state.previous_pan_phase.load(Ordering::SeqCst);
            let t = state.now_ns();
            let _ = fb.pan(norm_phase(cur));
            state.stat(6, t);
            state.record_pan(cur, prev == cur - 1);

            state.previous_pan_phase.store(cur, Ordering::SeqCst);
            state.current_pan_phase.store(cur + 1, Ordering::SeqCst);

            if prev >= 0 {
                clear_dirty_buffer(&state, fb.as_ref(), prev);
            }

            state.notify_generator();
        }

        // Out of frames. If the generator still has phases to emit it
        // was too slow for the panel: count it.
        if state.more_frames.load(Ordering::SeqCst)
            && state.current_pan_phase.load(Ordering::SeqCst)
               == state.last_pan_phase.load(Ordering::SeqCst)
            && state.previous_pan_phase.load(Ordering::SeqCst) >= 0
        {
            state.underruns.fetch_add(1, Ordering::Relaxed);
        }

        // Pan to idle slot if not blanked.
        if !state.is_blanked.load(Ordering::SeqCst) {
            let t = state.now_ns();
            let _ = fb.pan(IDLE_SLOT);
            state.stat(8, t);
        }

        // Final dirty-clear of previous slot.
        let prev = state.previous_pan_phase.load(Ordering::SeqCst);
        if prev >= 0 {
            clear_dirty_buffer(&state, fb.as_ref(), prev);
            state.previous_pan_phase.store(-1, Ordering::SeqCst);
            state.notify_generator();
        }

        // Wait for: new pan, shutdown, or clear request.
        {
            let mut g = state.vsync_lock.lock().unwrap();
            while state.current_pan_phase.load(Ordering::SeqCst)
                  == state.last_pan_phase.load(Ordering::SeqCst)
                && !state.vsync_shutdown.load(Ordering::SeqCst)
                && !state.vsync_clear_request.load(Ordering::SeqCst)
            {
                g = state.vsync_cond.wait(g).unwrap();
            }
        }

        // Shutdown takes priority over clear.
        if state.vsync_shutdown.load(Ordering::SeqCst) {
            return;
        }

        // After-wake unblank. The rM2 driver rejects FBIOPAN_DISPLAY
        // while blanked (see Framebuffer::pan docs), so any pan we issue
        // in the next drain loop will silently EINVAL if we don't
        // unblank first.
        //
        // The unblank itself sets the pan offset to `current` and
        // implicitly "consumes" that slot, so we bump previous+current
        // here to avoid the drain loop redundantly re-panning to it.
        let cur  = state.current_pan_phase.load(Ordering::SeqCst);
        let last = state.last_pan_phase.load(Ordering::SeqCst);
        if state.is_blanked.load(Ordering::SeqCst)
            && cur != last
            && !state.vsync_clear_request.load(Ordering::SeqCst)
        {
            if fb.unblank(norm_phase(cur)).is_ok() {
                state.record_pan(cur, false);
                state.is_blanked.store(false, Ordering::SeqCst);
                state.previous_pan_phase.store(cur, Ordering::SeqCst);
                state.current_pan_phase.store(cur + 1, Ordering::SeqCst);
                // As upstream: park on the idle slot right after an
                // unblank, before the drain advances through the frames.
                let t = state.now_ns();
                let _ = fb.pan(IDLE_SLOT);
                state.stat(8, t);
            }
        }
        // Upstream also re-panned to the idle slot on every other wake.
        // The panel is already parked there (see the end of the drain
        // above), so that only delayed the first frame by a period.

        // INIT clear path: handled synchronously by `Swtcon::open` before
        // the runtime spawns; the request flag is only consumed here for
        // forward compatibility with future re-init flows.
        let _ = state.vsync_clear_request.swap(false, Ordering::SeqCst);
    }
}

/// Clear dirty columns for one slot — copy the preamble-formatted
/// content template into per-line content where the generator marked
/// them dirty during encoding. The template preserves the panel
/// control flags in the high 16 bits of each cell.
fn clear_dirty_buffer(state: &SharedState, fb: &dyn FbStorage, pan: i32) {
    let phase = norm_phase(pan);
    let t_clear = state.now_ns();

    // SAFETY: this slot is owned by vsync (generator can't touch it
    // until generator's slot ring wraps back around — back-pressure
    // ensures vsync has already advanced past it).
    let slot_base = unsafe { fb.slot_ptr(phase) };

    // SAFETY: same ring invariant covers this slot's dirty row.
    let dirty_row = unsafe {
        state.dirty_columns.slice_mut(phase as usize * SCREEN_WIDTH, SCREEN_WIDTH)
    };

    let line_size = PAN_LINE_SIZE;
    debug_assert_eq!(state.zero_content_line.len(), line_size);

    for col in 0..SCREEN_WIDTH {
        if dirty_row[col] != 0 {
            unsafe {
                let dst = slot_base.as_ptr().add((4 + col) * line_size);
                core::ptr::copy_nonoverlapping(
                    state.zero_content_line.as_ptr(), dst, line_size);
            }
        }
    }

    dirty_row.fill(0);
    state.stat(10, t_clear);
}

// ---------------------------------------------------------------------
// Public runtime handle
// ---------------------------------------------------------------------

/// Owns the generator + vsync thread handles. On drop, requests shutdown
/// and joins.
pub struct Runtime {
    pub state: Arc<SharedState>,
    generator: Option<JoinHandle<()>>,
    vsync: Option<JoinHandle<()>>,
}

impl Runtime {
    pub fn new(fb: Arc<dyn FbStorage>) -> Self { Self::with_options(fb, Options::default()) }

    pub fn with_options(fb: Arc<dyn FbStorage>, opts: Options) -> Self {
        let state = SharedState::with_options(opts);
        let generator = Some(spawn_generator(state.clone(), fb.clone(), opts.realtime));
        let vsync = Some(spawn_vsync(state.clone(), fb, opts.realtime));
        Self { state, generator, vsync }
    }

    pub fn submit(&self, msg: UpdateMsg) -> u64 { self.state.submit(msg) }

    /// Wait until every submitted update is fully encoded and vsync has
    /// panned through all of it. Polls; not async.
    pub fn flush(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if self.state.pending_count() == 0
                && self.state.current_pan_phase.load(Ordering::SeqCst)
                   == self.state.last_pan_phase.load(Ordering::SeqCst)
            {
                return true;
            }
            if Instant::now() >= deadline { return false; }
            thread::sleep(Duration::from_millis(2));
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.state.request_shutdown();
        if let Some(h) = self.generator.take() { let _ = h.join(); }
        if let Some(h) = self.vsync.take() { let _ = h.join(); }
    }
}

// ---------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fb::FbError;
    use crate::waveform::PhaseTable;
    use core::ptr::NonNull;
    use std::sync::atomic::{AtomicU32, AtomicUsize};

    /// Mock fb: backing Vec<u8> for slots, Mutex<Vec<...>> log of ioctl
    /// calls. Threads can share via Arc.
    struct MockFb {
        slots:   UnsafeStorage,
        slot_sz: usize,
        n_slots: u32,
        pans:    AtomicU32,
        blanks:  AtomicU32,
        unblanks: AtomicU32,
        last_pan_idx: AtomicI32,
    }

    impl MockFb {
        fn new(n_slots: u32, slot_sz: usize) -> Arc<Self> {
            Arc::new(Self {
                slots: UnsafeStorage::new(n_slots as usize * slot_sz),
                slot_sz,
                n_slots,
                pans:    AtomicU32::new(0),
                blanks:  AtomicU32::new(0),
                unblanks: AtomicU32::new(0),
                last_pan_idx: AtomicI32::new(-1),
            })
        }
    }

    impl FbStorage for MockFb {
        fn slot_size(&self) -> usize { self.slot_sz }
        fn slot_count(&self) -> u32 { self.n_slots }
        unsafe fn slot_ptr(&self, idx: u32) -> NonNull<u8> {
            assert!(idx < self.n_slots);
            unsafe {
                NonNull::new_unchecked(
                    self.slots.ptr.add(idx as usize * self.slot_sz)
                )
            }
        }
        fn pan(&self, idx: u32) -> Result<(), FbError> {
            self.pans.fetch_add(1, Ordering::SeqCst);
            self.last_pan_idx.store(idx as i32, Ordering::SeqCst);
            Ok(())
        }
        fn blank(&self) -> Result<(), FbError> {
            self.blanks.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn unblank(&self, _idx: u32) -> Result<(), FbError> {
            self.unblanks.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    fn fake_phase_table(phase_count: u32) -> Arc<PhaseTable> {
        let phase_bytes = ((phase_count + 7) >> 3) as usize;
        let data = vec![0u16; phase_bytes * 256];
        Arc::new(PhaseTable { phase_count, data })
    }

    /// One 8-pixel strip in panel column `col`, driven to `gray`.
    fn strip_msg(col: u16, gray: u8, phase_count: u32) -> UpdateMsg {
        UpdateMsg {
            rect: PanelRect {
                row_min: 0, row_max: 7,
                col_min: col, col_max: col,
            },
            buffer: vec![gray; 8],   // 1 col × 8 rows
            width:  8,
            waveform: fake_phase_table(phase_count),
            phase_limit: None,
        }
    }

    /// Black strip at column 100 (the panel starts white, so it drives).
    fn tiny_msg(phase_count: u32) -> UpdateMsg { strip_msg(100, 0, phase_count) }

    #[test]
    fn shutdown_idle_runtime_returns_promptly() {
        let fb = MockFb::new(PAN_BUFFERS_COUNT as u32 + 1,
                             PAN_BUFFER_SIZE * PAN_LINE_SIZE);
        let rt = Runtime::new(fb);
        let start = Instant::now();
        drop(rt);
        assert!(start.elapsed() < Duration::from_secs(1),
            "drop took too long: {:?}", start.elapsed());
    }

    #[test]
    fn one_msg_drains() {
        let fb: Arc<dyn FbStorage> = MockFb::new(PAN_BUFFERS_COUNT as u32 + 1,
                                                  PAN_BUFFER_SIZE * PAN_LINE_SIZE);
        let rt = Runtime::new(fb.clone());

        // The runtime's own vsync thread consumes the frames. Upstream ran
        // a second fake consumer in these tests; it raced the real one and
        // could push current_pan_phase past last_pan_phase.
        let phases = 25;
        rt.submit(tiny_msg(phases));

        assert!(rt.flush(Duration::from_secs(2)),
            "msg didn't drain in 2s; pending={} cur={} last={}",
            rt.state.pending_count(),
            rt.state.current_pan_phase.load(Ordering::SeqCst),
            rt.state.last_pan_phase.load(Ordering::SeqCst));

        assert_eq!(rt.state.last_pan_phase.load(Ordering::SeqCst), phases as i32);
    }

    #[test]
    fn many_msgs_drain_in_order() {
        let fb: Arc<dyn FbStorage> = MockFb::new(PAN_BUFFERS_COUNT as u32 + 1,
                                                  PAN_BUFFER_SIZE * PAN_LINE_SIZE);
        let rt = Runtime::new(fb.clone());

        let phases_each = 8;
        let n_msgs = 50;
        // Alternate black/white on the same pixels: every update
        // conflicts with the one before it, so they must run one after
        // another, in order.
        for i in 0..n_msgs {
            rt.submit(strip_msg(100, if i % 2 == 0 { 0 } else { 15 }, phases_each));
        }
        assert!(rt.flush(Duration::from_secs(5)),
            "msgs didn't drain; pending={}", rt.state.pending_count());

        let total = phases_each as i32 * n_msgs as i32;
        assert_eq!(rt.state.last_pan_phase.load(Ordering::SeqCst), total);
    }

    #[test]
    fn back_pressure_holds_generator_when_consumer_stalls() {
        // No consumer thread — vsync is a real thread but receives no
        // pan-advance signals from outside, so it will stall too. The
        // generator should fill the ring (up to MAX_RING_GAP) and then
        // block, NOT spin the CPU or panic.
        let fb: Arc<dyn FbStorage> = MockFb::new(PAN_BUFFERS_COUNT as u32 + 1,
                                                  PAN_BUFFER_SIZE * PAN_LINE_SIZE);
        let rt = Runtime::new(fb);

        // Submit a single msg with many phases — generator should only
        // emit MAX_RING_GAP of them before blocking.
        rt.submit(tiny_msg(100));

        // Wait long enough for generator to make its progress.
        thread::sleep(Duration::from_millis(50));

        let last = rt.state.last_pan_phase.load(Ordering::SeqCst);
        let cur  = rt.state.current_pan_phase.load(Ordering::SeqCst);

        // Vsync, with no generator-side gating, will pan everything as
        // fast as it can — so cur catches up to last quickly. The check
        // is that we haven't blown past 100 (the msg's full count) or
        // hung indefinitely.
        assert!(last <= 100, "generator overran its msg: last={last}");
        assert!(cur <= last, "vsync got ahead: cur={cur} last={last}");
        // No assertion on exactly how far we got — depends on scheduler.
        // What matters is that after shutdown we don't deadlock.

        let start = Instant::now();
        drop(rt);
        assert!(start.elapsed() < Duration::from_secs(1),
            "drop took too long: {:?}", start.elapsed());
    }

    #[test]
    fn stress_concurrent_producers() {
        let fb: Arc<dyn FbStorage> = MockFb::new(PAN_BUFFERS_COUNT as u32 + 1,
                                                  PAN_BUFFER_SIZE * PAN_LINE_SIZE);
        let rt = Runtime::new(fb.clone());

        // 4 producers, each toggling its own column 25 times. Within a
        // producer the updates conflict (serial); across producers they
        // are disjoint (concurrent).
        let n_producers = 4;
        let per_producer = 25;
        let total_phases = AtomicUsize::new(0);
        thread::scope(|s| {
            for p in 0..n_producers {
                let rt = &rt;
                let total_phases = &total_phases;
                s.spawn(move || {
                    for i in 0..per_producer {
                        let gray = if i % 2 == 0 { 0 } else { 15 };
                        rt.submit(strip_msg(100 + 10 * p as u16, gray, 8));
                        total_phases.fetch_add(8, Ordering::SeqCst);
                    }
                });
            }
        });

        assert!(rt.flush(Duration::from_secs(10)),
            "stress drain timed out; pending={}", rt.state.pending_count());

        // Fully concurrent = one producer's worth of frames; fully
        // serial = all of them.
        let serial = (n_producers * per_producer * 8) as i32;
        let last = rt.state.last_pan_phase.load(Ordering::SeqCst);
        assert!(last >= (per_producer * 8) as i32 && last <= serial, "last={last}");
        assert_eq!(rt.state.take_timings().len(), n_producers * per_producer);

    }

    #[test]
    fn disjoint_updates_share_frames() {
        let fb: Arc<dyn FbStorage> = MockFb::new(PAN_BUFFERS_COUNT as u32 + 1,
                                                  PAN_BUFFER_SIZE * PAN_LINE_SIZE);
        let rt = Runtime::new(fb);
        // Stall the generator so all ten are queued before the first
        // frame is built.
        let n = 10;
        let ids: Vec<u64> = {
            let g = rt.state.gen_lock.lock().unwrap();
            let ids = (0..n).map(|i| {
                let id = rt.state.next_id.fetch_add(1, Ordering::SeqCst);
                rt.state.unfinished.fetch_add(1, Ordering::SeqCst);
                rt.state.msg_queue.lock().unwrap().push_back(Queued {
                    id, submit_ns: rt.state.now_ns(), msg: strip_msg(100 + 10 * i, 0, 20),
                });
                id
            }).collect();
            rt.state.gen_cond.notify_all();
            drop(g);
            ids
        };
        assert!(rt.flush(Duration::from_secs(5)));
        assert_eq!(rt.state.last_pan_phase.load(Ordering::SeqCst), 20,
            "ten disjoint 20-phase updates must take 20 frames, not 200");
        let t = rt.state.take_timings();
        assert_eq!(t.iter().map(|x| x.id).collect::<Vec<_>>().len(), ids.len());
        for x in &t {
            assert_eq!(x.phases, 20);
            assert_eq!(x.changed_pixels, 8);
            assert!(x.first_pan.is_some() && x.last_pan.is_some());
            assert!(x.first_pan <= x.last_pan);
        }
    }

    #[test]
    fn ring_gap_is_clamped() {
        let s = SharedState::with_options(Options { max_ring_gap: 99, ..Options::default() });
        assert_eq!(s.max_ring_gap.load(Ordering::SeqCst), RING_GAP_LIMIT);
        s.set_max_ring_gap(0);
        assert_eq!(s.max_ring_gap.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn write_frame_touches_only_drive_words_of_dirty_columns() {
        let mut slot = vec![0u8; PAN_BUFFER_SIZE * PAN_LINE_SIZE];
        fill_pan_buffer(&mut slot, 0);
        let template = slot.clone();

        let mut frame = vec![0u16; FRAME_CELLS];
        let mut dirty = vec![0u8; SCREEN_WIDTH];
        let mut slot_dirty = vec![0u8; SCREEN_WIDTH];
        frame[700 * FRAME_STRIPS + 5] = 0xBEEF;
        frame[700 * FRAME_STRIPS + 233] = 0x1234;
        dirty[700] = 1;
        frame[9 * FRAME_STRIPS] = 0xFFFF; // column not marked dirty: must not be written

        unsafe { write_frame(slot.as_mut_ptr(), &mut frame, &mut dirty, &mut slot_dirty); }

        let at = |col: usize, strip: usize| (4 + col) * PAN_LINE_SIZE + (26 + strip) * 4;
        let word = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
        assert_eq!(word(&slot, at(700, 5)), 0xBEEF);
        assert_eq!(word(&slot, at(700, 233)), 0x1234);
        // High halves (panel control flags) are untouched.
        assert_eq!(word(&slot, at(700, 5) + 2), word(&template, at(700, 5) + 2));
        // Everything outside column 700's drive words is untouched.
        let mut expect = template.clone();
        expect[at(700, 5)..at(700, 5) + 2].copy_from_slice(&0xBEEFu16.to_le_bytes());
        expect[at(700, 233)..at(700, 233) + 2].copy_from_slice(&0x1234u16.to_le_bytes());
        assert!(slot == expect);
        // Frame column reset, flags handed over.
        assert!(frame[700 * FRAME_STRIPS..701 * FRAME_STRIPS].iter().all(|&c| c == 0));
        assert_eq!(frame[9 * FRAME_STRIPS], 0xFFFF);
        assert_eq!((dirty[700], slot_dirty[700], slot_dirty[9]), (0, 1, 0));
    }

    #[test]
    fn late_build_still_drains_and_orders_pans() {
        let fb: Arc<dyn FbStorage> = MockFb::new(PAN_BUFFERS_COUNT as u32 + 1,
                                                  PAN_BUFFER_SIZE * PAN_LINE_SIZE);
        let rt = Runtime::with_options(fb, Options { late_build: true, ..Options::default() });
        for i in 0..5 {
            rt.submit(strip_msg(100 + 10 * i, 0, 6));
            thread::sleep(Duration::from_millis(3));
        }
        assert!(rt.flush(Duration::from_secs(5)));
        let t = rt.state.take_timings();
        assert_eq!(t.len(), 5);
        for x in &t {
            assert_eq!(x.phases, 6);
            assert!(x.first_pan.unwrap() <= x.last_pan.unwrap());
        }
    }
}
