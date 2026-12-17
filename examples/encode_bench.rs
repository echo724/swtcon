//! CPU-only: how long does it take to build one frame? No framebuffer
//! needed, so it runs on a PC and on the tablet with the stock UI up.
//!
//!     encode_bench            # prints ms per frame for a few workloads
//!
//! The panel wants a frame every ~12 ms; anything above that stretches
//! the waveform.

use std::sync::Arc;
use std::time::Instant;

use swtcon::compositor::{Compositor, PanelRect, Queued, UpdateMsg};
use swtcon::constants::{PAN_BUFFER_SIZE, PAN_LINE_SIZE, SCREEN_HEIGHT, SCREEN_WIDTH};
use swtcon::waveform::PhaseTable;

fn table(phases: u32) -> Arc<PhaseTable> {
    let bytes = ((phases + 7) >> 3) as usize;
    let mut data = vec![0u16; bytes * 256];
    for (i, v) in data.iter_mut().enumerate() {
        let (s, t) = ((i >> 4) & 0xF, i & 0xF);
        if s != t { *v = 0x5555u16.rotate_left((i % 7) as u32); }
    }
    Arc::new(PhaseTable { phase_count: phases, data })
}

fn noise(n: usize, levels: u32) -> Vec<u8> {
    let mut x = 12345u32;
    (0..n).map(|_| {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        (((x >> 24) % levels) * (15 / (levels - 1).max(1))) as u8
    }).collect()
}

fn run(name: &str, rect: PanelRect, buffer: Vec<u8>) {
    let phases = 20;
    let mut c = Compositor::new();
    let width = rect.row_max - rect.row_min + 1;
    c.enqueue(Queued { id: 1, submit_ns: 0, msg: UpdateMsg {
        rect, buffer, width, waveform: table(phases), phase_limit: None } });
    let t0 = Instant::now();
    c.admit_pending(0);
    let admit = t0.elapsed();

    let mut slot = vec![0u8; PAN_BUFFER_SIZE * PAN_LINE_SIZE];
    let mut dirty = vec![0u8; SCREEN_WIDTH];
    let t0 = Instant::now();
    for p in 0..phases {
        c.render_frame(&mut slot, &mut dirty, p as i32);
    }
    let per = t0.elapsed().as_secs_f64() * 1000.0 / phases as f64;
    println!("{name}: admit {:.1} ms, frame {per:.2} ms", admit.as_secs_f64() * 1000.0);
}

fn main() {
    let full = PanelRect { row_min: 0, row_max: SCREEN_HEIGHT as u16 - 1,
                           col_min: 0, col_max: SCREEN_WIDTH as u16 - 1 };
    let n = SCREEN_WIDTH * SCREEN_HEIGHT;
    run("full screen, flat black    ", full, vec![0u8; n]);
    run("full screen, b/w noise     ", full, noise(n, 2));
    run("full screen, 16-gray noise ", full, noise(n, 16));
    let half = PanelRect { row_min: 0, row_max: 935, col_min: 0, col_max: SCREEN_WIDTH as u16 - 1 };
    run("half screen, 16-gray noise ", half, noise(SCREEN_WIDTH * 936, 16));
    let small = PanelRect { row_min: 800, row_max: 903, col_min: 600, col_max: 699 };
    run("100x104, flat black        ", small, vec![0u8; 100 * 104]);
    let dab = PanelRect { row_min: 800, row_max: 815, col_min: 600, col_max: 615 };
    run("16x16 pen dab              ", dab, vec![0u8; 256]);
}
