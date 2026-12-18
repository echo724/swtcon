//! Measures where the time of a refresh goes on the rM2 panel, and how
//! a pen-like stream of small updates behaves.
//!
//! Run on device (stock UI stopped; it owns /dev/fb0):
//!     scp refresh_bench root@remarkable:/home/root/
//!     systemctl stop xochitl
//!     /home/root/refresh_bench /var/lib/uboot/<panel>.wbf [--gap N] [--realtime] [--late]
//!     systemctl start xochitl
//!
//! Columns: `admit` = submit -> generator took it in; `first` = submit ->
//! pan ioctl of its first frame returned (panel starts driving);
//! `last` = submit -> pan ioctl of its last frame returned.

use std::path::{Path, PathBuf};
use std::thread::sleep;
use std::time::{Duration, Instant};

use swtcon::{Mode, Options, Rect, Swtcon, UpdateTiming};

const W: usize = 1404;
const H: usize = 1872;

fn ms(d: Duration) -> f64 { d.as_secs_f64() * 1000.0 }

fn summarize(name: &str, t: &[UpdateTiming], wall: Duration) {
    let driven: Vec<&UpdateTiming> = t.iter().filter(|x| x.first_pan.is_some()).collect();
    if driven.is_empty() {
        println!("{name}: nothing driven ({} updates, wall {:.1} ms)", t.len(), ms(wall));
        return;
    }
    let stat = |f: &dyn Fn(&UpdateTiming) -> Option<Duration>| {
        let mut v: Vec<f64> = driven.iter().filter_map(|x| f(x)).map(ms).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let avg = v.iter().sum::<f64>() / v.len().max(1) as f64;
        (avg, v.first().copied().unwrap_or(0.0), v.last().copied().unwrap_or(0.0))
    };
    let (a_avg, _, a_max) = stat(&|x| Some(x.admitted));
    let (f_avg, f_min, f_max) = stat(&|x| x.first_pan);
    let (l_avg, _, l_max) = stat(&|x| x.last_pan);
    println!(
        "{name}: n={} phases={} | admit avg {a_avg:.1} max {a_max:.1} | first avg {f_avg:.1} min {f_min:.1} max {f_max:.1} | last avg {l_avg:.1} max {l_max:.1} | wall {:.1} ms",
        driven.len(), driven[0].phases, ms(wall),
    );
}

/// One update from idle, `n` times, panel reset to white in between.
fn single(name: &str, sw: &Swtcon, white: &[u16], image: &[u16], mode: Mode, rect: Rect, n: usize) {
    let mut all = Vec::new();
    let mut wall = Duration::ZERO;
    for _ in 0..n {
        let _ = sw.update(white, Rect::full(), Mode::Gc16);
        let _ = sw.flush(Duration::from_secs(60));
        let _ = sw.take_timings();
        sleep(Duration::from_millis(200)); // let the panel go idle

        let t0 = Instant::now();
        let _ = sw.update(image, rect, mode);
        let _ = sw.flush(Duration::from_secs(60));
        wall += t0.elapsed();
        all.extend(sw.take_timings());
    }
    summarize(name, &all, wall / n as u32);
    println!("    underruns so far: {}", sw.underruns());
    print_stats(sw);
}

/// A diagonal "pen stroke": one 16x16 black dab every `interval`, each
/// overlapping the previous one, like consecutive stroke segments.
fn pen(name: &str, sw: &Swtcon, white: &[u16], interval: Duration) {
    let _ = sw.update(white, Rect::full(), Mode::Gc16);
    let _ = sw.flush(Duration::from_secs(60));
    let _ = sw.take_timings();
    sleep(Duration::from_millis(200));

    let mut image = white.to_vec();
    let t0 = Instant::now();
    for i in 0..60usize {
        let (x, y) = (300 + i * 8, 600 + i * 8);
        for yy in y..y + 16 {
            for xx in x..x + 16 {
                image[yy * W + xx] = 0x0000;
            }
        }
        let r = Rect { x1: x as u16, y1: y as u16, x2: (x + 15) as u16, y2: (y + 15) as u16 };
        let _ = sw.update(&image, r, Mode::Du);
        sleep(interval);
    }
    let _ = sw.flush(Duration::from_secs(60));
    summarize(name, &sw.take_timings(), t0.elapsed());
    println!("    underruns so far: {}", sw.underruns());
    print_stats(sw);
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut path: Option<PathBuf> = None;
    let mut opts = Options::default();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gap" => opts.max_ring_gap = args.next().and_then(|v| v.parse().ok()).expect("--gap N"),
            "--realtime" => opts.realtime = true,
            "--late" => opts.late_build = true,
            _ => path = Some(PathBuf::from(a)),
        }
    }
    let path = path.expect("usage: refresh_bench <wbf> [--gap N] [--realtime] [--late]");
    println!("options: {opts:?}");

    let t0 = Instant::now();
    let sw = Swtcon::open_with(Path::new("/dev/fb0"), &path, opts).expect("open swtcon");
    println!("open (wbf parse + INIT clear): {:.1} ms", ms(t0.elapsed()));
    println!("temperature: {:?}", sw.temperature());

    let white = vec![0xFFFFu16; W * H];
    let mut spotted = white.clone();
    for y in 800..900 {
        for x in 600..700 {
            spotted[y * W + x] = 0x0000;
        }
    }
    let small = Rect { x1: 600, y1: 800, x2: 699, y2: 899 };
    let tiny = Rect { x1: 600, y1: 800, x2: 619, y2: 819 };

    println!("-- single update from idle (ms since submit) --");
    single("DU   100x100", &sw, &white, &spotted, Mode::Du, small, 5);
    single("DU   20x20  ", &sw, &white, &spotted, Mode::Du, tiny, 5);
    single("GLF  100x100", &sw, &white, &spotted, Mode::Glf, small, 5);
    single("GC16 100x100", &sw, &white, &spotted, Mode::Gc16, small, 5);
    let black = vec![0x0000u16; W * H];
    single("GC16 full   ", &sw, &white, &black, Mode::Gc16, Rect::full(), 2);

    println!("-- pen-like stream: 60 overlapping DU dabs --");
    pen("pen every 12 ms", &sw, &white, Duration::from_millis(12));
    pen("pen every 5 ms ", &sw, &white, Duration::from_millis(5));

    let _ = sw.update(&white, Rect::full(), Mode::Gc16);
    let _ = sw.flush(Duration::from_secs(60));
    println!("temperature at end: {:?}", sw.temperature());
    println!("done");
}

fn print_stats(sw: &Swtcon) {
    let s = sw.take_frame_stats();
    let per = |ns: u64, n: u64| if n == 0 { 0.0 } else { ns as f64 / n as f64 / 1e6 };
    println!("    per frame ms: admit {:.2} render {:.2} write {:.2} ({} frames) | pan {:.2} x{} | idle pan {:.2} x{} | clear {:.2} x{}",
        per(s.admit_ns, s.frames), per(s.render_ns, s.frames), per(s.write_ns, s.frames), s.frames,
        per(s.pan_ns, s.pans), s.pans, per(s.idle_pan_ns, s.idle_pans), s.idle_pans,
        per(s.clear_ns, s.clears), s.clears);
}
