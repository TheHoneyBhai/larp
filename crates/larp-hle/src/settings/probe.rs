//! Ours (Dec 8): which of the title's settings that take effect at once buy
//! frame time in heavy scenes, measured while the player plays.
//!
//! `LARP_PROBE=lod_scale=0.5,grass_lod=0.5,...`: each lever in turn is set to
//! its value for [`HOLD`], then back to what the run had for [`HOLD`] (the
//! same scene, seconds apart), the first [`SETTLE`] of each half not
//! measured; frames are counted by the layer's frame number. A line per pair
//! and, every [`SUMMARY`] pairs of a lever, its mean difference overall and
//! in heavy scenes (the run's own setting slower than [`HEAVY_MS`] a frame),
//! where the frame rate is what the player feels. The levers go back to the
//! run's values when the probe ends (never: it runs for the run). Pairs
//! where both halves are near the frame cap say nothing and are not counted.

use std::time::{Duration, Instant};

use super::{Pick, QUEUED, state};

/// Dec 8, his run 7: a switch rebuilds for a few seconds, so 4 s halves
/// measured the rebuild; now 12 s, the first 5 s the switch's own.
const HOLD: Duration = Duration::from_secs(12);
const SETTLE: Duration = Duration::from_secs(5);
const SUMMARY: u32 = 4;
const HEAVY_MS: f64 = 30.0;
/// Frames faster than this are at the cap (60 a second): no measure.
const CAPPED_MS: f64 = 17.5;

struct Lever {
    key: String,
    low: Pick,
    base: Pick,
    /// Pairs counted, and the sums of (base - low) ms, overall and heavy.
    n: u32,
    sum: f64,
    heavy_n: u32,
    heavy_sum: f64,
    /// Pairs whose switch hitch was measured, its sum and worst (ms).
    hitches: u32,
    hitch_sum: f64,
    hitch_worst: f64,
    /// The first pair's hitch (kept apart: compiles happen there).
    first_hitch: Option<f64>,
    /// Quick visits made.
    visits: u32,
}

/// Starts the probe if `LARP_PROBE` names levers: once, after the settings
/// manager's update is hooked (changes take effect at once).
pub(super) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    let Some(list) = std::env::var("LARP_PROBE").ok().filter(|v| !v.trim().is_empty()) else { return };
    STARTED.call_once(|| {
        let mut levers = Vec::new();
        {
            let guard = state();
            let Some(s) = guard.as_ref() else { return };
            for item in list.split(',') {
                let Some((key, value)) = item.split_once('=') else { continue };
                let (key, value) = (key.trim(), value.trim());
                let Ok(value) = value.parse::<f64>() else { continue };
                let Some(o) = s.opts.iter().find(|o| o.def.key.eq_ignore_ascii_case(key)) else {
                    println!("settings       probe: no option {key}");
                    continue;
                };
                if !o.def.target.in_block() {
                    println!("settings       probe: {key} is the layer's own: not probed");
                    continue;
                }
                let Some(low) = o
                    .def
                    .choices
                    .iter()
                    .enumerate()
                    .min_by(|a, b| (a.1.value - value).abs().total_cmp(&(b.1.value - value).abs()))
                    .map(|(i, _)| i)
                else {
                    continue;
                };
                levers.push(Lever {
                    key: o.def.key.to_owned(),
                    low: Some(low),
                    base: o.running,
                    n: 0,
                    sum: 0.0,
                    heavy_n: 0,
                    heavy_sum: 0.0,
                    hitches: 0,
                    hitch_sum: 0.0,
                    hitch_worst: 0.0,
                    first_hitch: None,
                    visits: 0,
                });
            }
        }
        if levers.is_empty() {
            return;
        }
        let names: Vec<String> = levers.iter().map(|l| l.key.clone()).collect();
        println!("settings       probe: {} levers, {}s down then {}s back each: {}", levers.len(), HOLD.as_secs(), HOLD.as_secs(), names.join(", "));
        let _ = std::thread::Builder::new().name("larp settings probe".into()).spawn(move || run(levers));
    });
}

/// Hands `pick` of option `key` to the title at its next update.
fn set(key: &str, pick: Pick) {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    if let Some(o) = s.opts.iter_mut().find(|o| o.def.key == key) {
        o.queued = Some(pick);
        QUEUED.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// Frames over `span` from now, as (ms from the start the frame ended, its
/// length ms): the counter polled every millisecond.
fn frames(span: Duration) -> Vec<(f64, f64)> {
    let start = Instant::now();
    let (mut last_frame, mut last_at) = (larp_gpu::frame::current(), start);
    let mut out = Vec::new();
    while start.elapsed() < span {
        std::thread::sleep(Duration::from_millis(1));
        let f = larp_gpu::frame::current();
        let now = Instant::now();
        if f != last_frame {
            out.push(((now - start).as_secs_f64() * 1000.0, (now - last_at).as_secs_f64() * 1000.0));
            (last_frame, last_at) = (f, now);
        }
    }
    out
}

/// A half: the switch's first `SETTLE` (its longest frame, and how long
/// frames stayed slower than twice the steady ones), the scene's own worst
/// frame after it, and milliseconds a frame over the rest; `None` while no
/// frames came (a load, the title paused).
struct Half {
    hitch: f64,
    slow_for: f64,
    steady_worst: f64,
    ms: Option<f64>,
}

fn measure() -> Half {
    let settle = frames(SETTLE);
    let steady = frames(HOLD - SETTLE);
    let ms = (steady.len() >= 3).then(|| steady.iter().map(|f| f.1).sum::<f64>() / steady.len() as f64);
    let hitch = settle.iter().map(|f| f.1).fold(0.0, f64::max);
    let steady_worst = steady.iter().map(|f| f.1).fold(0.0, f64::max);
    // The last slow frame of the settle: the rebuild ran until it.
    let slow_for = ms.map_or(0.0, |m| settle.iter().filter(|f| f.1 > 2.0 * m).map(|f| f.0).fold(0.0, f64::max) / 1000.0);
    Half { hitch, slow_for, steady_worst, ms }
}

/// Quick windows (Dec 8, run 8: after its first switch a lever switches with
/// no hitch, and 12 s halves drifted with the scene): 1.5 s, the first
/// 0.4 s not counted for the cost.
const WINDOW: Duration = Duration::from_millis(1500);
const WINDOW_SKIP_MS: f64 = 400.0;
/// A-B-B-A quads a visit (6 s each).
const QUADS: usize = 6;

/// A quick window: ms a frame after its skip, and its longest frame.
fn window() -> (Option<f64>, f64) {
    let f = frames(WINDOW);
    let counted: Vec<f64> = f.iter().filter(|x| x.0 >= WINDOW_SKIP_MS).map(|x| x.1).collect();
    let worst = f.iter().map(|x| x.1).fold(0.0, f64::max);
    ((counted.len() >= 3).then(|| counted.iter().sum::<f64>() / counted.len() as f64), worst)
}

/// A visit after the warm-up: `QUADS` of lowered, as run, as run, lowered
/// (a steady drift of the scene cancels); prints the visit's median.
fn quick(l: &mut Lever) {
    let mut diffs = Vec::new();
    let mut bases = Vec::new();
    let mut hitch = 0.0f64;
    for _ in 0..QUADS {
        set(&l.key, l.low);
        let a = window();
        set(&l.key, l.base);
        let b = window();
        let c = window();
        set(&l.key, l.low);
        let d = window();
        set(&l.key, l.base);
        // A window after a switch against the one after none.
        hitch = hitch.max(a.1.max(b.1).max(d.1) - c.1);
        let (Some(a), Some(b), Some(c), Some(d)) = (a.0, b.0, c.0, d.0) else { continue };
        let (low, base) = ((a + d) / 2.0, (b + c) / 2.0);
        if low < CAPPED_MS && base < CAPPED_MS {
            continue;
        }
        let diff = base - low;
        diffs.push(diff);
        bases.push(base);
        l.n += 1;
        l.sum += diff;
        if base >= HEAVY_MS {
            l.heavy_n += 1;
            l.heavy_sum += diff;
        }
    }
    l.hitches += 1;
    l.hitch_sum += hitch.max(0.0);
    l.hitch_worst = l.hitch_worst.max(hitch);
    if diffs.is_empty() {
        println!("settings       probe: {} quick: no quad measured (capped or no frames); switch hitch {:.0} ms", l.key, hitch.max(0.0));
        return;
    }
    diffs.sort_by(f64::total_cmp);
    let median = diffs[diffs.len() / 2];
    let base = bases.iter().sum::<f64>() / bases.len() as f64;
    println!(
        "settings       probe: {} quick: saves {:+.1} ms a frame (median of {} quads, as run {:.1} ms = {:.0} fps{}); switch hitch {:.0} ms",
        l.key,
        median,
        diffs.len(),
        base,
        1000.0 / base,
        if base >= HEAVY_MS { ", heavy" } else { "" },
        hitch.max(0.0)
    );
}

fn run(mut levers: Vec<Lever>) {
    // The world first.
    std::thread::sleep(Duration::from_secs(45));
    let mut i = 0;
    loop {
        let n = levers.len();
        let l = &mut levers[i % n];
        i += 1;
        if l.first_hitch.is_some() {
            quick(l);
            l.visits += 1;
            if l.visits % SUMMARY == 0 {
                summary(l);
            }
            continue;
        }
        set(&l.key, l.low);
        let down = measure();
        set(&l.key, l.base);
        let up = measure();
        // The switch's own hitch: its longest frame over the scene's worst.
        let hitch = |h: &Half| (h.hitch - h.steady_worst).max(0.0);
        let (hd, hu) = (hitch(&down), hitch(&up));
        // The warm-up: the first pair compiles what the new setting needs
        // (if anything); the quick visits after it show whether that stays.
        l.first_hitch = Some(hd.max(hu));
        let fmt = |m: Option<f64>| m.map_or("-".to_owned(), |m| format!("{m:.1} ms"));
        println!(
            "settings       probe: {} warm-up (12 s halves): lowered {}, as run {}; switch hitch {:.0} ms down, {:.0} ms up; slow for {:.1} s down, {:.1} s up",
            l.key,
            fmt(down.ms),
            fmt(up.ms),
            hd,
            hu,
            down.slow_for,
            up.slow_for
        );
    }
}

fn summary(l: &Lever) {
    println!(
        "settings       probe summary: {} saves {:.1} ms a frame on average over {} quads; in heavy scenes {} over {} quads; switch hitch the first time {:.0} ms, after it {:.0} ms on average, {:.0} ms at worst over {} visits",
        l.key,
        l.sum / f64::from(l.n.max(1)),
        l.n,
        if l.heavy_n > 0 { format!("{:.1} ms", l.heavy_sum / f64::from(l.heavy_n)) } else { "-".to_owned() },
        l.heavy_n,
        l.first_hitch.unwrap_or(0.0),
        l.hitch_sum / f64::from(l.hitches.max(1)),
        l.hitch_worst,
        l.hitches
    );
}
