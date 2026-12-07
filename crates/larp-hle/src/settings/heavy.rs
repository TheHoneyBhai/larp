//! Ours (Dec 8): the heavy-scene mode. When the frame rate falls under
//! [`ENTER_FPS`] (a fight, a busy street), a bundle of the title's settings
//! that take effect at once with no rebuild of its renderer's resources is
//! lowered together; when the scene is light again (the lowered frame rate
//! at [`EXIT_FPS`] for [`EXIT_HOLD`]) they go back. Husnain, Dec 8: 30+ fps
//! first, lower quality in heavy scenes is fine, but no "2D mush"; so only
//! settings that switch with no renderer rebuild (a hitch each time), and
//! none to its lowest where that would show the most.
//!
//! The probe (run 9) found no one of the effect settings buys more than
//! 0-3 ms in a fight; this tries them together, with the model detail and
//! small-object culling the probe never measured in steady play. Every
//! switch logs the frame rate before and, 10 s on, after it: the gain.
//!
//! `LARP_HEAVY=1`: the bundle below; `LARP_HEAVY=key=value,...`: that bundle
//! instead. `LARP_HEAVY_TRIGGER=<file>`: "on" holds the lowered bundle,
//! "off" holds the run's settings, "auto" gives it back to the frame rate
//! (a test switch; read when the file changes).

use std::time::{Duration, Instant};

use super::{Pick, QUEUED, state};

/// The bundle: (option, value) with the value matched to the nearest choice.
/// Quality levels are low 0, medium 1, high 2, ultra 3; switches off 0, on 1.
const BUNDLE: &[(&str, f64)] = &[
    // Model detail distance and tiny objects: fewer and lighter draws (the
    // fights are draw / mesh bound).
    ("object_detail_distance", 0.5),
    ("small_cull_threshold", 2.0),
    ("tessellation", 0.0),
    ("pom_quality", 0.0),
    // Effects.
    ("decal_quality", 0.0),
    ("particle_quality", 0.0),
    ("volumetrics_quality", 0.0),
    ("lighting_quality", 1.0),
    ("alpha_transmission", 0.0),
    ("ssro_sample_count", 1.0),
    ("lens_flares_screen_res_div_exponent", 2.0),
    // Shadows that switch with no rebuild.
    ("shadow_particle_shadows", 0.0),
    ("shadow_long_shadows", 0.0),
    ("shadow_grass_shadows", 0.0),
    ("shadow_alpha_shadow_quality", 0.0),
    ("directional_screen_space_shadow_quality", 0.0),
    ("rt_local_shadows", 0.0),
    // Hair, fur, grass, trees.
    ("hair_simulation_quality", 0.0),
    ("fur_display_quality", 0.0),
    ("grass_lod", 0.5),
    ("tree_quality", 1.0),
    // Shading at a coarser rate where the picture allows.
    ("vrs_enabled", 1.0),
];

/// Enter under this frame rate (the median of [`ENTER_SPAN`] seconds).
const ENTER_FPS: f64 = 28.0;
const ENTER_SPAN: usize = 3;
/// Leave when the lowered frame rate holds this for [`EXIT_HOLD`] seconds.
const EXIT_FPS: f64 = 42.0;
const EXIT_HOLD: usize = 15;
/// Held lowered at least this long; doubled when it had to come back
/// within [`RELAPSE`] of leaving, at most [`HOLD_MOST`].
const HOLD_LEAST: u64 = 30;
const HOLD_MOST: u64 = 300;
const RELAPSE: Duration = Duration::from_secs(60);
/// A second with fewer frames is a load or a pause: not counted.
const LEAST_FRAMES: u32 = 4;

struct Lever {
    key: &'static str,
    low: Pick,
    base: Pick,
}

/// Starts the mode if `LARP_HEAVY` asks for it: once, when the settings
/// manager's update is hooked.
pub(super) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    let Some(asked) = std::env::var("LARP_HEAVY").ok().filter(|v| !v.trim().is_empty() && v.trim() != "0") else {
        return;
    };
    STARTED.call_once(|| {
        let list: Vec<(String, f64)> = if asked.trim() == "1" {
            BUNDLE.iter().map(|&(k, v)| (k.to_owned(), v)).collect()
        } else {
            asked
                .split(',')
                .filter_map(|item| {
                    let (k, v) = item.split_once('=')?;
                    Some((k.trim().to_owned(), v.trim().parse().ok()?))
                })
                .collect()
        };
        let mut levers = Vec::new();
        {
            let guard = state();
            let Some(s) = guard.as_ref() else { return };
            for (key, value) in &list {
                let Some(o) = s.opts.iter().find(|o| o.def.key.eq_ignore_ascii_case(key)) else {
                    println!("settings       heavy scenes: no option {key}");
                    continue;
                };
                if !o.def.target.in_block() || o.env.is_some() {
                    println!("settings       heavy scenes: {key} is the layer's own or fixed by the environment: left out");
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
                if o.running == Some(low) {
                    continue;
                }
                levers.push(Lever { key: o.def.key, low: Some(low), base: o.running });
            }
        }
        if levers.is_empty() {
            return;
        }
        let names: Vec<&str> = levers.iter().map(|l| l.key).collect();
        println!(
            "settings       heavy scenes: {} settings lowered under {ENTER_FPS} fps, back at {EXIT_FPS} fps for {EXIT_HOLD} s: {}",
            levers.len(),
            names.join(", ")
        );
        let _ = std::thread::Builder::new().name("larp heavy scenes".into()).spawn(move || run(&levers));
    });
}

/// Hands every lever's low or run value to the title at its next update.
fn set_all(levers: &[Lever], low: bool) {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    for l in levers {
        if let Some(o) = s.opts.iter_mut().find(|o| o.def.key == l.key) {
            o.queued = Some(if low { l.low } else { l.base });
        }
    }
    QUEUED.store(true, std::sync::atomic::Ordering::Release);
}

/// Frames in the next second: their count and mean length (ms).
fn second() -> (u32, f64) {
    let start = Instant::now();
    let (mut last, mut at) = (larp_gpu::frame::current(), start);
    let (mut n, mut sum) = (0u32, 0.0f64);
    while start.elapsed() < Duration::from_secs(1) {
        std::thread::sleep(Duration::from_millis(1));
        let f = larp_gpu::frame::current();
        if f != last {
            let now = Instant::now();
            n += 1;
            sum += (now - at).as_secs_f64() * 1000.0;
            (last, at) = (f, now);
        }
    }
    (n, if n > 0 { sum / f64::from(n) } else { 0.0 })
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

/// What the trigger file holds: Some(true) on, Some(false) off, None auto.
fn trigger(seen: &mut Option<std::time::SystemTime>, held: &mut Option<bool>) {
    static PATH: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    let Some(path) = PATH.get_or_init(|| std::env::var_os("LARP_HEAVY_TRIGGER").map(Into::into)).as_ref() else { return };
    let Some(modified) = std::fs::metadata(path).and_then(|m| m.modified()).ok() else { return };
    let first = seen.is_none();
    if *seen == Some(modified) {
        return;
    }
    *seen = Some(modified);
    if first {
        return;
    }
    let text = std::fs::read_to_string(path).unwrap_or_default().trim().to_ascii_lowercase();
    *held = match text.as_str() {
        "on" => Some(true),
        "off" => Some(false),
        _ => None,
    };
    println!("settings       heavy scenes: trigger file says {text}");
}

fn run(levers: &[Lever]) {
    // The world first.
    std::thread::sleep(Duration::from_secs(45));
    let mut fps: Vec<f64> = Vec::new();
    let mut low = false;
    let mut since = Instant::now();
    let mut left_at: Option<Instant> = None;
    let mut hold = HOLD_LEAST;
    let mut before = 0.0;
    let mut said_after = true;
    let (mut seen, mut held) = (None, None);
    let mut switches = 0u32;
    loop {
        let (n, ms) = second();
        trigger(&mut seen, &mut held);
        let counted = n >= LEAST_FRAMES && !super::menu_open();
        if counted {
            fps.push(1000.0 / ms);
            if fps.len() > 30 {
                fps.remove(0);
            }
        }
        let recent = |k: usize| (fps.len() >= k).then(|| median(&fps[fps.len() - k..]));
        let want = match held {
            Some(h) => h,
            None if !counted => low,
            None if !low => recent(ENTER_SPAN).is_some_and(|f| f < ENTER_FPS),
            None => !(since.elapsed().as_secs() >= hold && recent(EXIT_HOLD).is_some_and(|f| f >= EXIT_FPS)),
        };
        if want != low {
            low = want;
            switches += 1;
            set_all(levers, low);
            before = recent(5.min(fps.len().max(1))).unwrap_or(0.0);
            if low {
                if left_at.is_some_and(|t| t.elapsed() < RELAPSE) {
                    hold = (hold * 2).min(HOLD_MOST);
                } else {
                    hold = HOLD_LEAST;
                }
            } else {
                left_at = Some(Instant::now());
            }
            since = Instant::now();
            said_after = false;
            fps.clear();
            println!(
                "settings       heavy scenes: switch {switches}: {} at {before:.1} fps{}",
                if low { "LOWERED" } else { "back to the run's settings" },
                if low { format!(", held at least {hold} s") } else { String::new() }
            );
        } else if !said_after && since.elapsed() >= Duration::from_secs(12) {
            said_after = true;
            if let Some(after) = recent(8.min(fps.len()).max(1)).filter(|_| !fps.is_empty()) {
                println!(
                    "settings       heavy scenes: switch {switches}: {before:.1} fps before, {after:.1} fps 12 s after ({:+.1})",
                    after - before
                );
            }
        }
    }
}
