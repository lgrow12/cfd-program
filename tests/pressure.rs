//! Barrel pressure and sound, against published measurements and common sense. Needs a GPU.

mod common;

use common::{blocks, turned};
use projectile_cfd::config::*;
use projectile_cfd::import::*;
use projectile_cfd::sim::*;
use projectile_cfd::sound::decibels;
use std::sync::Arc;

fn load(c: &mut Config, part: Import) -> bool {
    c.object = Some(part);
    c.collide = false;
    let screwed_on = c.orient_object();
    if !screwed_on {
        c.fit_workspace(true);
    }
    screwed_on
}

fn run(cfg: &Config, t: f32) -> Sim {
    let mut sim = Sim::headless(cfg);
    while sim.read_trace().time < t {
        sim.step(100);
    }
    assert_eq!(sim.trace.len() as u32, sim.read_ctrl().steps, "every step is there");
    assert!(sim.trace.windows(2).all(|w| w[1].time > w[0].time));
    sim
}

fn shot(round: &str, inches: f32, quality: Quality) -> Config {
    let p = LIBRARY.iter().find(|p| p.name.contains(round)).unwrap();
    let mut c = Config { quality, sound_room: true, ..Config::preset(Scenario::Muzzle) };
    p.apply(&mut c);
    p.apply_barrel(&mut c, *p.barrels.iter().find(|b| b[0] == inches).unwrap());
    c.fit_workspace(false);
    c
}

/// Square can with an open bore: 2 mm walls and five chambers. With `socket` a 15 mm deep
/// square opening for a 5/8 in thread at the rear. `along` is the axis it lies on in the
/// file, `backwards` puts the rear at the far end.
fn can(socket: bool, along: usize, backwards: bool) -> Import {
    let first = if socket { 15.0 } else { 2.0 };
    let mut x = vec![0.0, first];
    for i in 1..=5 {
        x.extend([first + 20.0 * i as f64, first + 20.0 * i as f64 + 2.0]);
    }
    let y = [-20.0, -18.0, -7.7, -5.0, 5.0, 7.7, 18.0, 20.0];
    let mut tris = blocks([&x, &y, &y], |[i, j, k]| {
        let bore = j == 3 && k == 3;
        let hole = socket && i == 0 && (2..=4).contains(&j) && (2..=4).contains(&k);
        let inside = (1..=5).contains(&j) && (1..=5).contains(&k);
        !(bore || hole || i % 2 == 1 && inside)
    });
    for p in tris.iter_mut().flatten() {
        if backwards {
            *p = [-p[0], -p[1], p[2]]; // half a turn, not a mirror image
        }
        p.rotate_right(along);
    }
    Import::new(Arc::new(Solid::from_triangles("can".into(), tris).unwrap()))
}
fn level(round: &str, inches: f32, published: f32) {
    let c = shot(round, inches, Quality::Medium);
    let h = run(&c, 4.5e-4).hear(1).expect("a blast");
    let db = decibels(h.pulse.peak);
    println!("{round}, {inches} in, one metre to the side: {db:.1} dB, published about {published}; picked up at {:.0} mm as {:.0} kPa", h.pickup.near * 1e3, h.here.peak * 1e-3);
    assert!(h.here.complete && !h.too_close && !h.in_gas && (h.pickup.far - 1.0).abs() < 1e-3);
    assert!((db - published).abs() < 4.0);
}

#[test]
fn sound_of_5_56() {
    level("M855", 14.5, 163.5);
}

#[test]
fn sound_of_7_62_nato() {
    level("M80", 22.0, 165.7);
}

/// A can must hold gas around the muzzle and make the shot quieter.
#[test]
fn a_can_holds_gas_and_muffles_the_blast() {
    let mut c = shot("M80", 16.0, Quality::Medium);
    assert!(!load(&mut c, can(false, 0, false)));
    c.fit_onto_muzzle();
    let gap = c.object_box()[0][0] - c.barrel_end * c.size()[0];
    assert!((-1.6..-0.4).contains(&(gap / c.dx())), "rear plate over the end of the barrel: {gap} m");
    let source = c.blast_source().unwrap()[0];
    assert!((source - c.object_box()[1][0]).abs() < 1e-6, "the blast leaves from the front of the can");
    let t = 9e-4;
    let with = run(&c, t);
    let mut bare = with.twin(&c.bare()).unwrap();
    while bare.read_trace().time < t {
        bare.step(100);
    }
    let mean = |s: &Sim, f: fn(&Trace) -> f32| {
        let v: Vec<f32> = s.trace.iter().filter(|x| x.time > 0.6 * t).map(f).collect();
        v.iter().sum::<f32>() / v.len() as f32 * 1e-6
    };
    let muzzle = [&with, &bare].map(|s| mean(s, |x| x.muzzle));
    let breech = [&with, &bare].map(|s| mean(s, |x| x.breech));
    println!("around the muzzle: {:.2} MPa with the can, {:.2} bare; at the breech {:.2} and {:.2}", muzzle[0], muzzle[1], breech[0], breech[1]);
    let side = [&with, &bare].map(|s| s.hear(1).expect("a blast"));
    println!("one metre to the side: {:.1} dB with the can, {:.1} bare; {side:?}", decibels(side[0].pulse.peak), decibels(side[1].pulse.peak));
    assert!(muzzle[0] > 3.0 * muzzle[1]);
    assert!(breech[0] > 0.98 * breech[1]);
    assert!(decibels(side[0].pulse.peak) < decibels(side[1].pulse.peak) - 5.0);
}

/// The gas column behind the workspace must not leak out through the closed breech end.
#[test]
fn nothing_leaks_behind_the_breech() {
    let c = Config { quality: Quality::Low, ..Config::preset(Scenario::Muzzle) };
    assert!(c.column().is_some());
    let mut sim = Sim::headless(&c);
    while sim.read_ctrl().time < 3e-5 {
        sim.step(20);
    }
    let n = c.dims();
    let cells = sim.read_cells();
    // The first two layers lie behind the barrel; the blast has not got there yet.
    for x in 0..2 {
        for y in 0..n[1] {
            for z in 0..n[2] {
                let q = cells[sim.index(x, y, z)];
                assert!(q[5] == 0.0 && (q[0] / c.amb_rho() - 1.0).abs() < 1e-3, "gas behind the breech at {x} {y} {z}: {q:?}");
            }
        }
    }
}

/// Picking up the blast near the muzzle must be flagged, and moving the microphone out must
/// make it quieter.
#[test]
fn microphones_know_their_limits() {
    let mut c = shot("M80", 22.0, Quality::Low);
    c.mics = [Some([0.0, 0.0, -1000.0]), Some([0.0, 0.0, -4000.0]), Some([100.0, 0.0, 0.0]), None];
    let s = run(&c, 4.5e-4);
    let db: Vec<f32> = (0..2).map(|m| decibels(s.hear(m).unwrap().pulse.peak)).collect();
    println!("1 m {:.1} dB, 4 m {:.1} dB", db[0], db[1]);
    assert!((12.0..18.0).contains(&(db[0] - db[1])), "a little more than 12 dB for four times the distance");
    assert!(s.hear(2).unwrap().in_gas && s.hear(3).is_none());
    c.sound_room = false;
    c.fit_workspace(false);
    assert!(c.pickup(0).unwrap().near < SOUND_CALIBRES * c.calibre());
    let tight = run(&c, 1.5e-4);
    assert!(tight.hear(0).unwrap().too_close);
    // A flight case has no blast to listen to.
    assert!(Config::preset(Scenario::Flight).pickup(0).is_none());
}

/// However a part lies in its file, it must end up lengthwise with its thread on the barrel.
#[test]
fn parts_are_turned_and_screwed_on() {
    for along in 0..3 {
        for backwards in [false, true] {
            let mut c = Config { quality: Quality::Low, ..Config::preset(Scenario::Muzzle) };
            assert!(load(&mut c, can(true, along, backwards)), "axis {along}, backwards {backwards}");
            let size = c.object_size();
            assert!(size[0] > 2.0 * size[1] && size[0] > 2.0 * size[2], "lengthwise: {size:?}");
            let (rear, front) = (c.socket(false), c.socket(true));
            assert!(rear.1 && !front.1 && (rear.0 - 15.0).abs() < 1.1, "{rear:?} {front:?}");
            let over = (c.barrel_end * c.size()[0] - c.object_box()[0][0]) * 1e3;
            assert!((over - 15.0 - c.dx() * 1e3).abs() < 1.1, "goes over the end of the barrel by {over} mm");
            // Reset must keep it this way round.
            let turned = c.object.as_ref().unwrap().matrix();
            c.object.as_mut().unwrap().turn(2, 90.0);
            c.object.as_mut().unwrap().reset_turn();
            assert_eq!(c.object.as_ref().unwrap().matrix(), turned);
        }
    }
    // 1/2-28 is too small to fill this opening, 3/4-24 does not go in.
    let mut c = Config::preset(Scenario::Muzzle);
    load(&mut c, can(true, 0, false));
    for t in [HALF_28, THREE_QUARTERS_24] {
        c.thread = Some(t);
        assert!(!c.socket(false).1, "{}", t.name);
    }
}

/// A plate faces the flow, and without a barrel nothing is screwed on.
#[test]
fn plates_face_the_flow() {
    let plate = blocks([&[0.0, 30.0], &[0.0, 30.0], &[0.0, 4.0]], |_| true);
    let mut c = Config::preset(Scenario::Flight);
    assert!(!load(&mut c, Import::new(Arc::new(Solid::from_triangles("plate".into(), plate).unwrap()))));
    let s = c.object_size().map(|v| (v * 1e3).round());
    assert_eq!(s, [4.0, 30.0, 30.0]);
}

/// The end of the barrel must have the thread's size, with the shoulder behind it.
#[test]
fn barrel_end_has_the_threads_size() {
    for p in &LIBRARY {
        assert!(!p.threads.is_empty(), "{}", p.name);
        let mut c = Config::preset(Scenario::Muzzle);
        p.apply(&mut c);
        assert_eq!(c.thread, Some(p.threads[0]));
        let t = p.threads[0];
        let mut sim = Sim::headless(&c);
        let (cells, n, dx) = (sim.read_cells(), c.dims(), c.dx());
        let muzzle = c.barrel_end * c.size()[0];
        // Farthest solid cell from the axis, 5 mm and 20 mm behind the muzzle.
        let radius = |back: f32| {
            let x = ((muzzle - back) / dx) as u32;
            let mut r = 0f32;
            for y in 0..n[1] {
                for z in 0..n[2] {
                    let d = ((y as f32 + 0.5 - 0.5 * n[1] as f32).hypot(z as f32 + 0.5 - 0.5 * n[2] as f32)) * dx;
                    if cells[(x + n[0] * (y + n[1] * z)) as usize][6] <= 0.0 {
                        r = r.max(d);
                    }
                }
            }
            r * 1e3
        };
        let (end, behind) = (radius(5e-3), radius(20e-3));
        println!("{:32} {:11} end {:.1} mm across, true {:.1}; behind it {:.1}", p.name, t.name, 2.0 * end, t.major, 2.0 * behind);
        assert!((end - c.thread_radius(dx) * 1e3).abs() < 1.1 * dx * 1e3 && 2.0 * end < 1.25 * t.major, "{}", p.name);
        assert!(behind > end + 1.0);
        // Its thin wall must hold the gas: run until the bullet's base is just inside the muzzle.
        while sim.read_ctrl().px - 0.5 * c.length() < muzzle - 4e-3 {
            sim.step(5);
        }
        let mut hot = [0f64; 2];
        for (i, q) in sim.read_cells().iter().enumerate() {
            let i = i as u32;
            let (x, y, z) = (i % n[0], i / n[0] % n[1], i / (n[0] * n[1]));
            let r = ((y as f32 + 0.5 - 0.5 * n[1] as f32).hypot(z as f32 + 0.5 - 0.5 * n[2] as f32)) * dx;
            if q[6] > 0.0 && (x as f32 + 0.5) * dx < muzzle - 1e-3 {
                hot[(r > 0.5 * c.calibre()) as usize] += q[5] as f64;
            }
        }
        println!("    hot gas through the wall: {:.4}%", 100.0 * hot[1] / hot[0]);
        assert!(hot[1] < 1e-6 * hot[0], "{}", p.name);
    }
}

/// A round can with a round socket, drawn at the root, the crest or a little wider than the
/// thread, must let no gas out at the back once it is screwed on.
#[test]
fn screwed_on_parts_seal() {
    for (round, socket) in [("M80", 7.3), ("M80", 7.94), ("M80", 8.2), ("M855", 6.35), ("9 mm NATO", 6.35)] {
        // One long chamber: socket at the rear, 10 mm hole at the front.
        let outline = [[0.0, socket], [0.0, 19.0], [90.0, 19.0], [90.0, 5.0], [86.0, 5.0], [86.0, 16.5], [16.0, 16.5], [16.0, socket]];
        let mut c = Config { quality: Quality::Medium, ..Config::preset(Scenario::Muzzle) };
        LIBRARY.iter().find(|p| p.name.contains(round)).unwrap().apply(&mut c);
        let part = Solid::from_triangles("can".into(), turned(&outline)).unwrap();
        assert!(load(&mut c, Import::new(Arc::new(part))), "{round}, socket radius {socket}: {:?} {:?}", c.socket(false), c.socket(true));
        let mut sim = Sim::headless(&c);
        while sim.read_ctrl().time < 1.2e-4 {
            sim.step(20);
        }
        let (n, dx) = (c.dims(), c.dx());
        let rear = c.object_box()[0][0];
        let mut hot = [0f64; 2];
        for (i, q) in sim.read_cells().iter().enumerate() {
            let i = i as u32;
            let (x, y, z) = (i % n[0], i / n[0] % n[1], i / (n[0] * n[1]));
            let r = ((y as f32 + 0.5 - 0.5 * n[1] as f32).hypot(z as f32 + 0.5 - 0.5 * n[2] as f32)) * dx;
            if q[6] > 0.0 {
                hot[((x as f32 + 0.5) * dx < rear && r > 0.6 * c.calibre()) as usize] += q[5] as f64;
            }
        }
        println!("{round}, socket radius {socket}: goes on {:.1} mm, {:.4}% of the hot gas out at the back", c.socket(false).0, 100.0 * hot[1] / hot[0]);
        assert!(hot[1] < 1e-4 * hot[0]);
    }
}