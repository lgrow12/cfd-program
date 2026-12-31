//! Walls of imported parts must hold gas back, however thin and however they move.

use projectile_cfd::config::*;
use projectile_cfd::import::*;
use projectile_cfd::sim::Sim;
use std::sync::Arc;

const N: u32 = 96;
const INNER: f32 = 20.0; // half the inside width, mm; cells are 1 mm

/// Sealed hollow cube.
fn hollow(wall: f64) -> Import {
    let v = |h: f64, i: usize| [0, 1, 2].map(|a| if i >> a & 1 > 0 { h } else { -h });
    let quads = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];
    let (a, b) = (INNER as f64 + wall, INNER as f64);
    let t = quads
        .iter()
        .flat_map(|q| {
            [[v(a, q[0]), v(a, q[1]), v(a, q[2])], [v(a, q[0]), v(a, q[2]), v(a, q[3])],
             [v(b, q[2]), v(b, q[1]), v(b, q[0])], [v(b, q[3]), v(b, q[2]), v(b, q[0])]]
        })
        .collect();
    Import::new(Arc::new(Solid::from_triangles("box".into(), t).unwrap()))
}

fn config(wall: f64, turned: bool) -> Config {
    let mut o = hollow(wall);
    if turned {
        o.turn(2, 25.0);
        o.turn(0, 20.0);
    }
    Config {
        no_body: true, follow: false, collide: false, radiation: 0.0,
        charge: Charge::Fireball, fireball_cal: 1.5, fireball_at: 0.5, start: 0.5,
        gas_mpa: 30.0, gas_k: 2000.0, calibre_mm: 8.0, domain_cal: 12.0,
        dims_override: Some([N; 3]), obj_mm: [0.0; 3], object: Some(o),
        ..Config::preset(Scenario::Flight)
    }
}

/// Hot gas inside, hot gas outside, all gas inside. `shift` is how far the box has moved, mm.
fn tally(sim: &Sim, cfg: &Config, wall: f64, shift: f32) -> [f64; 3] {
    let cells = sim.read_cells();
    let m = cfg.object.as_ref().unwrap().matrix();
    let mut s = [0f64; 3];
    for z in 0..N {
        for y in 0..N {
            for x in 0..N {
                let c = cells[sim.index(x, y, z)];
                if c[6] <= 0.0 {
                    continue;
                }
                let r = [x as f32 + 0.5 - 48.0 - shift, y as f32 + 0.5 - 48.0, z as f32 + 0.5 - 48.0];
                let inside = (0..3).all(|k| (m[0][k] * r[0] + m[1][k] * r[1] + m[2][k] * r[2]).abs() < INNER + 0.5 * wall as f32);
                s[!inside as usize] += c[5] as f64;
                s[2] += if inside { c[0] as f64 } else { 0.0 };
            }
        }
    }
    s
}

fn fixed(turned: bool) {
    // The two thinnest vanish between the points of the distance field unless it is thickened.
    for wall in [0.05, 0.3, 0.8, 1.5, 4.0] {
        let cfg = config(wall, turned);
        let mut sim = Sim::headless(&cfg);
        let a = tally(&sim, &cfg, wall, 0.0);
        while sim.read_ctrl().time < 1.2e-4 {
            sim.step(20);
        }
        let b = tally(&sim, &cfg, wall, 0.0);
        let (out, kept) = (b[1] / a[0], b[2] / a[2]);
        println!("fixed, turned {turned}, wall {wall} mm: {:.4}% outside, {:.3}% of the gas kept, repairs {}", 100.0 * out, 100.0 * kept, sim.read_ctrl().repairs);
        assert!(out < 1e-6 && (kept - 1.0).abs() < 1e-3);
    }
}

#[test]
fn fixed_box_holds_gas() {
    fixed(false);
}

#[test]
fn turned_box_holds_gas() {
    fixed(true);
}

/// A blast wave shoves a light box of still air along. The walls sweep over many cells and
/// must keep the hot gas out and the air in.
fn moving(turned: bool, wall: f64) {
    let mut cfg = config(wall, turned);
    cfg = Config {
        charge: Charge::HalfSpace, gas_mpa: 15.0, obj_free: true, obj_mass_g: 20.0,
        domain_cal: 24.0, dims_override: Some([2 * N, 80, 80]), obj_mm: [31.0, 0.0, 0.0],
        ..cfg
    };
    let mut sim = Sim::headless(&cfg);
    let m = cfg.object.as_ref().unwrap().matrix();
    // Hot gas and all gas inside the box, now.
    let tally = |sim: &Sim, at: f32| {
        let cells = sim.read_cells();
        let (mut hot, mut all) = (0f64, 0f64);
        for z in 0..80 {
            for y in 0..80 {
                for x in 0..2 * N {
                    let c = cells[sim.index(x, y, z)];
                    let r = [x as f32 + 0.5 - at, y as f32 - 39.5, z as f32 - 39.5];
                    let inside = (0..3).all(|k| (m[0][k] * r[0] + m[1][k] * r[1] + m[2][k] * r[2]).abs() < INNER);
                    if inside && c[6] > 0.0 {
                        (hot, all) = (hot + c[5] as f64, all + c[0] as f64);
                    }
                }
            }
        }
        [hot, all]
    };
    let start = sim.read_ctrl().obj_x * 1e3;
    let before = tally(&sim, start);
    let mut c = sim.read_ctrl();
    while c.obj_x * 1e3 - start < 11.0 && c.time < 1e-3 {
        sim.step(20);
        c = sim.read_ctrl();
    }
    // The state belongs to the position before the last move.
    let now = (c.obj_x - c.obj_v * c.dt) * 1e3;
    let after = tally(&sim, now);
    println!(
        "moving, turned {turned}, wall {wall} mm: moved {:.1} mm, now {:.0} m/s, hot gas inside {:.4}% of the air, air kept {:.2}%, repairs {}",
        now - start, c.obj_v, 100.0 * after[0] / before[1], 100.0 * after[1] / before[1], c.repairs
    );
    assert!(now - start > 10.0, "the box must move for this to mean anything");
    assert!(after[0] < 1e-3 * before[1] && (after[1] / before[1] - 1.0).abs() < 0.05);
}

#[test]
fn moving_box_holds_gas() {
    moving(false, 0.3);
}

#[test]
fn moving_turned_box_holds_gas() {
    moving(true, 1.5);
}