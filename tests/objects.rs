//! Imported shapes in the flow, and collisions. Needs a GPU.

use projectile_cfd::config::*;
use projectile_cfd::import::*;
use projectile_cfd::sim::{Ctrl, Sim};
use std::path::Path;
use std::sync::Arc;

fn sample(name: &str) -> Import {
    Import::new(Arc::new(Solid::load(&Path::new("samples").join(name)).unwrap()))
}

fn run_until(sim: &mut Sim, t: f32) -> Ctrl {
    loop {
        sim.step(10);
        let c = sim.read_ctrl();
        assert!(c.time.is_finite() && c.dt > 0.0, "solver blew up: {c:?}");
        if c.time >= t {
            return c;
        }
    }
}

fn close(name: &str, got: f32, want: f32, tol: f32) {
    println!("{name}: got {got:.4}, expected {want:.4} ({:+.2}%)", 100.0 * (got / want - 1.0));
    assert!((got / want - 1.0).abs() < tol, "{name}: got {got}, expected {want}");
}

fn sphere_mesh(r: f64) -> Import {
    let (n, m) = (48, 96);
    let p = |i: usize, j: usize| {
        let (a, b) = (std::f64::consts::PI * i as f64 / n as f64, std::f64::consts::TAU * (j % m) as f64 / m as f64);
        [r * a.cos(), r * a.sin() * b.cos(), r * a.sin() * b.sin()]
    };
    let mut t = Vec::new();
    for i in 0..n {
        for j in 0..m {
            t.push([p(i, j), p(i + 1, j), p(i + 1, j + 1)]);
            t.push([p(i, j), p(i + 1, j + 1), p(i, j + 1)]);
        }
    }
    Import::new(Arc::new(Solid::from_triangles("sphere".into(), t).unwrap()))
}

/// The same ball, once built in and once as a mesh, must feel the same drag.
#[test]
fn imported_projectile_matches_builtin() {
    let base = Config { quality: Quality::Low, ..Config::preset(Scenario::Sphere) };
    let run = |cfg: &Config| {
        let mut sim = Sim::headless(cfg);
        run_until(&mut sim, 6.0 * cfg.calibre() / cfg.speed).drag
    };
    let mut cfg = base.clone();
    cfg.set_body(sphere_mesh(10.0));
    close("calibre", cfg.calibre_mm, 20.0, 1e-3);
    close("imported drag", run(&cfg), run(&base), 0.02);
}

/// Solid cells must be where the rotated shapes say, for both slots.
#[test]
fn rotation_and_placement() {
    let mut cfg = Config { quality: Quality::Low, aoa_deg: 20.0, start: 0.4, ..Config::preset(Scenario::Flight) };
    cfg.set_body(sample("round-post.step")); // 40 x 10 mm, turned along x
    cfg.domain_cal = 14.0; // 140 x 70 x 70 mm
    let mut post = sample("round-post.step");
    post.turn(0, 30.0); // leans towards +z
    cfg.object = Some(post);
    cfg.obj_mm = [56.0, 0.0, 0.0]; // 80% along
    let sim = Sim::headless(&cfg);
    let cells = sim.read_cells();
    let sdf = |x: f32, y: f32, z: f32| cells[sim.index((x / cfg.dx()) as u32, (y / cfg.dx()) as u32, (z / cfg.dx()) as u32)][6];
    let s = cfg.size();
    let mid = 0.5 * s[1];
    let (sin, cos) = 20f32.to_radians().sin_cos();
    for d in [-0.017, 0.017] {
        assert!(sdf(cfg.start_x() + d * cos, mid + d * sin, mid) < 0.0, "projectile end {d}");
        assert!(sdf(cfg.start_x() + d * cos, mid - d * sin, mid) > 0.0, "mirror image {d}");
        let (sin, cos) = 30f32.to_radians().sin_cos();
        assert!(sdf(0.8 * s[0], mid + d * cos, mid + d * sin) < 0.0, "object end {d}");
        assert!(sdf(0.8 * s[0], mid + d * cos, mid - d * sin) > 0.0, "object mirror image {d}");
    }
}

fn collision(change: impl Fn(&mut Config)) -> (Config, Ctrl) {
    // Thin gas, so that the impact dominates.
    let mut cfg = Config {
        quality: Quality::Low, follow: false, forces: false, start: 0.25, amb_kpa: 5.0,
        object: Some(sample("target-plate.step")), obj_mm: [37.3, 0.0, 0.0],
        ..Config::preset(Scenario::Flight)
    };
    change(&mut cfg);
    let mut sim = Sim::headless(&cfg);
    let t = 0.32 * cfg.size()[0] / cfg.speed;
    let c = run_until(&mut sim, t);
    (cfg, c)
}

#[test]
fn impact_conserves_momentum() {
    let (cfg, c) = collision(|c| (c.obj_free, c.obj_mass_g, c.bounce) = (true, 50.0, 0.3));
    let (m, k, v) = (cfg.mass_g, cfg.obj_mass_g, cfg.speed);
    assert_eq!(c.hits, 1);
    close("closing speed", c.hit_speed, v, 0.01);
    close("projectile after impact", c.vx, v * (m - 0.3 * k) / (m + k), 0.03);
    close("object after impact", c.obj_v, v * 1.3 * m / (m + k), 0.03);
}

#[test]
fn fixed_object_stops_projectile_unless_ignored() {
    let (_, c) = collision(|c| c.bounce = 0.0);
    println!("fixed: {} m/s after {} hits", c.vx, c.hits);
    assert!(c.hits == 1 && c.vx.abs() < 1.0 && c.obj_v == 0.0);
    let (cfg, c) = collision(|c| c.collide = false);
    assert!(c.hits == 0 && c.vx == cfg.speed);
}

/// The bore of the muzzle brake is wider than the bullet: gas hits it, the bullet does not.
#[test]
fn muzzle_brake() {
    let mut cfg = Config { object: Some(sample("muzzle-brake.stl")), ..Config::preset(Scenario::Muzzle) };
    cfg.obj_mm = [(cfg.barrel_end - cfg.start) * cfg.size()[0] * 1e3 + 15.0, 0.0, 0.0];
    let mut sim = Sim::headless(&cfg);
    let (mut peak, mut side) = (0f32, 0f32);
    let mut c = sim.read_ctrl();
    while c.time < 1.1e-4 {
        sim.step(20);
        c = sim.read_ctrl();
        peak = peak.max(c.push[0]);
        side = side.max(c.push[1].abs()).max(c.push[2].abs());
    }
    println!("forward pull on the brake: {peak:.0} N, sideways {side:.2} N, hits {}, bullet {:.1} m/s", c.hits, c.vx);
    assert!(peak > 50.0 && side < 0.02 * peak && c.hits == 0 && c.vx > 600.0);
}

/// Turning is always about the workspace axes, and never moves the part or its position.
#[test]
fn axes_stay_fixed_when_the_part_moves() {
    let mut c = Config { quality: Quality::Low, ..Config::preset(Scenario::Flight) };
    c.object = Some(sample("round-post.step")); // 40 mm long, along y in the file
    c.fit_workspace(true);
    c.obj_mm = [c.obj_mm[0] + 5.0, 3.0, -2.0];
    c.grow_workspace();
    let (place, room, start) = (c.obj_mm, c.size(), c.start_x());
    let long = |c: &Config| c.object.as_ref().unwrap().matrix().map(|r| r[1]); // where the post points
    let near = |a: [f32; 3], b: [f32; 3]| (0..3).all(|i| (a[i] - b[i]).abs() < 1e-5);

    let o = c.object.as_mut().unwrap();
    o.turn(0, 90.0);
    assert!(near(long(&c), [0.0, 0.0, 1.0]), "x turn: y goes to z, got {:?}", long(&c));
    // Were the axes carried along by the part, this turn about y would do something else.
    c.object.as_mut().unwrap().turn(1, 90.0);
    assert!(near(long(&c), [1.0, 0.0, 0.0]), "then y turn: z goes to x, got {:?}", long(&c));
    c.object.as_mut().unwrap().turn(2, 90.0);
    assert!(near(long(&c), [0.0, 1.0, 0.0]), "then z turn: x goes to y, got {:?}", long(&c));

    // Many small turns must add up without drift, and nothing else may have changed.
    c.object.as_mut().unwrap().reset_turn();
    for _ in 0..360 {
        c.object.as_mut().unwrap().turn(2, 1.0);
        c.grow_workspace();
        assert_eq!((c.obj_mm, c.size(), c.start_x()), (place, room, start), "position and workspace stay put");
    }
    assert!(near(long(&c), [0.0, 1.0, 0.0]));

    // An off-centre part must turn on the spot in the solver, too.
    let centre = c.object_centre();
    for degrees in [0.0, 35.0, 90.0] {
        c.object.as_mut().unwrap().turn(2, degrees);
        let sim = Sim::headless(&c);
        let cells = sim.read_cells();
        let n = c.dims();
        let (mut sum, mut count) = ([0f64; 3], 0.0);
        for z in 0..n[2] {
            for y in 0..n[1] {
                for x in 0..n[0] {
                    // Only the object: skip the projectile, which ends before it.
                    if x as f32 * c.dx() > c.object_box()[0][0] - c.dx() && cells[sim.index(x, y, z)][6] <= 0.0 {
                        for (s, v) in sum.iter_mut().zip([x, y, z]) {
                            *s += (v as f64 + 0.5) * c.dx() as f64;
                        }
                        count += 1.0;
                    }
                }
            }
        }
        let got = sum.map(|s| (s / count) as f32);
        println!("turned {degrees}: centre {got:?}, expected {centre:?}");
        assert!((0..3).all(|a| (got[a] - centre[a]).abs() < 0.6 * c.dx()));
    }

    // Moving past the edge extends the workspace but keeps the position.
    c.obj_mm[0] += 80.0;
    let want = c.obj_mm;
    c.grow_workspace();
    assert!(c.size()[0] > room[0] && c.obj_mm == want && c.object_box()[1][0] < c.size()[0]);
}

/// Imported parts keep the size in the file, whatever the case, and the workspace holds them.
#[test]
fn workspace_grows_around_true_size_parts() {
    let block = |x: f64, y: f64, z: f64| {
        let v = |i: usize| [if i & 1 > 0 { x } else { 0.0 }, if i & 2 > 0 { y } else { 0.0 }, if i & 4 > 0 { z } else { 0.0 }];
        let quads = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];
        let t = quads.iter().flat_map(|q| [[v(q[0]), v(q[1]), v(q[2])], [v(q[0]), v(q[2]), v(q[3])]]).collect();
        Import::new(Arc::new(Solid::from_triangles("block".into(), t).unwrap()))
    };
    for part in [block(3.0, 5.0, 4.0), sample("muzzle-brake.stl"), sample("target-plate.step"), block(400.0, 30.0, 60.0), block(20.0, 300.0, 100.0)] {
        for s in Scenario::ALL {
            let mut c = Config::preset(s);
            let chamber = |c: &Config| c.start_x() - 0.5 * c.length() - c.to_params([0.5; 3]).barrel[0];
            let (bullet, gas) = ([c.calibre(), c.length()], chamber(&c));
            c.object = Some(part.clone());
            c.fit_workspace(true);
            let (size, room) = (c.object_size(), c.size());
            for a in 0..3 {
                assert!((size[a] * 1e3 / part.solid.size[a] - 1.0).abs() < 1e-3, "true size");
                let (lo, hi) = (c.object_box()[0][a], c.object_box()[1][a]);
                assert!(lo > 0.0 && hi < room[a], "{s:?}: axis {a} from {lo} to {hi} in {}", room[a]);
            }
            assert_eq!(bullet, [c.calibre(), c.length()], "projectile keeps its size");
            assert!(!c.object_near_start(), "{s:?}: starts clear of the projectile");
            if c.has_barrel() {
                assert!((chamber(&c) / gas - 1.0).abs() < 0.01, "gas chamber keeps its size");
            }
            println!("{:?} mm in {s:?}: workspace {:.0} mm, {:.1} cells across", part.solid.size, room[0] * 1e3, c.cells_across());
        }
    }
    // What the solver builds must measure the same as the file.
    let mut c = Config { no_body: true, ..Config::preset(Scenario::Flight) };
    c.object = Some(block(20.0, 300.0, 100.0));
    c.fit_workspace(true);
    let cells = Sim::headless(&c).read_cells();
    let dx = c.dx() as f64;
    let litres = cells.iter().filter(|q| q[6] <= 0.0).count() as f64 * dx.powi(3) * 1e3;
    close("solid volume in the solver (litres)", litres as f32, 0.6, 0.15);
}

/// Every library entry must have an outline that fits its length, and be recognised.
#[test]
fn library_is_consistent() {
    for p in &LIBRARY {
        let mut c = Config::default();
        p.apply(&mut c);
        assert!(p.matches(&c), "{}", p.name);
        assert_eq!(LIBRARY.iter().filter(|q| q.matches(&c)).count(), 1, "{}", p.name);
        let q = c.to_params([0.5; 3]);
        let n = q.body2[1] as usize;
        let half = 0.5 * c.length();
        // Mean density from mass and outline volume catches typing mistakes.
        let mut volume = 0.0;
        for w in q.pts[..n].windows(2) {
            let ([x0, r0, ..], [x1, r1, ..]) = (w[0], w[1]);
            assert!(x1 >= x0 - 1e-6 && x0.abs() <= half * 1.001 && r0 <= 0.5 * c.calibre() * 1.001, "{}", p.name);
            volume += std::f32::consts::PI / 3.0 * (x1 - x0) * (r0 * r0 + r0 * r1 + r1 * r1);
        }
        let density = p.grams * 1e-3 / volume;
        println!("{:32} {density:6.0} kg/m3", p.name);
        assert!((3000.0..12500.0).contains(&density), "{}: {density} kg/m3", p.name);
    }
}

/// Muzzle gas estimates must be plausible, and follow the round when there is a barrel.
#[test]
fn muzzle_gas_follows_the_round() {
    for p in &LIBRARY {
        let usual = [p.usual()];
        let barrels = if p.barrels.is_empty() { &usual[..] } else { p.barrels };
        assert!(barrels.contains(&p.usual()), "{}: the usual barrel must be a choice", p.name);
        let mut last = [0.0, 0.0, f32::MAX];
        for &b in barrels {
            let [mpa, k] = p.muzzle_gas(b);
            println!("{:32} {:4.1} in: {:3.0} m/s {mpa:5.1} MPa ({:6.0} psi), {k:5.0} K", p.name, b[0], b[1], mpa * 145.038);
            assert!((2.0..130.0).contains(&mpa) && (900.0..2100.0).contains(&k), "{}", p.name);
            assert!(b[0] > last[0] && b[1] > last[1] && mpa < last[2], "{}: longer is faster, with less pressure left", p.name);
            last = [b[0], b[1], mpa];

            let mut c = Config::preset(Scenario::Muzzle);
            p.apply(&mut c);
            p.apply_barrel(&mut c, b);
            assert_eq!(p.barrel_in(&c), Some(b), "{}", p.name);
            assert_eq!(LIBRARY.iter().filter(|q| q.matches(&c)).count(), 1, "{}", p.name);
            assert!((c.gas_mpa - mpa).abs() < 0.06 && (c.gas_k - k).abs() < 5.1, "{}", p.name);
        }
        let mut c = Config::preset(Scenario::Fireball);
        p.apply(&mut c);
        assert_eq!((c.gas_mpa, c.gas_k), (1.5, 2500.0), "a fireball keeps its own gas");
    }
}

/// Muzzle pressures measured with M855 while a barrel was cut down (Dater and Wong,
/// "Barrel Length Studies in 5.56mm NATO Weapons").
#[test]
fn muzzle_pressure_matches_measurements() {
    let m855 = LIBRARY.iter().find(|p| p.name.contains("M855")).unwrap();
    for (inches, speed, psi) in [(24.0, 955.0, 4800.0), (14.5, 878.0, 8150.0), (10.5, 795.0, 11500.0), (7.0, 650.0, 17140.0)] {
        let got = m855.muzzle_gas([inches, speed])[0] * 145.038;
        println!("{inches} in: {got:.0} psi, measured {psi:.0}");
        assert!((got / psi - 1.0).abs() < 0.12, "{inches} in: {got} psi against {psi}");
    }
}