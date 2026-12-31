//! Narrow passages in imported parts must stay open and carry the right amount of gas.

use projectile_cfd::config::*;
use projectile_cfd::import::*;
use projectile_cfd::sim::Sim;
use std::sync::Arc;

type V3 = [f64; 3];

/// Surface of the boxes between the grid lines `cuts` for which `solid` says so.
fn blocks(cuts: [&[f64]; 3], solid: impl Fn([usize; 3]) -> bool) -> Vec<[V3; 3]> {
    let n = cuts.map(|c| c.len() - 1);
    let filled = |c: [isize; 3]| (0..3).all(|a| c[a] >= 0 && c[a] < n[a] as isize) && solid(c.map(|v| v as usize));
    let mut tris = Vec::new();
    for i in 0..n[0] as isize {
        for j in 0..n[1] as isize {
            for k in 0..n[2] as isize {
                let c = [i, j, k];
                if !filled(c) {
                    continue;
                }
                for a in 0..3 {
                    let (b, d) = ((a + 1) % 3, (a + 2) % 3);
                    for side in [0, 1] {
                        let mut next = c;
                        next[a] += 2 * side - 1;
                        if filled(next) {
                            continue;
                        }
                        let at = |u: isize, v: isize| {
                            let mut p = [0.0; 3];
                            p[a] = cuts[a][(c[a] + side) as usize];
                            p[b] = cuts[b][(c[b] + u) as usize];
                            p[d] = cuts[d][(c[d] + v) as usize];
                            p
                        };
                        let q = [at(0, 0), at(1, 0), at(1, 1), at(0, 1)];
                        if side == 1 {
                            tris.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
                        } else {
                            tris.extend([[q[0], q[2], q[1]], [q[0], q[3], q[2]]]);
                        }
                    }
                }
            }
        }
    }
    tris
}

/// A 110 x 110 x 20 mm plate with `count` slots, `width` wide with `wall` between them.
fn slotted(width: f64, wall: f64, count: usize) -> Solid {
    let mut y = vec![-55.0];
    let first = 0.3 - 0.5 * (count as f64 * width + (count - 1) as f64 * wall);
    for i in 0..count {
        let lo = first + i as f64 * (width + wall);
        y.extend([lo, lo + width]);
    }
    y.push(55.0);
    let tris = blocks([&[-10.0, 10.0], &y, &[-55.0, -20.0, 20.0, 55.0]], |c| !(c[1] % 2 == 1 && c[2] == 1));
    Solid::from_triangles("slots".into(), tris).unwrap()
}

/// Mass that has passed a slotted plate with high pressure on one side, per mm2 of slot,
/// against what choked flow would carry.
fn flow(solid: Solid, area_mm2: f64, cells: u32) -> f64 {
    let cfg = Config {
        no_body: true, follow: false, collide: false, radiation: 0.0,
        charge: Charge::HalfSpace, start: 0.5, gas_mpa: 2.0, gas_k: 1500.0, gas_covolume: 0.0,
        calibre_mm: 8.0, domain_cal: 12.0, dims_override: Some([cells, cells, cells]),
        obj_mm: [0.0; 3], object: Some(Import::new(Arc::new(solid))),
        ..Config::preset(Scenario::Flight)
    };
    let mut sim = Sim::headless(&cfg);
    let dx = 96.0 / cells as f64;
    // All gas beyond the middle of the plate.
    let beyond = |sim: &Sim| {
        let s = sim.read_cells();
        let mut m = 0f64;
        for z in 0..cells {
            for y in 0..cells {
                for x in cells / 2..cells {
                    let c = s[sim.index(x, y, z)];
                    m += if c[6] > 0.0 { c[0] as f64 } else { 0.0 };
                }
            }
        }
        m * (dx * 1e-3).powi(3)
    };
    let run = |sim: &mut Sim, t: f32| while sim.read_ctrl().time < t { sim.step(10) };
    run(&mut sim, 4e-5);
    let (t0, m0) = (sim.read_ctrl().time, beyond(&sim));
    run(&mut sim, 7e-5);
    let (t1, m1) = (sim.read_ctrl().time, beyond(&sim));
    let g = cfg.gas_gamma as f64;
    let rt = (cfg.gas_r() * cfg.gas_k) as f64;
    let choked = cfg.gas_mpa as f64 * 1e6 * (g / rt).sqrt() * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    (m1 - m0) / (t1 - t0) as f64 / (area_mm2 * 1e-6) / choked
}

/// Slots between thin walls. With a coarse distance field these walls were thickened into
/// the slots, and only 18% of the gas got through, whatever the grid.
#[test]
fn slots_between_thin_walls_stay_open() {
    let got = [(1.5, 0.6, 5), (4.0, 1.0, 1)].map(|(width, wall, count)| {
        let s = slotted(width, wall, count);
        let narrow = s.narrowest.expect("it has slots");
        println!("{width} mm slots measured as {narrow:.2} mm");
        assert!((narrow as f64 / width - 1.0).abs() < 0.05);
        let f = flow(s, width * 40.0 * count as f64, 96);
        println!("{count} slot(s) of {width} mm, walls {wall} mm, 1 mm cells: {:.0}% of choked flow", 100.0 * f);
        f
    });
    assert!(got.iter().all(|f| (0.55..1.05).contains(f)));
    assert!((got[0] / got[1] - 1.0).abs() < 0.3, "narrow slots carry about as much per area as a wide one");
}

/// A long part with fine channels: what each grid setting makes of them.
#[test]
fn long_parts_get_finer_cells() {
    // 150 mm long, 38 mm across, with 1.5 mm channels between 0.8 mm walls.
    let mut y = vec![-19.0];
    for i in 0..5 {
        y.extend([-5.35 + 2.3 * i as f64, -3.85 + 2.3 * i as f64]);
    }
    y.push(19.0);
    let start = std::time::Instant::now();
    let tris = blocks([&[-75.0, 75.0], &y, &[-19.0, -10.0, 10.0, 19.0]], |c| !(c[1] % 2 == 1 && c[2] == 1));
    let solid = Arc::new(Solid::from_triangles("long".into(), tris).unwrap());
    println!("field {:?} at {:.2} mm in {:.1} s", solid.dims, solid.voxel, start.elapsed().as_secs_f32());
    let mut last = 0.0;
    for quality in Quality::ALL {
        let mut c = Config { quality, object: Some(Import::new(solid.clone())), ..Config::preset(Scenario::Muzzle) };
        c.fit_workspace(true);
        let (dims, cells) = (c.dims(), c.cells_in_gap(quality).unwrap());
        // The old workspace was always twice as long as high.
        let old = 1.5e-3 * quality.dims()[0] as f32 / c.size()[0];
        println!("{:8} {dims:?}: {:.2} mm cells, {cells:.1} across the channels, {old:.1} in a workspace of the old shape", quality.name(), c.dx() * 1e3);
        assert!(cells > 1.25 * old && cells > last);
        assert!(dims.iter().product::<u32>() as f32 <= 1.1 * quality.dims().iter().product::<u32>() as f32);
        last = cells;
    }
    assert!(last > 3.0, "the finest grid resolves them");
}

/// The biggest grid must either run or be replaced by a smaller one, not crash.
#[test]
fn biggest_grid_runs_or_steps_down() {
    let mut c = Config::preset(Scenario::Muzzle);
    let mut sim = Sim::headless(&c);
    for q in [Quality::Extreme, Quality::Maximum, Quality::Low] {
        c.quality = q;
        sim.reset(&c, [0.5; 3]);
        sim.step(1);
        sim.read_ctrl();
        let start = std::time::Instant::now();
        sim.step(4);
        let got = sim.read_ctrl();
        println!("{q:?} -> {:?}: {:.0} MB, {:.0} ms per step", sim.cfg.quality, sim.memory_mb(), start.elapsed().as_secs_f32() * 250.0);
        assert!(got.steps == 5 && got.time.is_finite() && got.dt > 0.0);
        if q == Quality::Low {
            assert_eq!(sim.cfg.quality, q);
        }
    }
}