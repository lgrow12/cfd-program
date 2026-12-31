//! Writes the sample parts in `samples/`. Run with: cargo run --release --example make_samples

use std::f64::consts::TAU;
use truck_modeling::*;
use truck_stepio::out::*;

type P = [f64; 3];

/// Tube along x from `x0` to `x1`.
fn tube(out: &mut Vec<[P; 3]>, x0: f64, x1: f64, inner: f64, outer: f64) {
    let n = 96;
    let p = |x: f64, r: f64, i: usize| {
        let a = TAU * (i % n) as f64 / n as f64;
        [x, r * a.cos(), r * a.sin()]
    };
    let mut quad = |a: P, b: P, c: P, d: P| out.extend([[a, b, c], [a, c, d]]);
    for i in 0..n {
        let j = i + 1;
        quad(p(x0, outer, i), p(x0, outer, j), p(x1, outer, j), p(x1, outer, i));
        quad(p(x0, inner, j), p(x0, inner, i), p(x1, inner, i), p(x1, inner, j));
        quad(p(x1, inner, i), p(x1, outer, i), p(x1, outer, j), p(x1, inner, j));
        quad(p(x0, outer, i), p(x0, inner, i), p(x0, inner, j), p(x0, outer, j));
    }
}

fn block(out: &mut Vec<[P; 3]>, lo: P, hi: P) {
    let v = |i: usize| [[lo, hi][i & 1][0], [lo, hi][i >> 1 & 1][1], [lo, hi][i >> 2 & 1][2]];
    for q in [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]] {
        out.extend([[v(q[0]), v(q[1]), v(q[2])], [v(q[0]), v(q[2]), v(q[3])]]);
    }
}

fn write_stl(path: &str, tris: &[[P; 3]]) {
    let mut b = vec![0u8; 80];
    b.extend((tris.len() as u32).to_le_bytes());
    for t in tris {
        b.extend([0u8; 12]);
        t.iter().flatten().for_each(|v| b.extend((*v as f32).to_le_bytes()));
        b.extend([0u8; 2]);
    }
    std::fs::write(path, b).unwrap();
}

fn write_step(path: &str, solid: &Solid) {
    let compressed = solid.compress();
    let design = StepDesign::from_model(StepModel::from(&compressed));
    std::fs::write(path, StepDisplay::new(StepHeaderDescriptor::default(), design).to_string()).unwrap();
}

fn main() {
    std::fs::create_dir_all("samples").unwrap();

    // Two-baffle muzzle brake for a 7.62 mm barrel: overlapping bodies, 30 x 24 x 24 mm.
    let mut brake = Vec::new();
    tube(&mut brake, 9.0, 13.5, 4.8, 12.0);
    tube(&mut brake, 25.5, 30.0, 4.8, 12.0);
    block(&mut brake, [0.0, 8.0, -4.0], [28.0, 11.0, 4.0]);
    block(&mut brake, [0.0, -11.0, -4.0], [28.0, -8.0, 4.0]);
    write_stl("samples/muzzle-brake.stl", &brake);

    let plate = |x: f64, y: f64, z: f64| {
        let v = builder::vertex(Point3::new(0.0, 0.0, 0.0));
        let e = builder::tsweep(&v, Vector3::new(x, 0.0, 0.0));
        let f = builder::tsweep(&e, Vector3::new(0.0, y, 0.0));
        builder::tsweep(&f, Vector3::new(0.0, 0.0, z))
    };
    write_step("samples/target-plate.step", &plate(6.0, 26.0, 26.0));

    // Upright post, 10 mm across and 40 mm tall: curved STEP surfaces.
    let v = builder::vertex(Point3::new(5.0, 0.0, 0.0));
    let circle = builder::rsweep(&v, Point3::origin(), Vector3::unit_y(), Rad(TAU), 4);
    let disk = builder::try_attach_plane(&[circle]).unwrap();
    write_step("samples/round-post.step", &builder::tsweep(&disk, Vector3::new(0.0, 40.0, 0.0)));
}
