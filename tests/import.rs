//! Checks STL and STEP reading against shapes of known size and volume.

use projectile_cfd::import::*;
use std::path::Path;
use std::sync::Arc;

fn load(name: &str) -> Solid {
    let t = std::time::Instant::now();
    let s = Solid::load(Path::new(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    println!("{name}: {} triangles, {:?} mm, {:.1} mm3, {:?}, {:.2} s", s.triangles, s.size, s.volume(), s.warning, t.elapsed().as_secs_f32());
    s
}

fn close(got: f32, want: f32, tol: f32) {
    assert!((got / want - 1.0).abs() < tol, "got {got}, expected {want}");
}

#[test]
fn step_box() {
    let s = load("samples/target-plate.step");
    close(s.size[0], 6.0, 1e-3);
    close(s.size[1], 26.0, 1e-3);
    close(s.volume(), 6.0 * 26.0 * 26.0, 0.01);
    assert!(s.warning.is_none());
}

#[test]
fn step_cylinder() {
    let s = load("samples/round-post.step");
    close(s.size[1], 40.0, 1e-3);
    close(s.volume(), std::f32::consts::PI * 25.0 * 40.0, 0.01);
    assert!(s.warning.is_none());
}

/// Overlapping bodies must merge, not cancel out.
#[test]
fn stl_overlapping_bodies() {
    let s = load("samples/muzzle-brake.stl");
    let at = |x: f32, y: f32, z: f32| {
        let p = [x - 15.0, y, z];
        let i: [usize; 3] = std::array::from_fn(|a| (p[a] / s.voxel + 0.5 * s.dims[a] as f32) as usize);
        s.sdf[i[0] + s.dims[0] as usize * (i[1] + s.dims[1] as usize * i[2])]
    };
    assert!(at(11.0, 9.5, 0.0) < 0.0, "inside both the baffle and the bar");
    assert!(at(11.0, 0.0, 7.0) < 0.0, "inside the baffle");
    assert!(at(11.0, 0.0, 0.0) > 0.0, "the bore is open");
    assert!(at(20.0, 0.0, 9.0) > 0.0, "the side port is open");
    close(at(20.0, 0.0, 0.0) * s.voxel, 7.2, 0.03);
}

#[test]
fn rotation_turns_the_longest_side_forward() {
    let mut i = Import::new(Arc::new(load("samples/round-post.step")));
    i.align_longest();
    close(i.size[0], 40.0, 1e-3);
    close(i.size[1], 10.0, 0.01);
}

#[test]
fn bad_files_give_messages() {
    let dir = std::env::temp_dir();
    for (name, text) in [("cfd-bad.stl", "solid nothing"), ("cfd-bad.step", "not a step file"), ("cfd-bad.obj", "")] {
        let p = dir.join(name);
        std::fs::write(&p, text).unwrap();
        println!("{}", Solid::load(&p).err().expect("must fail"));
        std::fs::remove_file(&p).unwrap();
    }
}