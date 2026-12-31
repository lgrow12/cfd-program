//! Shapes made of boxes, for the tests.

pub type V3 = [f64; 3];

/// Surface of the boxes between the grid lines `cuts` for which `solid` says so.
pub fn blocks(cuts: [&[f64]; 3], solid: impl Fn([usize; 3]) -> bool) -> Vec<[V3; 3]> {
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

/// Solid of revolution about x: the outline of its section as [x, radius], anticlockwise
/// with x to the right, closed on itself.
#[allow(dead_code)]
pub fn turned(outline: &[[f64; 2]]) -> Vec<[V3; 3]> {
    let n = 96;
    let at = |p: [f64; 2], i: usize| {
        let a = std::f64::consts::TAU * (i % n) as f64 / n as f64;
        [p[0], p[1] * a.cos(), p[1] * a.sin()]
    };
    let mut tris = Vec::new();
    for (k, &p) in outline.iter().enumerate() {
        let q = outline[(k + 1) % outline.len()];
        for i in 0..n {
            let (a, b, c, d) = (at(p, i), at(q, i), at(q, i + 1), at(p, i + 1));
            tris.extend([[a, b, c], [a, c, d]]);
        }
    }
    tris
}