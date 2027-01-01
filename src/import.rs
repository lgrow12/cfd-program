//! Reads STL and STEP files and turns them into a signed distance field, which is
//! what the solver and the 3D view use to know where a solid is.

use std::path::Path;
use std::sync::Arc;

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Voxels along the longest side of the distance field, without padding, and the most in
/// all. Slender parts get the full number along their length, blocky ones fewer.
const RESOLUTION: f64 = 480.0;
const MOST_VOXELS: f64 = 24e6;
/// The same for the rough field that finds the way far from the surface.
const COARSE: f64 = 100.0;
const PAD: usize = 4;

/// A closed shape in millimetres, centred on its bounding box.
pub struct Solid {
    pub name: String,
    pub triangles: usize,
    /// Bounding box size in the file's own axes, mm.
    pub size: [f32; 3],
    /// Distance-field grid; values are in voxels, negative inside.
    pub dims: [u32; 3],
    pub voxel: f32,
    pub sdf: Vec<f32>,
    pub warning: Option<String>,
    points: Vec<[f32; 3]>,
    volume: f32,
    /// Width in mm of the narrowest gaps or channels, if it has any.
    pub narrowest: Option<f32>,
}

impl Solid {
    /// Read a file. Can take a few seconds, so call it off the GUI thread.
    pub fn load(path: &Path) -> Result<Solid, String> {
        let name = path.file_name().map_or("shape".into(), |n| n.to_string_lossy().into_owned());
        let ext = path.extension().map_or(String::new(), |e| e.to_string_lossy().to_lowercase());
        let data = std::fs::read(path).map_err(|e| format!("Could not open {name}: {e}"))?;
        let (tris, note) = match ext.as_str() {
            "stl" => (parse_stl(&data)?, None),
            // The CAD kernel can panic on files it does not understand.
            "step" | "stp" => std::panic::catch_unwind(|| parse_step(&String::from_utf8_lossy(&data)))
                .unwrap_or_else(|_| Err("this STEP file uses geometry that could not be read. Export it as STL instead".into()))?,
            _ => return Err(format!("{name}: only .stl, .step and .stp files can be opened")),
        };
        let mut s = Self::from_triangles(name, tris)?;
        if let Some(n) = note {
            s.warning = Some(s.warning.map_or(n.clone(), |w| format!("{n} {w}")));
        }
        Ok(s)
    }

    pub fn from_triangles(name: String, mut tris: Vec<[V3; 3]>) -> Result<Solid, String> {
        tris.retain(|t| t.iter().flatten().all(|v| v.is_finite()));
        if tris.is_empty() {
            return Err(format!("{name}: no surfaces found in the file"));
        }
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for p in tris.iter().flatten() {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let size = sub(hi, lo);
        let longest = size.iter().cloned().fold(0.0, f64::max);
        if longest <= 0.0 || size.iter().any(|s| *s < 1e-6 * longest) {
            return Err(format!("{name}: the shape is flat, not a solid"));
        }
        let mid: V3 = std::array::from_fn(|a| 0.5 * (lo[a] + hi[a]));
        tris.iter_mut().flatten().for_each(|p| *p = sub(*p, mid));

        let h = (longest / RESOLUTION).max((size.iter().product::<f64>() / MOST_VOXELS).cbrt());
        let lattice = Lattice::around(size, h);
        let dims = lattice.n;
        let Field { mut sdf, open, thin, gaps } = distance_field(&tris, size, &lattice);
        // Estimated before thin walls are thickened.
        let volume: f64 = sdf.iter().map(|d| (0.5 - *d as f64).clamp(0.0, 1.0)).sum();
        thicken(&mut sdf, dims, &thin);
        if sdf.iter().all(|d| *d > 0.0) {
            return Err(format!("{name}: the surface does not enclose a volume"));
        }
        let mut points: Vec<[f32; 3]> = tris.iter().flatten().map(|p| p.map(|v| v as f32)).collect();
        points.sort_unstable_by_key(|p| p.map(f32::to_bits));
        points.dedup();
        Ok(Solid {
            name,
            triangles: tris.len(),
            size: size.map(|v| v as f32),
            dims: dims.map(|n| n as u32),
            voxel: h as f32,
            sdf,
            warning: (open > 0.01).then(|| "The surface has holes, so parts of the solid may be guessed.".into()),
            points,
            volume: (volume * h.powi(3)) as f32,
            narrowest: narrowest(gaps).map(|w| w * h as f32),
        })
    }

    /// Enclosed volume in mm³, estimated from the distance field.
    pub fn volume(&self) -> f32 {
        self.volume
    }
}

/// A solid together with how it has been turned.
#[derive(Clone)]
pub struct Import {
    pub solid: Arc<Solid>,
    /// Degrees turned about each workspace axis so far, for display.
    turns: [f32; 3],
    /// Rows of the rotation from file axes to workspace axes, now and as first loaded.
    rows: [[f64; 3]; 3],
    home: [[f64; 3]; 3],
    /// Rotated bounding box in mm: size, and centre relative to the part's own centre.
    pub size: [f32; 3],
    pub centre: [f32; 3],
}

const UPRIGHT: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

impl PartialEq for Import {
    fn eq(&self, o: &Self) -> bool {
        Arc::ptr_eq(&self.solid, &o.solid) && self.rows == o.rows
    }
}

impl std::fmt::Debug for Import {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Import({} {:?})", self.solid.name, self.turns)
    }
}

impl Import {
    pub fn new(solid: Arc<Solid>) -> Self {
        let size = solid.size;
        let mut s = Self { solid, turns: [0.0; 3], rows: UPRIGHT, home: UPRIGHT, size, centre: [0.0; 3] };
        s.update();
        s
    }
    /// Turn the longest side along the direction of flight and call that the start position.
    pub fn align_longest(&mut self) {
        let s = self.solid.size;
        self.rows = UPRIGHT;
        if s[1] > s[0] && s[1] >= s[2] {
            self.turn(2, -90.0);
        } else if s[2] > s[0] {
            self.turn(1, 90.0);
        }
        self.home = self.rows;
        self.reset_turn();
    }
    /// Line the part up with the direction of flight: the longest side, or, when the two
    /// longest are alike as for a plate or a short round part, the side that differs.
    pub fn align_with_flight(&mut self) {
        let s = self.solid.size;
        let mut order = [0, 1, 2];
        order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
        let alike = |a: usize, b: usize| (s[a] - s[b]).abs() < 0.05 * s[a].max(s[b]);
        let axis = if !alike(order[0], order[1]) {
            order[0]
        } else if !alike(order[1], order[2]) {
            order[2]
        } else {
            0 // a cube or ball: as in the file
        };
        self.rows = UPRIGHT;
        match axis {
            1 => self.turn(2, -90.0),
            2 => self.turn(1, 90.0),
            _ => {}
        }
        self.home = self.rows;
        self.reset_turn();
    }
    /// Turn end for end and call that the start position.
    pub fn flip_home(&mut self) {
        self.turn(1, 180.0);
        self.home = self.rows;
        self.reset_turn();
    }
    /// Distance in mm from the surface (negative inside) at a place in mm from the part's
    /// centre, along the workspace axes.
    pub fn distance(&self, p: [f32; 3]) -> f32 {
        let s = &self.solid;
        let q: [f32; 3] = std::array::from_fn(|a| {
            let file: f64 = (0..3).map(|k| self.rows[k][a] * p[k] as f64).sum();
            file as f32 / s.voxel + 0.5 * s.dims[a] as f32 - 0.5
        });
        if (0..3).any(|a| q[a] < 0.0 || q[a] > (s.dims[a] - 1) as f32) {
            return 3.0 * s.voxel; // beyond the field, so outside
        }
        let low: [usize; 3] = std::array::from_fn(|a| (q[a] as usize).min(s.dims[a] as usize - 2));
        let mut sum = 0.0;
        for m in 0..8 {
            let (mut i, mut stride, mut w) = (0, 1, 1.0);
            for a in 0..3 {
                let up = m >> a & 1;
                let f = q[a] - low[a] as f32;
                i += (low[a] + up) * stride;
                stride *= s.dims[a] as usize;
                w *= if up == 1 { f } else { 1.0 - f };
            }
            sum += w * s.sdf[i];
        }
        sum * s.voxel
    }
    pub fn turns(&self) -> [f32; 3] {
        self.turns
    }
    /// Turn about a workspace axis (0 = x, 1 = y, 2 = z). These axes never move with the part.
    pub fn turn(&mut self, axis: usize, degrees: f32) {
        self.turns[axis] += degrees;
        let (s, c) = (degrees as f64).to_radians().sin_cos();
        let (b, d) = ((axis + 1) % 3, (axis + 2) % 3);
        let (p, q) = (self.rows[b], self.rows[d]);
        for k in 0..3 {
            self.rows[b][k] = c * p[k] - s * q[k];
            self.rows[d][k] = s * p[k] + c * q[k];
        }
        // Keep the rows square to each other after many small turns, and quarter turns exact.
        let unit = |v: V3| {
            let l = dot(v, v).sqrt();
            v.map(|x| if (x / l).abs() < 1e-9 { 0.0 } else { x / l })
        };
        let x = unit(self.rows[0]);
        let along = dot(self.rows[1], x);
        let y = unit(std::array::from_fn(|k| self.rows[1][k] - along * x[k]));
        let z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
        self.rows = [x, y, z];
        self.update();
    }
    pub fn reset_turn(&mut self) {
        self.rows = self.home;
        self.turns = [0.0; 3];
        self.update();
    }
    pub fn matrix(&self) -> [[f32; 3]; 3] {
        self.rows.map(|r| r.map(|v| v as f32))
    }
    fn update(&mut self) {
        let m = self.matrix();
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in &self.solid.points {
            for a in 0..3 {
                let v = m[a][0] * p[0] + m[a][1] * p[1] + m[a][2] * p[2];
                lo[a] = lo[a].min(v);
                hi[a] = hi[a].max(v);
            }
        }
        self.size = std::array::from_fn(|a| hi[a] - lo[a]);
        self.centre = std::array::from_fn(|a| 0.5 * (hi[a] + lo[a]));
    }
}
// ---------------------------------------------------------------- file formats

fn parse_stl(data: &[u8]) -> Result<Vec<[V3; 3]>, String> {
    // Binary files may also start with "solid", so trust the length instead.
    if data.len() >= 84 {
        let n = u32::from_le_bytes(data[80..84].try_into().unwrap()) as usize;
        if n > 0 && n.checked_mul(50).is_some_and(|b| b + 84 <= data.len()) && !(data.starts_with(b"solid") && b_ascii(data)) {
            let f = |o: usize| f32::from_le_bytes(data[o..o + 4].try_into().unwrap()) as f64;
            return Ok((0..n)
                .map(|i| std::array::from_fn(|v| std::array::from_fn(|a| f(84 + i * 50 + 12 + v * 12 + a * 4))))
                .collect());
        }
    }
    let text = String::from_utf8_lossy(data);
    let mut points: Vec<V3> = Vec::new();
    let mut words = text.split_ascii_whitespace();
    while let Some(w) = words.next() {
        if w.eq_ignore_ascii_case("vertex") {
            let mut n = || words.next().and_then(|v| v.parse::<f64>().ok()).ok_or("the STL file is damaged");
            points.push([n()?, n()?, n()?]);
        }
    }
    if points.is_empty() || points.len() % 3 != 0 {
        return Err("the STL file is damaged or empty".into());
    }
    Ok(points.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
}

fn b_ascii(data: &[u8]) -> bool {
    data.iter().take(1000).all(|b| b.is_ascii_graphic() || b.is_ascii_whitespace())
}

/// Millimetres per length unit of a STEP file.
fn step_unit(text: &str) -> f64 {
    let t: String = text.chars().filter(|c| !c.is_whitespace()).collect::<String>().to_uppercase();
    if t.contains("CONVERSION_BASED_UNIT('INCH'") || t.contains("CONVERSION_BASED_UNIT('IN'") {
        25.4
    } else if t.contains("CONVERSION_BASED_UNIT('FOOT'") || t.contains("CONVERSION_BASED_UNIT('FT'") {
        304.8
    } else if t.contains("SI_UNIT(.MILLI.,.METRE.)") {
        1.0
    } else if t.contains("SI_UNIT(.CENTI.,.METRE.)") {
        10.0
    } else if t.contains("SI_UNIT(.MICRO.,.METRE.)") {
        1e-3
    } else if t.contains("SI_UNIT($,.METRE.)") {
        1000.0
    } else {
        1.0
    }
}

fn parse_step(text: &str) -> Result<(Vec<[V3; 3]>, Option<String>), String> {
    use truck_meshalgo::prelude::*;
    use truck_stepio::r#in::{convert::*, healing, *};

    let mut table = Table::from_step(text).ok_or("the STEP file is damaged or not a STEP file")?;
    healing::repair_axis2_placements_3d(&mut table);
    if text.to_uppercase().contains("CONVERSION_BASED_UNIT('DEGREE'") {
        let cones: Vec<_> = table.conical_surface.iter().map(|(id, c)| (*id, c.semi_angle)).collect();
        for (id, angle) in cones {
            let _ = healing::convert_conical_surface_angle_from_degrees(&mut table, id, angle);
        }
    }
    let unit = step_unit(text);
    let mut tris = Vec::new();
    let mut missing = 0usize;

    macro_rules! mesh_shell {
        ($shell:expr, $matrix:expr) => {{
            let shell = $shell;
            let rough = shell.robust_triangulation(0.05 / unit).to_polygon().bounding_box().diameter();
            let fine = shell.robust_triangulation((rough * 5e-4).max(1e-5));
            missing += fine.faces.iter().filter(|f| f.surface.is_none()).count();
            let poly = fine.to_polygon();
            let p = poly.positions();
            for t in poly.faces().triangle_iter() {
                tris.push(t.map(|v| {
                    let q: Point3 = $matrix.transform_point(p[v.pos]);
                    [q.x * unit, q.y * unit, q.z * unit]
                }));
            }
        }};
    }

    // Prefer the product structure: it places the parts of an assembly.
    if let Ok(assy) = table.step_assy() {
        let placed = assy.map(
            |n| truck_assembly::assy::NodeEntity { shape: n.shape.clone(), attrs: () },
            |e| truck_assembly::assy::EdgeEntity {
                matrix: Matrix4::try_from(&e.matrix).unwrap_or_else(|_| Matrix4::identity()),
                attrs: (),
            },
        );
        for path in placed.top_nodes().flat_map(|top| placed.paths_iter(top.index())) {
            let matrix: Matrix4 = path.matrix();
            for shape in path.terminal_node().shape() {
                let shells = match shape {
                    ProductShape::Solid(s) => &s.boundaries,
                    ProductShape::Shells(s) => s,
                    _ => continue,
                };
                for shell in shells {
                    mesh_shell!(shell, matrix);
                }
            }
        }
    }
    if tris.is_empty() {
        let mut found = false;
        for shell in table.shell.values() {
            found = true;
            match table.to_compressed_shell(shell) {
                Ok(s) => mesh_shell!(&s, Matrix4::identity()),
                Err(_) => missing += 1,
            }
        }
        if !found {
            return Err("the STEP file contains no solid shapes".into());
        }
    }
    let note = (missing > 0).then(|| format!("{missing} surfaces could not be read. If it looks wrong, export the part as STL."));
    Ok((tris, note))
}

// ---------------------------------------------------------------- distance field

fn point_triangle(p: V3, t: &[V3; 3]) -> f64 {
    // Squared distance, after Ericson, "Real-Time Collision Detection".
    let (ab, ac, ap) = (sub(t[1], t[0]), sub(t[2], t[0]), sub(p, t[0]));
    let at = |v: f64, w: f64| {
        let q: V3 = std::array::from_fn(|i| ap[i] - ab[i] * v - ac[i] * w);
        dot(q, q)
    };
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return at(0.0, 0.0);
    }
    let bp = sub(p, t[1]);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return at(1.0, 0.0);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return at(d1 / (d1 - d3), 0.0);
    }
    let cp = sub(p, t[2]);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return at(0.0, 1.0);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return at(0.0, d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return at(1.0 - w, w);
    }
    let s = 1.0 / (va + vb + vc);
    at(vb * s, vc * s)
}

/// Least wall thickness the field can hold, in voxels. Interpolation reaches at most about
/// 0.6 above the true depth, so half of this leaves no gaps.
const THIN: f64 = 1.5;

/// Walls that slip between the points of the field would vanish. `thin` lists points beside
/// such walls with how far the surface there has to move out, in voxels.
fn thicken(sdf: &mut [f32], n: [usize; 3], thin: &[(usize, f32)]) {
    if thin.is_empty() {
        return;
    }
    let mut grow = vec![0f32; sdf.len()];
    for &(c, g) in thin {
        let p = [c % n[0], c / n[0] % n[1], c / (n[0] * n[1])];
        let r: [_; 3] = std::array::from_fn(|a| p[a].saturating_sub(1)..=(p[a] + 1).min(n[a] - 1));
        for k in r[2].clone() {
            for j in r[1].clone() {
                for i in r[0].clone() {
                    let q = &mut grow[i + n[0] * (j + n[1] * k)];
                    *q = q.max(g);
                }
            }
        }
    }
    sdf.iter_mut().zip(grow).for_each(|(d, g)| *d -= g);
}

/// What the field needs to know about the shape besides the distances.
struct Field {
    sdf: Vec<f32>,
    /// Share of test lines that met an open surface.
    open: f64,
    /// Points next to walls too thin to hold a point of the field, and the growth they need.
    thin: Vec<(usize, f32)>,
    /// Width in voxels of every gap between facing walls that a test line crossed.
    gaps: Vec<f32>,
}

/// Points of a field: count along each axis and spacing, centred on the origin.
#[derive(Clone, Copy)]
struct Lattice {
    n: [usize; 3],
    h: f64,
}

impl Lattice {
    fn around(size: V3, h: f64) -> Self {
        Self { n: std::array::from_fn(|a| (size[a] / h).ceil() as usize + 2 * PAD), h }
    }
    fn total(&self) -> usize {
        self.n.iter().product()
    }
    fn stride(&self) -> [usize; 3] {
        [1, self.n[0], self.n[0] * self.n[1]]
    }
    fn origin(&self, a: usize) -> f64 {
        (0.5 - 0.5 * self.n[a] as f64) * self.h
    }
    fn at(&self, i: usize, j: usize, k: usize) -> V3 {
        [self.origin(0) + i as f64 * self.h, self.origin(1) + j as f64 * self.h, self.origin(2) + k as f64 * self.h]
    }
}

/// Run `work(first z layer, slab of a, slab of b)` over slabs of whole layers, in parallel.
fn slabs<A: Send, B: Send>(l: &Lattice, a: &mut [A], b: &mut [B], work: impl Fn(usize, &mut [A], &mut [B]) + Sync) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(l.n[2]);
    let layers = l.n[2].div_ceil(threads);
    let len = layers * l.stride()[2];
    std::thread::scope(|s| {
        for (i, (a, b)) in a.chunks_mut(len).zip(b.chunks_mut(len)).enumerate() {
            let work = &work;
            s.spawn(move || work(i * layers, a, b));
        }
    });
}

/// Exact squared distances next to the surface, with the triangle each belongs to.
fn near_surface(tris: &[[V3; 3]], l: &Lattice) -> (Vec<f32>, Vec<u32>) {
    // Large slanted triangles have huge bounding boxes: cut them up first.
    let mut pieces: Vec<([V3; 3], u32)> = Vec::new();
    let mut todo: Vec<([V3; 3], u32)> = tris.iter().enumerate().map(|(i, t)| (*t, i as u32)).collect();
    while let Some((t, id)) = todo.pop() {
        let extent: V3 = std::array::from_fn(|a| t[0][a].max(t[1][a]).max(t[2][a]) - t[0][a].min(t[1][a]).min(t[2][a]));
        let wide = extent.iter().filter(|e| **e > 12.0 * l.h).count();
        if wide < 2 {
            pieces.push((t, id));
            continue;
        }
        // Halve the longest edge.
        let side = |k: usize| { let e = sub(t[(k + 1) % 3], t[k]); dot(e, e) };
        let k = (0..3).max_by(|&p, &q| side(p).total_cmp(&side(q))).unwrap();
        let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
        let m: V3 = std::array::from_fn(|i| 0.5 * (a[i] + b[i]));
        todo.extend([([a, m, c], id), ([m, b, c], id)]);
    }
    let (mut dist, mut near) = (vec![f32::MAX; l.total()], vec![u32::MAX; l.total()]);
    let [_, sy, sz] = l.stride();
    slabs(l, &mut dist, &mut near, |first, dist, near| {
        let layers = dist.len() / sz;
        for (t, id) in &pieces {
            let r: [(usize, usize); 3] = std::array::from_fn(|a| {
                let lo = t[0][a].min(t[1][a]).min(t[2][a]);
                let hi = t[0][a].max(t[1][a]).max(t[2][a]);
                let g = |v: f64| (v - l.origin(a)) / l.h;
                ((g(lo) - 1.0).floor().max(0.0) as usize, ((g(hi) + 1.0).ceil() as usize).min(l.n[a] - 1))
            });
            for k in r[2].0.max(first)..=r[2].1.min(first + layers - 1) {
                for j in r[1].0..=r[1].1 {
                    for i in r[0].0..=r[0].1 {
                        let c = i + sy * j + sz * (k - first);
                        let d = point_triangle(l.at(i, j, k), t) as f32;
                        if d < dist[c] {
                            (dist[c], near[c]) = (d, *id);
                        }
                    }
                }
            }
        }
    });
    (dist, near)
}

/// Carry distances outwards by passing on the nearest triangle, sweeping in 8 directions.
fn sweep(tris: &[[V3; 3]], l: &Lattice, dist: &mut [f32], near: &mut [u32]) {
    let (n, stride) = (l.n, l.stride());
    for _ in 0..2 {
        for dir in 0..8 {
            let order = |a: usize, i: usize| if dir >> a & 1 == 0 { i } else { n[a] - 1 - i };
            for kk in 0..n[2] {
                for jj in 0..n[1] {
                    for ii in 0..n[0] {
                        let ijk = [order(0, ii), order(1, jj), order(2, kk)];
                        let c = ijk[0] + stride[1] * ijk[1] + stride[2] * ijk[2];
                        for a in 0..3 {
                            let back = if dir >> a & 1 == 0 { ijk[a] > 0 } else { ijk[a] + 1 < n[a] };
                            if !back {
                                continue;
                            }
                            let o = if dir >> a & 1 == 0 { c - stride[a] } else { c + stride[a] };
                            if near[o] != u32::MAX && near[o] != near[c] {
                                let d = point_triangle(l.at(ijk[0], ijk[1], ijk[2]), &tris[near[o] as usize]) as f32;
                                if d < dist[c] {
                                    (dist[c], near[c]) = (d, near[o]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Signed distance in voxels.
fn distance_field(tris: &[[V3; 3]], size: V3, fine: &Lattice) -> Field {
    // Away from the surface, the nearest triangles of a coarse field are the candidates.
    let coarse = Lattice::around(size, size.iter().cloned().fold(0.0, f64::max) / COARSE);
    let (mut far, mut far_near) = near_surface(tris, &coarse);
    sweep(tris, &coarse, &mut far, &mut far_near);

    let (mut dist, mut near) = near_surface(tris, fine);
    let sz = fine.stride()[2];
    slabs(fine, &mut dist, &mut near, |first, dist, near| {
        for (c, (d, id)) in dist.iter_mut().zip(near.iter_mut()).enumerate() {
            let p = fine.at(c % fine.n[0], c % sz / fine.n[0], first + c / sz);
            let low: [usize; 3] = std::array::from_fn(|a| (((p[a] - coarse.origin(a)) / coarse.h).max(0.0) as usize).min(coarse.n[a] - 2));
            let mut tried = [*id; 9];
            for m in 0..8 {
                let q: [usize; 3] = std::array::from_fn(|a| low[a] + (m >> a & 1));
                let t = far_near[q[0] + coarse.stride()[1] * q[1] + coarse.stride()[2] * q[2]];
                if t == u32::MAX || tried.contains(&t) {
                    continue;
                }
                tried[m + 1] = t;
                *d = d.min(point_triangle(p, &tris[t as usize]) as f32);
            }
        }
    });

    // Inside or outside: count surface crossings along lines in each axis and let the three
    // axes vote. Lines with unmatched crossings (holes in the mesh) do not vote.
    let mut sides: Vec<Side> = Vec::new();
    std::thread::scope(|s| {
        let jobs = [0, 1, 2].map(|a| s.spawn(move || cross(tris, fine, a)));
        sides.extend(jobs.into_iter().map(|j| j.join().expect("counting crossings")));
    });
    let [v0, v1, v2] = [0, 1, 2].map(|a| &sides[a].votes);
    for (c, d) in dist.iter_mut().enumerate() {
        *d = (*d as f64).sqrt() as f32 / fine.h as f32 * if v0[c] + v1[c] + v2[c] > 0 { -1.0 } else { 1.0 };
    }
    let (bad, used) = sides.iter().fold((0, 0), |s, v| (s.0 + v.bad, s.1 + v.used));
    let mut out = Field { sdf: dist, open: bad as f64 / used.max(1) as f64, thin: Vec::new(), gaps: Vec::new() };
    for s in sides {
        out.thin.extend(s.thin);
        out.gaps.extend(s.gaps);
    }
    out
}

/// What the test lines along one axis found.
struct Side {
    votes: Vec<i8>,
    bad: usize,
    used: usize,
    thin: Vec<(usize, f32)>,
    gaps: Vec<f32>,
}

fn cross(tris: &[[V3; 3]], l: &Lattice, a: usize) -> Side {
    let (n, h, stride) = (l.n, l.h, l.stride());
    let (b, c) = ((a + 1) % 3, (a + 2) % 3);
    let mut out = Side { votes: vec![-1; l.total()], bad: 0, used: 0, thin: Vec::new(), gaps: Vec::new() };
    // Every crossing: line, position, direction and unit normal pointing along +a.
    let mut met: Vec<(u32, f64, i32, [f32; 3])> = Vec::new();
    // A tiny irrational offset keeps lines off edges and vertices.
    let (eb, ec) = (h * 1.234_567e-4, h * 1.732_051e-4);
    for t in tris {
        let area = (t[1][b] - t[0][b]) * (t[2][c] - t[0][c]) - (t[2][b] - t[0][b]) * (t[1][c] - t[0][c]);
        if area == 0.0 {
            continue;
        }
        let (e1, e2) = (sub(t[1], t[0]), sub(t[2], t[0]));
        let normal: V3 = std::array::from_fn(|k| {
            let (p, q) = ((k + 1) % 3, (k + 2) % 3);
            e1[p] * e2[q] - e1[q] * e2[p]
        });
        // Unit normal, turned to point along +a.
        let len = dot(normal, normal).sqrt() * normal[a].signum();
        let normal = normal.map(|v| (v / len) as f32);
        let first = |lo: f64, x: usize| ((lo - l.origin(x)) / h - 1.0).floor().max(0.0) as usize;
        let last = |hi: f64, x: usize| (((hi - l.origin(x)) / h + 1.0).ceil().max(0.0) as usize).min(n[x] - 1);
        let (lo, hi) = t.iter().fold((f64::MAX, f64::MIN), |s, p| (s.0.min(p[c]), s.1.max(p[c])));
        for ic in first(lo, c)..=last(hi, c) {
            let pc = l.origin(c) + ic as f64 * h + ec;
            // The stretch of this row that the triangle covers.
            let (mut from, mut to) = (f64::MAX, f64::MIN);
            for k in 0..3 {
                let (p, q) = (t[k], t[(k + 1) % 3]);
                if (p[c] <= pc) != (q[c] <= pc) {
                    let x = p[b] + (q[b] - p[b]) * (pc - p[c]) / (q[c] - p[c]);
                    (from, to) = (from.min(x), to.max(x));
                }
            }
            if from > to {
                continue;
            }
            for ib in first(from, b)..=last(to, b) {
                let pb = l.origin(b) + ib as f64 * h + eb;
                let e = |p: V3, q: V3| (q[b] - p[b]) * (pc - p[c]) - (pb - p[b]) * (q[c] - p[c]);
                let w = [e(t[1], t[2]) / area, e(t[2], t[0]) / area, e(t[0], t[1]) / area];
                if w.iter().any(|v| *v < 0.0) {
                    continue;
                }
                let x = w[0] * t[0][a] + w[1] * t[1][a] + w[2] * t[2][a];
                met.push(((ib + n[b] * ic) as u32, x, if area > 0.0 { 1 } else { -1 }, normal));
            }
        }
    }
    met.sort_unstable_by(|p, q| p.0.cmp(&q.0).then(p.1.total_cmp(&q.1)));
    let point = |x: f64| ((x - l.origin(a)) / h).ceil().max(0.0) as usize;
    for line in met.chunk_by(|p, q| p.0 == q.0) {
        let id = line[0].0 as usize;
        let cell = |i: usize| i * stride[a] + id % n[b] * stride[b] + id / n[b] * stride[c];
        out.used += 1;
        let odd = line.len() % 2 == 1;
        if odd {
            out.bad += 1;
            (0..n[a]).for_each(|i| out.votes[cell(i)] = 0);
        }
        // Overlapping bodies have an even count but a winding number of two.
        let closed = line.iter().map(|m| m.2).sum::<i32>() == 0;
        let mut wind = 0;
        for (k, w) in line.windows(2).enumerate() {
            let ((_, x0, s, m0), (_, x1, _, m1)) = (w[0], w[1]);
            wind += s;
            let inside = k % 2 == 0 && (!closed || wind != 0) || closed && wind != 0;
            if inside && !odd {
                (point(x0)..point(x1).min(n[a])).for_each(|i| out.votes[cell(i)] = 1);
            }
            // Where a line grazes an edge or a curve the two surfaces are not parallel.
            let thick = (x1 - x0) / h * 0.5 * (m0[a] + m1[a]) as f64;
            let along: f32 = (0..3).map(|i| m0[i] * m1[i]).sum();
            if inside && thick < THIN && along > 0.5 {
                for i in point(x0).saturating_sub(1)..=point(x1).min(n[a] - 1) {
                    out.thin.push((cell(i), (0.5 * (THIN - thick)) as f32));
                }
            }
            if !inside && !odd && along > 0.95 && thick > 1e-3 {
                out.gaps.push(thick as f32);
            }
        }
    }
    out
}

/// Width of the narrowest gaps that matter: those covering at least twice their width
/// squared, so that a sliver where two surfaces meet does not count.
fn narrowest(mut gaps: Vec<f32>) -> Option<f32> {
    gaps.sort_unstable_by(f32::total_cmp);
    gaps.iter().enumerate().find(|(i, w)| (i + 1) as f32 >= 2.0 * **w * **w).map(|(_, w)| *w)
}
