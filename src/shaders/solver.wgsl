// 3D compressible flow, finite volume, MUSCL + HLLC, SSP-RK2 in time.
// Solids are immersed: cells inside a solid hold a mirror image of the gas
// outside ("ghost" state), so one flux routine serves the whole grid.

struct Cell {
    a: vec4<f32>, // rho, rho*u, rho*v, rho*w
    b: vec4<f32>, // total energy, rho*Y (hot-gas mass fraction), signed distance, shock sensor
};

struct Ctrl {
    max_wave: atomic<u32>,
    fx: atomic<i32>, fy: atomic<i32>, fz: atomic<i32>,
    max_t: atomic<u32>, min_t: atomic<u32>, max_p: atomic<u32>,
    repairs: atomic<u32>,
    time: f32, dt: f32, px: f32, vx: f32,
    pending: u32, shift: u32, steps: u32, pad0: u32,
    drag: f32, lift: f32, side: f32, pad1: f32,
    probe_t: f32, probe_p: f32, probe_v: f32, probe_y: f32,
    // Imported object: gas force, contact with the projectile, motion
    ox: atomic<i32>, oy: atomic<i32>, oz: atomic<i32>, contact: atomic<i32>,
    obj_x: f32, obj_v: f32, hits: u32, hit_speed: f32,
    contact_n: atomic<i32>, push_x: f32, push_y: f32, push_z: f32,
    // The last 256 steps, two entries each: time, pressure at the breech, pressure at
    // microphones 0 and 1; then microphones 2 and 3, flags, and pressure around the muzzle.
    trace: array<vec4<f32>, 512>,
    // The rest of the barrel, behind the piece in the workspace: rho, rho*u, total energy.
    column: array<vec4<f32>, 256>,
};

@group(0) @binding(1) var<storage, read> src: array<Cell>;
@group(0) @binding(2) var<storage, read> base: array<Cell>;
@group(0) @binding(3) var<storage, read_write> dst: array<Cell>;
@group(0) @binding(4) var<storage, read_write> C: Ctrl;
@group(0) @binding(5) var tex0: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var tex1: texture_storage_3d<rgba16float, write>;

var<private> g_shift: i32;

const FORCE_SCALE: f32 = 512.0;
const OBJ_FORCE_SCALE: f32 = 64.0; // objects have many more faces; avoids integer overflow
/// Pressure that forces are counted in. The sums are whole numbers of 32 bits, which gas at
/// far more than a thousand times the surrounding pressure would overflow.
fn force_unit() -> f32 { return max(P.amb.y, select(0.0, 1e-3 * P.gas.y, P.charge.x > 0.5)); }
const PR: f32 = 0.72;
const SIGMA: f32 = 5.670374e-8;

/// Do two cells hold the very same gas?
fn alike(p: Cell, q: Cell) -> bool { return all(p.a == q.a) && all(p.b.xy == q.b.xy); }

struct Prim { rho: f32, p: f32, y: f32, u: vec3<f32> };

fn idx(c: vec3<i32>) -> u32 {
    return u32(c.x) + P.dims.x * (u32(c.y) + P.dims.y * u32(c.z));
}
fn centre(c: vec3<i32>) -> vec3<f32> { return (vec3<f32>(c) + 0.5) * P.grid.x; }

// ---------------------------------------------------------------- gas properties
// Each gas has its own R and heat capacity. The hot gas also has a covolume, the space
// its molecules take up: p (1 - rho Y b) = rho R T (Noble-Abel).
fn gas_r(y: f32) -> f32 { return mix(P.amb.z, P.gas.z, clamp(y, 0.0, 1.0)); }
fn gas_cv(y: f32) -> f32 {
    return mix(P.amb.z / (P.grid.z - 1.0), P.gas.z / (P.charge.w - 1.0), clamp(y, 0.0, 1.0));
}
fn free_share(rho: f32, y: f32) -> f32 { return max(1.0 - rho * y * P.follow.w, 0.2); }
/// Internal energy per volume for unit pressure.
fn e_per_p(rho: f32, y: f32) -> f32 { return free_share(rho, y) * gas_cv(y) / gas_r(y); }
fn temperature(w: Prim) -> f32 { return w.p * free_share(w.rho, w.y) / (w.rho * gas_r(w.y)); }
fn sound2(w: Prim) -> f32 {
    return (1.0 + gas_r(w.y) / gas_cv(w.y)) * w.p / (w.rho * free_share(w.rho, w.y));
}
fn energy(w: Prim) -> f32 { return w.p * e_per_p(w.rho, w.y) + 0.5 * w.rho * dot(w.u, w.u); }

fn to_prim(c: Cell) -> Prim {
    var w: Prim;
    w.rho = max(c.a.x, 1e-6 * P.amb.x);
    w.u = c.a.yzw / w.rho;
    w.y = clamp(c.b.y / w.rho, 0.0, 1.0);
    w.p = max((c.b.x - 0.5 * w.rho * dot(w.u, w.u)) / e_per_p(w.rho, w.y), 1e-4 * P.amb.y);
    return w;
}
fn to_cell(w: Prim, sdf: f32, sensor: f32) -> Cell {
    var c: Cell;
    c.a = vec4<f32>(w.rho, w.rho * w.u);
    c.b = vec4<f32>(energy(w), w.rho * w.y, sdf, sensor);
    return c;
}
fn ambient_sound() -> f32 { return sqrt(P.grid.z * P.amb.y / P.amb.x); }
fn ambient() -> Prim { return Prim(P.amb.x, P.amb.y, 0.0, vec3<f32>(0.0)); }

// Outer boundary: zero gradient (gas leaves freely) or a reflecting ground.
fn fetch(ci: vec3<i32>) -> Cell {
    var c = ci;
    c.x += g_shift;
    if (g_shift > 0 && c.x >= i32(P.dims.x)) { return to_cell(ambient(), 1e9, 0.0); }
    let flip = c.y < 0 && (P.dims.w & 1u) != 0u;
    if (flip) { c.y = -1 - c.y; }
    c = clamp(c, vec3<i32>(0), vec3<i32>(P.dims.xyz) - 1);
    var s = src[idx(c)];
    if (flip) { s.a.z = -s.a.z; }
    return s;
}

// ---------------------------------------------------------------- initial state

@compute @workgroup_size(8, 8, 4)
fn init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid >= P.dims.xyz)) { return; }
    g_bx = C.px; g_barrel = 0.0; g_ox = C.obj_x;
    let c = vec3<i32>(gid);
    let x = centre(c);
    let r = length(x.yz - P.body.xy);
    var w = ambient();
    let kind = i32(P.charge.x);
    var hot = false;
    if (kind == 1) { hot = x.x > P.barrel.x && x.x < C.px && r < P.barrel.z; }
    if (kind == 2) { hot = length(x - vec3<f32>(P.charge.y, P.body.xy)) < P.charge.z; }
    if (kind == 3) { hot = x.x < P.charge.y; }
    if (hot) { w = Prim(P.gas.x, P.gas.y, 1.0, vec3<f32>(0.0)); }
    let d = solid(x);
    if (kind == 1 && hot && d < 0.0) { w = Prim(P.gas.x, P.gas.y, 1.0, vec3<f32>(C.vx, 0.0, 0.0)); }
    // Gas already in the barrel moves with the projectile, linearly from the breech.
    if (kind == 1 && hot && d >= 0.0) {
        let base_x = C.px - 0.5 * P.body2.w;
        w.u.x = C.vx * clamp((x.x - P.barrel.x + P.column.z) / max(base_x - P.barrel.x + P.column.z, P.grid.x), 0.0, 1.0);
    }
    dst[idx(c)] = to_cell(w, d, 0.0);
}

// ---------------------------------------------------------------- ghost cells

fn solid(p: vec3<f32>) -> f32 { return min(min(sd_body(p), sd_barrel(p)), sd_object(p)); }

const BODY: i32 = 0;
const BARREL: i32 = 1;
const OBJECT: i32 = 2;

fn sd_of(p: vec3<f32>, which: i32) -> f32 {
    if (which == BODY) { return sd_body(p); }
    if (which == BARREL) { return sd_barrel(p); }
    return sd_object(p);
}

fn grad_of(p: vec3<f32>, which: i32) -> vec3<f32> {
    let h = 0.25 * P.grid.x; let k = vec2<f32>(1.0, -1.0);
    return k.xyy * sd_of(p + h * k.xyy, which) + k.yyx * sd_of(p + h * k.yyx, which)
         + k.yxy * sd_of(p + h * k.yxy, which) + k.xxx * sd_of(p + h * k.xxx, which);
}
fn accumulate(sum: ptr<function, Prim>, c: vec3<i32>, k: f32) {
    let w = to_prim(fetch(c));
    (*sum).rho += k * w.rho; (*sum).p += k * w.p; (*sum).y += k * w.y; (*sum).u += k * w.u;
}

// ---------------------------------------------------------------- the rest of the barrel
// One-dimensional gas flow with a closed end, joined to the breech end of the workspace.

fn column_state(i: i32) -> Prim {
    let q = C.column[i];
    let u = q.y / q.x;
    return Prim(q.x, max((q.z - 0.5 * q.y * u) / e_per_p(q.x, 1.0), 1e-3 * P.amb.y), 1.0, vec3<f32>(u, 0.0, 0.0));
}

/// Mean state of the first layer of gas cells in front of the breech.
fn breech_state(ok: ptr<function, bool>) -> Prim {
    // A cell centred right on the breech face counts as solid, so the gas may start one later.
    let i = i32(ceil(P.barrel.x / P.grid.x - 0.51)) - i32(C.shift - C.pending); // `src` is from before the workspace moved
    let w = layer_state(i, ok);
    if (*ok) { return w; }
    return layer_state(i + 1, ok);
}
fn layer_state(i: i32, ok: ptr<function, bool>) -> Prim {
    let dx = P.grid.x;
    var sum = Prim(0.0, 0.0, 0.0, vec3<f32>(0.0));
    var n = 0.0;
    *ok = false;
    if (i < 0) { return sum; }
    let r = i32(ceil(P.barrel.z / dx)) + 1;
    let mid = vec2<i32>(floor(P.body.xy / dx));
    for (var k = -r; k <= r; k++) {
        for (var j = -r; j <= r; j++) {
            let cell = src[idx(vec3<i32>(i, mid + vec2<i32>(j, k)))];
            if (cell.b.z <= 0.0 || length(centre(vec3<i32>(i, mid + vec2<i32>(j, k))).yz - P.body.xy) > P.barrel.z) { continue; }
            let w = to_prim(cell);
            sum.rho += w.rho; sum.p += w.p; sum.y += w.y; sum.u += w.u;
            n += 1.0;
        }
    }
    if (n == 0.0) { return sum; }
    *ok = true;
    return Prim(sum.rho / n, sum.p / n, sum.y / n, vec3<f32>(sum.u.x / n, 0.0, 0.0));
}

fn move_column(dt: f32) {
    let n = i32(P.column.x);
    if (n < 1) { return; }
    var ok = false;
    var front = breech_state(&ok);
    if (!ok) { return; }
    let k = dt / P.column.y;
    // Old states of cells i-2 .. i+1 around the face between i-1 and i.
    var w1 = column_state(0);
    var w0 = w1; w0.u.x = -w0.u.x; // closed end
    var before = Flux(0.0, vec3<f32>(w1.p, 0.0, 0.0), 0.0, 0.0);
    for (var i = 0; i < n; i++) {
        var w2 = front;
        var w3 = front;
        if (i + 1 < n) { w2 = column_state(i + 1); }
        if (i + 2 < n) { w3 = column_state(i + 2); }
        let after = riemann(face_value(w0, w1, w2), face_value(w3, w2, w1), 0.0);
        let q = C.column[i];
        C.column[i] = vec4<f32>(max(q.x - k * (after.m - before.m), 1e-3 * P.amb.x),
                                q.y - k * (after.u.x - before.u.x), q.z - k * (after.e - before.e), 0.0);
        before = after;
        w0 = w1;
        w1 = w2;
    }
}

fn ghost_state(c: vec3<i32>, x: vec3<f32>, which: i32, depth: f32) -> Prim {
    let dx = P.grid.x;
    let is_body = which == BODY;
    var vw = vec3<f32>(0.0);
    if (is_body) { vw.x = C.vx; }
    if (which == OBJECT) { vw.x = C.obj_v; }
    // The barrel goes on behind the breech end of the workspace.
    // Only the layers next to the gas: those at the back face the open air.
    let behind = P.barrel.x + 0.25 * dx - x.x - g_barrel;
    if (which == BARREL && P.column.x > 0.5 && behind > 0.0 && behind < 2.5 * dx && length(x.yz - P.body.xy) < P.barrel.z) {
        return column_state(i32(P.column.x) - 1);
    }

    if (is_body && P.jet.w > 0.0) { // rocket nozzle: impose the exhaust at the base
        let rel = x - vec3<f32>(g_bx, P.body.xy);
        let ax = dot(rel, body_axis());
        let r = length(rel - ax * body_axis());
        if (r < P.jet.w && ax < -0.5 * P.body2.w + 4.0 * dx) {
            return Prim(P.jet.x, P.jet.y, 1.0, vw - body_axis() * P.jet.z);
        }
    }

    var inner = ambient();
    inner.u = vw;
    if (depth > 4.0 * dx) { return inner; }

    let g = grad_of(x, which);
    var n = g / max(length(g), 1e-12);
    let probe = x + n * (depth + max(depth, 0.75 * dx));

    var sum = Prim(0.0, 0.0, 0.0, vec3<f32>(0.0));
    var wt = 0.0;
    let q = probe / dx - 0.5;
    let b = vec3<i32>(floor(q));
    let f = q - floor(q);
    for (var k = 0; k < 8; k++) {
        let o = vec3<i32>(k & 1, (k >> 1u) & 1, (k >> 2u) & 1);
        let t = mix(1.0 - f, f, vec3<f32>(o));
        let kw = t.x * t.y * t.z;
        if (kw > 1e-4 && solid(centre(b + o)) > 0.0) { accumulate(&sum, b + o, kw); wt += kw; }
    }
    if (wt < 0.02) {
        // The mirror point is buried (e.g. projectile against the bore): use any gas touching us.
        var dir = vec3<f32>(0.0);
        sum = Prim(0.0, 0.0, 0.0, vec3<f32>(0.0));
        wt = 0.0;
        for (var k = 0; k < 27; k++) {
            let o = vec3<i32>(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1);
            if (solid(centre(c + o)) > 0.0) {
                let kw = 1.0 / f32(dot(o, o));
                accumulate(&sum, c + o, kw); wt += kw;
                dir += vec3<f32>(o) * kw;
            }
        }
        if (wt == 0.0) { return inner; }
        if (dot(dir, dir) > 1e-6) { n = normalize(dir); }
    }
    let u = sum.u / wt;
    return Prim(sum.rho / wt, sum.p / wt, sum.y / wt, u - 2.0 * dot(u - vw, n) * n);
}

// ---------------------------------------------------------------- walls of the imported object
// No gas may cross the line between two cell centres where the object's surface lies in
// between, however thin the wall is. This, not the ghost cells, is what seals the object.

fn voxel() -> f32 { return P.obj_mesh.r1.w * P.obj_mesh.r0.w; }

/// Is there a wall between cell `a` and the next one along `axis`?
fn shut(a: vec3<i32>, axis: i32) -> bool {
    if (!HAS_OBJECT || P.obj_mesh.r2.w < 0.5) { return false; }
    let p = centre(a);
    var q = p;
    q[axis] += P.grid.x;
    let dp = sd_object(p); let dq = sd_object(q);
    if (dp <= 0.0 || dq <= 0.0) { return true; }
    if (dp + dq > P.grid.x + 2.0 * voxel()) { return false; }
    // Walk along the line. The field reads at most about 0.6 voxels too far, so a stride of
    // the distance less one voxel never jumps over a wall.
    let least = max(0.15 * voxel(), P.grid.x / 64.0);
    let end = P.grid.x - max(dq - voxel(), 0.0);
    var t = max(dp - voxel(), least);
    for (var i = 0; i < 72 && t < end; i++) {
        let d = sd_object(mix(p, q, t / P.grid.x));
        if (d <= 0.0) { return true; }
        t += max(d - voxel(), least);
    }
    return false;
}

struct Wall { rho: f32, p: f32 };

/// Gas pressed against (or drawn away from) a wall moving at `vw`. `side` is +1 when the
/// gas is on the high side of the wall. u.x is the wall-normal speed.
fn at_wall(w: Prim, vw: f32, side: f32) -> Wall {
    let d = side * (vw - w.u.x); // speed of the wall into the gas
    let a2 = sound2(w);
    let s = max(sqrt(a2), d + sqrt(a2 + 0.5 * d * d)); // wave speed relative to the gas
    let m = w.rho * s;
    return Wall(m / max(s - d, 0.05 * s), max(w.p + m * d, 1e-3 * w.p));
}

/// What crosses the cell face while the wall moves. All of it is zero for a wall at rest,
/// apart from the pressure. For a moving wall it makes up for the cells the wall sweeps over.
fn wall_flux(w: Prim, vw: f32, side: f32) -> Flux {
    let q = at_wall(w, vw, side);
    let e = q.p * e_per_p(q.rho, w.y) + 0.5 * q.rho * (vw * vw + dot(w.u.yz, w.u.yz));
    let m = q.rho * vw;
    return Flux(m, vec3<f32>(q.p + m * vw, m * w.u.yz), (e + q.p) * vw, m * w.y);
}

fn mirror(w: Prim, vw: f32) -> Prim {
    return Prim(w.rho, w.p, w.y, vec3<f32>(2.0 * vw - w.u.x, w.u.yz));
}

/// Did the moving object pass over this point during the last step?
fn swept(x: vec3<f32>) -> bool {
    let move_x = C.obj_v * C.dt;
    if (!HAS_OBJECT || move_x == 0.0 || P.obj_mesh.r2.w < 0.5) { return false; }
    for (var i = 1; i <= 4; i++) {
        if (sd_object(x + vec3<f32>(move_x * f32(i) / 4.0, 0.0, 0.0)) <= 0.0) { return true; }
    }
    return false;
}

fn prepare(gid: vec3<u32>, first: bool) {
    let c = vec3<i32>(gid);
    let dx = P.grid.x;
    let x = centre(c);
    let db = sd_body(x);
    let dt_ = sd_barrel(x);
    let dob = sd_object(x);
    let d = min(min(db, dt_), dob);
    if (d <= 0.0) {
        var which = BODY;
        if (dt_ < db) { which = BARREL; }
        if (dob < min(db, dt_)) { which = OBJECT; }
        dst[idx(c)] = to_cell(ghost_state(c, x, which, -d), d, 0.0);
        if (first && db < 0.0 && dob < 0.0 && P.hit.x > 0.5) { // projectile and object overlap
            let g = grad_of(x, OBJECT);
            atomicAdd(&C.contact, 1);
            atomicAdd(&C.contact_n, i32(round(256.0 * g.x / max(length(g), 1e-12))));
        }
        return;
    }
    var cell = fetch(c);
    if (first && dob < 2.0 * dx && swept(x)) {
        // The wall is now ahead of this cell: it holds the gas that follows the wall.
        let back = c - vec3<i32>(i32(sign(C.obj_v)), 0, 0);
        if (solid(centre(back)) > 0.0) { cell = fetch(back); }
    }
    let w = to_prim(cell);
    var s = 0.0;
    var force = vec3<f32>(0.0);
    var push = vec3<f32>(0.0);
    let near = first && db < 2.0 * dx;
    let near_obj = HAS_OBJECT && dob < dx + 2.0 * voxel();
    for (var a = 0; a < 3; a++) {
        for (var side = -1; side <= 1; side += 2) {
            var o = vec3<i32>(0);
            o[a] = side;
            let xn = x + vec3<f32>(o) * dx;
            if (near && sd_body(xn) <= 0.0) { force[a] += f32(side) * (w.p - P.amb.y); continue; }
            if (near_obj && shut(c + min(o, vec3<i32>(0)), a)) {
                let vw = select(0.0, C.obj_v, a == 0);
                push[a] += f32(side) * (at_wall(swiz(w, a), vw, -f32(side)).p - P.amb.y);
                continue;
            }
            if (d < 2.0 * dx && solid(xn) <= 0.0) { continue; }
            let other = fetch(c + o);
            if (alike(cell, other)) { continue; }
            let pn = to_prim(other).p;
            s = max(s, abs(pn - w.p) / min(pn, w.p));
        }
    }
    dst[idx(c)] = Cell(cell.a, vec4<f32>(cell.b.xy, d, smoothstep(0.25, 0.9, s)));
    if (first) {
        let speed = (dot(abs(w.u), vec3<f32>(1.0)) + 3.0 * sqrt(sound2(w))) / dx;
        // No look before the update: some Intel drivers lose updates to a value that is
        // also read with atomicLoad in the same pass, which gave wrong steps and forces.
        // `control` allows for undisturbed gas by itself, which spares most cells the wait.
        if (speed > 3.0 * ambient_sound() / dx) { atomicMax(&C.max_wave, bitcast<u32>(speed)); }
        if (near) {
            let q = vec3<i32>(round(force / force_unit() * FORCE_SCALE));
            if (q.x != 0) { atomicAdd(&C.fx, q.x); }
            if (q.y != 0) { atomicAdd(&C.fy, q.y); }
            if (q.z != 0) { atomicAdd(&C.fz, q.z); }
        }
        if (near_obj) {
            let q = vec3<i32>(round(push / force_unit() * OBJ_FORCE_SCALE));
            if (q.x != 0) { atomicAdd(&C.ox, q.x); }
            if (q.y != 0) { atomicAdd(&C.oy, q.y); }
            if (q.z != 0) { atomicAdd(&C.oz, q.z); }
        }
    }
}

/// Within a step the object stays where the step found it; the next step moves it.
fn object_now() -> f32 { return C.obj_x - C.obj_v * C.dt; }

@compute @workgroup_size(8, 8, 4)
fn ghost1(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid >= P.dims.xyz)) { return; }
    // Apply any window move decided at the end of the last step.
    g_shift = i32(C.pending);
    g_bx = C.px - f32(C.pending) * P.grid.x;
    g_ox = C.obj_x - f32(C.pending) * P.grid.x;
    g_barrel = f32(C.shift + C.pending) * P.grid.x;
    prepare(gid, true);
}

@compute @workgroup_size(8, 8, 4)
fn ghost2(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid >= P.dims.xyz)) { return; }
    g_shift = 0;
    g_bx = C.px;
    g_ox = object_now();
    g_barrel = f32(C.shift) * P.grid.x;
    prepare(gid, false);
}

// ---------------------------------------------------------------- time step + projectile motion

/// Pressure in the cell at `x` (workspace position at the start), negative inside a solid
/// or outside the workspace. `hot` is set when burnt gas is there.
fn listen(x: vec3<f32>, hot: ptr<function, bool>) -> f32 {
    var q = x;
    q.x -= f32(C.shift) * P.grid.x;
    let c = vec3<i32>(floor(q / P.grid.x));
    if (any(c < vec3<i32>(0)) || any(c >= vec3<i32>(P.dims.xyz))) { return -1.0; }
    let cell = src[idx(c)];
    if (cell.b.z <= 0.0) { return -1.0; }
    let w = to_prim(cell);
    *hot = w.y > 0.01;
    return w.p;
}

/// Runs before this step changes anything, so it sees the state at C.time.
fn record_pressures() {
    let i = 2u * (C.steps % 256u);
    var ignore = false;
    var breech = -1.0;
    if (P.column.x > 0.5) {
        breech = column_state(0).p;
    } else if (P.barrel.y > P.barrel.x) {
        breech = listen(vec3<f32>(P.barrel.x + 1.5 * P.grid.x, P.body.xy + 0.5 * P.grid.x), &ignore);
    }
    var p = vec4<f32>(-1.0);
    var flags = 0u;
    for (var m = 0; m < 4; m++) {
        if (P.mics[m].w < 0.5) { continue; }
        var hot = false;
        p[m] = listen(P.mics[m].xyz, &hot);
        if (hot) { flags |= 1u << u32(m); }
    }
    // Around the muzzle, beside the jet: what the barrel has to empty into.
    var muzzle = -1.0;
    if (P.barrel.y > P.barrel.x) {
        let r = 0.5 * (P.barrel.z + select(P.barrel.w, P.thread.x, P.thread.y > 0.0));
        for (var k = 0; k < 4; k++) {
            let side = select(-r, r, (k & 1) == 0);
            let at = vec3<f32>(P.barrel.y + 1.5 * P.grid.x, P.body.xy + select(vec2<f32>(0.0, side), vec2<f32>(side, 0.0), k < 2));
            muzzle = max(muzzle, listen(at, &ignore));
        }
    }
    C.trace[i] = vec4<f32>(C.time, breech, p.xy);
    C.trace[i + 1u] = vec4<f32>(p.zw, f32(flags), muzzle);
}

@compute @workgroup_size(1)
fn control() {
    let dx = P.grid.x;
    record_pressures();
    C.px -= f32(C.pending) * dx;
    C.obj_x -= f32(C.pending) * dx;
    C.shift += C.pending;

    let c0 = ambient_sound();
    let wave = max(bitcast<f32>(atomicExchange(&C.max_wave, 0u)), (max(abs(C.vx), abs(C.obj_v)) + 3.0 * c0) / dx);
    var dt = P.grid.y / wave;
    if (C.steps < 20u) { dt *= 0.2; } // soften the impulsive start
    C.dt = dt;
    move_column(dt);

    let unit = force_unit() * dx * dx / FORCE_SCALE;
    var f = vec3<f32>(f32(atomicExchange(&C.fx, 0)), f32(atomicExchange(&C.fy, 0)),
                      f32(atomicExchange(&C.fz, 0))) * unit;
    if (P.jet.w > 0.0) {
        f += body_axis() * (P.jet.x * P.jet.z * P.jet.z * 3.14159265 * P.jet.w * P.jet.w);
    }
    C.drag = -f.x; C.lift = f.y; C.side = f.z;
    if (P.follow.z > 0.5) { C.vx += f.x / P.body2.x * dt; }

    let ounit = force_unit() * dx * dx / OBJ_FORCE_SCALE;
    let push = vec3<f32>(f32(atomicExchange(&C.ox, 0)), f32(atomicExchange(&C.oy, 0)),
                         f32(atomicExchange(&C.oz, 0))) * ounit;
    C.push_x = push.x; C.push_y = push.y; C.push_z = push.z;
    let free = P.obj.w > 0.5;
    if (free) { C.obj_v += push.x / P.obj.z * dt; }

    // Rigid impact along the line of flight. The mean surface normal of the overlap
    // tells a head-on hit from a graze along the side, which carries no push.
    let touching = atomicExchange(&C.contact, 0);
    let nx = f32(atomicExchange(&C.contact_n, 0)) / (256.0 * f32(max(touching, 1)));
    let closing = C.vx - C.obj_v;
    if (touching > 0 && abs(nx) > 0.1 && closing * nx < 0.0) {
        if (abs(closing) > 1.0) {
            if (C.hits == 0u) { C.hit_speed = abs(closing); }
            C.hits += 1u;
        }
        let e = 1.0 + P.hit.y;
        if (free) {
            let j = e * closing / (P.body2.x + P.obj.z);
            C.vx -= j * P.obj.z;
            C.obj_v += j * P.body2.x;
        } else {
            C.vx -= e * closing;
        }
    }
    C.obj_x += C.obj_v * dt;
    C.px += C.vx * dt;
    C.time += dt;
    C.steps += 1u;

    C.pending = 0u;
    if (P.follow.y > 0.5 && C.px > P.follow.x + dx) {
        C.pending = min(u32((C.px - P.follow.x) / dx), 4u);
    }
}

// ---------------------------------------------------------------- fluxes

struct Flux { m: f32, u: vec3<f32>, e: f32, y: f32 }; // u.x is the face-normal component

fn limit(a: f32, b: f32) -> f32 { // van Leer
    let ab = a * b;
    return select(0.0, 2.0 * ab / (a + b), ab > 0.0);
}
fn limit3(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(limit(a.x, b.x), limit(a.y, b.y), limit(a.z, b.z));
}
// Value at the face of cell c on the side of cell r.
fn face_value(l: Prim, c: Prim, r: Prim) -> Prim {
    return Prim(c.rho + 0.5 * limit(c.rho - l.rho, r.rho - c.rho),
                c.p + 0.5 * limit(c.p - l.p, r.p - c.p),
                c.y + 0.5 * limit(c.y - l.y, r.y - c.y),
                c.u + 0.5 * limit3(c.u - l.u, r.u - c.u));
}

fn riemann(l: Prim, r: Prim, blend: f32) -> Flux {
    let el = energy(l);
    let er = energy(r);
    let a2l = sound2(l); let a2r = sound2(r);
    let ql = sqrt(l.rho); let qr = sqrt(r.rho);
    let iq = 1.0 / (ql + qr);
    let u = (ql * l.u.x + qr * r.u.x) * iq;
    let du = r.u.x - l.u.x;
    let a = sqrt((ql * a2l + qr * a2r) * iq + 0.5 * ql * qr * iq * iq * du * du); // Einfeldt
    let sl = min(l.u.x - sqrt(a2l), u - a);
    let sr = max(r.u.x + sqrt(a2r), u + a);
    let fl = Flux(l.rho * l.u.x, l.rho * l.u.x * l.u + vec3<f32>(l.p, 0.0, 0.0),
                  (el + l.p) * l.u.x, l.rho * l.u.x * l.y);
    let fr = Flux(r.rho * r.u.x, r.rho * r.u.x * r.u + vec3<f32>(r.p, 0.0, 0.0),
                  (er + r.p) * r.u.x, r.rho * r.u.x * r.y);
    if (sl >= 0.0) { return fl; }
    if (sr <= 0.0) { return fr; }

    let ml = l.rho * (sl - l.u.x);
    let mr = r.rho * (sr - r.u.x);
    let sm = (r.p - l.p + ml * l.u.x - mr * r.u.x) / (ml - mr);
    var f: Flux;
    if (sm >= 0.0) {
        let k = ml / (sl - sm);
        let es = k * (el / l.rho + (sm - l.u.x) * (sm + l.p / ml));
        f = Flux(fl.m + sl * (k - l.rho),
                 fl.u + sl * (k * vec3<f32>(sm, l.u.yz) - l.rho * l.u),
                 fl.e + sl * (es - el), fl.y + sl * (k - l.rho) * l.y);
    } else {
        let k = mr / (sr - sm);
        let es = k * (er / r.rho + (sm - r.u.x) * (sm + r.p / mr));
        f = Flux(fr.m + sr * (k - r.rho),
                 fr.u + sr * (k * vec3<f32>(sm, r.u.yz) - r.rho * r.u),
                 fr.e + sr * (es - er), fr.y + sr * (k - r.rho) * r.y);
    }
    if (blend > 0.0) { // HLL inside strong shocks, prevents the carbuncle instability
        let i = 1.0 / (sr - sl);
        let q = sl * sr;
        let hm = (sr * fl.m - sl * fr.m + q * (r.rho - l.rho)) * i;
        let hu = (sr * fl.u - sl * fr.u + q * (r.rho * r.u - l.rho * l.u)) * i;
        let he = (sr * fl.e - sl * fr.e + q * (er - el)) * i;
        let hy = (sr * fl.y - sl * fr.y + q * (r.rho * r.y - l.rho * l.y)) * i;
        f = Flux(mix(f.m, hm, blend), mix(f.u, hu, blend), mix(f.e, he, blend), mix(f.y, hy, blend));
    }
    return f;
}

// Viscosity, heat conduction and species mixing (molecular + subgrid turbulence).
fn diffusion(l: Prim, r: Prim) -> Flux {
    let dx = P.grid.x;
    let du = r.u - l.u;
    let tl = temperature(l);
    let tr = temperature(r);
    let t = 0.5 * (tl + tr);
    let lam = 1.716e-5 * pow(t / 273.15, 1.5) * (273.15 + 110.4) / (t + 110.4);
    let mu = lam + min(l.rho, r.rho) * P.grid.w * P.grid.w * dx * length(du);
    let y = 0.5 * (l.y + r.y);
    let cp = gas_cv(y) + gas_r(y);
    let cp_step = gas_cv(1.0) + gas_r(1.0) - gas_cv(0.0) - gas_r(0.0);
    let jy = -mu / PR * (r.y - l.y) / dx;
    let tau = mu * du / dx;
    return Flux(0.0, -tau,
        -dot(tau, 0.5 * (l.u + r.u)) - mu * cp / PR * (tr - tl) / dx
            + cp_step * t * jy, jy);
}

fn swiz(w: Prim, a: i32) -> Prim {
    var o = w;
    if (a == 1) { o.u = w.u.yzx; }
    if (a == 2) { o.u = w.u.zxy; }
    return o;
}
fn unswiz(u: vec3<f32>, a: i32) -> vec3<f32> {
    if (a == 1) { return u.zxy; }
    if (a == 2) { return u.yzx; }
    return u;
}

fn advance(c: vec3<i32>, me: Cell) -> Cell {
    let k = C.dt / P.grid.x;
    var out = me;
    let near_obj = HAS_OBJECT && sd_object(centre(c)) < 2.0 * P.grid.x + 2.0 * voxel();
    for (var a = 0; a < 3; a++) {
        var o = vec3<i32>(0);
        o[a] = 1;
        let cm = fetch(c - o);
        let cp = fetch(c + o);
        let cmm = fetch(c - 2 * o);
        let cpp = fetch(c + 2 * o);
        // Gas that is the same along this axis stays as it is; often most of the workspace.
        if (!near_obj && alike(me, cm) && alike(me, cp) && alike(me, cmm) && alike(me, cpp)) { continue; }
        var w0 = swiz(to_prim(cmm), a);
        var w1 = swiz(to_prim(cm), a);
        let w2 = swiz(to_prim(me), a);
        var w3 = swiz(to_prim(cp), a);
        var w4 = swiz(to_prim(cpp), a);
        // Beyond a wall of the object, use the mirror image of the gas on this side.
        let vw = select(0.0, C.obj_v, a == 0);
        var shut_l = false; var shut_r = false;
        if (near_obj) {
            shut_l = shut(c - o, a);
            shut_r = shut(c, a);
            if (shut_l) { w1 = mirror(w2, vw); w0 = w1; } else if (shut(c - 2 * o, a)) { w0 = mirror(w1, vw); }
            if (shut_r) { w3 = mirror(w2, vw); w4 = w3; } else if (shut(c + o, a)) { w4 = mirror(w3, vw); }
        }
        var fl: Flux; var fr: Flux;
        if (shut_l) { fl = wall_flux(w2, vw, 1.0); } else {
            fl = riemann(face_value(w0, w1, w2), face_value(w3, w2, w1), max(cm.b.w, me.b.w));
            if (cm.b.z > 0.0) {
                let d = diffusion(w1, w2);
                fl.u += d.u; fl.e += d.e; fl.y += d.y;
            }
        }
        if (shut_r) { fr = wall_flux(w2, vw, -1.0); } else {
            fr = riemann(face_value(w1, w2, w3), face_value(w4, w3, w2), max(me.b.w, cp.b.w));
            if (cp.b.z > 0.0) {
                let d = diffusion(w2, w3);
                fr.u += d.u; fr.e += d.e; fr.y += d.y;
            }
        }
        out.a -= k * vec4<f32>(fr.m - fl.m, unswiz(fr.u - fl.u, a));
        out.b.x -= k * (fr.e - fl.e);
        out.b.y -= k * (fr.y - fl.y);
    }
    return out;
}

// Keep density and pressure positive; every use is counted and shown in the GUI.
fn repair(c: Cell) -> Cell {
    let rmin = 1e-3 * P.amb.x;
    let pmin = 1e-3 * P.amb.y;
    var o = c;
    let rho = max(c.a.x, rmin);
    let y = clamp(c.b.y / rho, 0.0, 1.0);
    let p = (c.b.x - 0.5 * dot(c.a.yzw, c.a.yzw) / rho) / e_per_p(rho, y);
    if (c.a.x >= rmin && p >= pmin) {
        o.b.y = clamp(c.b.y, 0.0, c.a.x);
        return o;
    }
    atomicAdd(&C.repairs, 1u);
    var u = c.a.yzw / rho;
    let umax = 20.0 * sqrt(P.grid.z * P.amb.y / P.amb.x);
    u = clamp(u, vec3<f32>(-umax), vec3<f32>(umax));
    return to_cell(Prim(rho, max(p, pmin), y, u), c.b.z, c.b.w);
}

// Optically thin radiation from the hot gas.
fn radiate(c: Cell) -> Cell {
    if (P.gas.w <= 0.0) { return c; }
    let w = to_prim(c);
    let t = temperature(w);
    if (t <= P.amb.w || w.y < 1e-4) { return c; }
    let loss = 4.0 * P.gas.w * w.y * SIGMA * (t * t * t * t - P.amb.w * P.amb.w * P.amb.w * P.amb.w) * C.dt;
    var o = c;
    o.b.x -= min(loss, 0.5 * w.p * e_per_p(w.rho, w.y) * (1.0 - P.amb.w / t));
    return o;
}

@compute @workgroup_size(8, 8, 4)
fn stage1(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid >= P.dims.xyz)) { return; }
    g_ox = object_now();
    let c = vec3<i32>(gid);
    let i = idx(c);
    let me = src[i];
    if (me.b.z <= 0.0) { dst[i] = me; return; }
    dst[i] = repair(advance(c, me));
}

@compute @workgroup_size(8, 8, 4)
fn stage2(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid >= P.dims.xyz)) { return; }
    g_ox = object_now();
    let c = vec3<i32>(gid);
    let i = idx(c);
    let me = src[i];
    if (me.b.z <= 0.0) { dst[i] = me; return; }
    var n = advance(c, me);
    let old = base[i];
    n.a = 0.5 * (n.a + old.a);
    n.b = vec4<f32>(0.5 * (n.b.xy + old.b.xy), me.b.zw);
    dst[i] = radiate(repair(n));
}

// ---------------------------------------------------------------- fields for display

@compute @workgroup_size(8, 8, 4)
fn export_fields(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid >= P.dims.xyz)) { return; }
    let c = vec3<i32>(gid);
    let cell = src[idx(c)];
    let w = to_prim(cell);
    let t = temperature(w);
    var g = vec3<f32>(0.0);
    for (var a = 0; a < 3; a++) {
        var o = vec3<i32>(0);
        o[a] = 1;
        let l = fetch(c - o); let r = fetch(c + o);
        if (l.b.z > 0.0 && r.b.z > 0.0) { g[a] = 0.5 * (r.a.x - l.a.x); }
    }
    let schlieren = select(0.0, length(g) / w.rho, cell.b.z > 0.0);
    textureStore(tex0, c, vec4<f32>(min(t, 6e4), min(w.p / P.amb.y, 6e4), schlieren, w.y));
    textureStore(tex1, c, vec4<f32>(w.u, min(w.rho / P.amb.x, 6e4)));
    if (cell.b.z > 0.0) {
        let tb = bitcast<u32>(t);
        // Slivers squeezed between two walls can be spuriously hot: leave them out.
        if (cell.b.z > 0.5 * P.grid.x) { atomicMax(&C.max_t, tb); }
        atomicMin(&C.min_t, tb);
        let pb = bitcast<u32>(w.p);
        atomicMax(&C.max_p, pb);
    }
    if (all(gid == P.probe.xyz)) {
        C.probe_t = t; C.probe_p = w.p; C.probe_v = length(w.u); C.probe_y = w.y;
    }
}
