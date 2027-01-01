// Shared by the solver and the renderer: parameters and solid geometry.
// All quantities are SI. Positions are local to the (possibly moving) grid window.

// An imported shape: file axes (mm) -> workspace (m), and its distance field.
struct MeshSlot {
    r0: vec4<f32>,  // rows of the inverse rotation; r0.w: metres per mm
    r1: vec4<f32>,  // r1.w: distance-field voxel in mm
    r2: vec4<f32>,  // r2.w: 1 when in use
    off: vec4<f32>, // position of the bounding-box centre in file axes, mm
};

struct Params {
    dims: vec4<u32>,     // nx, ny, nz, flags (bit 0: reflecting ground)
    grid: vec4<f32>,     // dx, cfl, gamma of the surrounding gas, turbulence constant Cs
    amb: vec4<f32>,      // rho, p, R, T of the surrounding gas
    gas: vec4<f32>,      // rho, p, R of the hot gas, radiation coefficient kappa [1/m]
    charge: vec4<f32>,   // kind (0 none, 1 in barrel, 2 sphere, 3 half space), x, radius, gamma of the hot gas
    body: vec4<f32>,     // centre y, centre z, cos(aoa), sin(aoa)
    body2: vec4<f32>,    // mass, profile point count, max radius, length
    barrel: vec4<f32>,   // breech x, muzzle x, bore radius, outer radius (muzzle<=breech: none)
    jet: vec4<f32>,      // rho, p, exit speed, nozzle radius (0: none)
    follow: vec4<f32>,   // window target x, follow on, forces on, covolume of the hot gas [m3/kg]
    probe: vec4<u32>,    // probe cell
    pts: array<vec4<f32>, 32>, // profile (axial, radial), tail axis -> nose axis
    body_mesh: MeshSlot,       // imported projectile
    obj_mesh: MeshSlot,        // imported object in the flow
    obj: vec4<f32>,            // centre y, centre z, mass, 1 when free to move
    hit: vec4<f32>,            // 1 when the projectile can hit it, bounce (0..1), -, -
    column: vec4<f32>,         // gas column behind the drawn barrel: cells (0: none), cell length, whole length, thickness of the breech wall
    thread: vec4<f32>,         // threaded end of the barrel: radius, length (0: none), pitch (negative: left-hand), depth
    mics: array<vec4<f32>, 4>, // places where pressure is recorded every step; w: 1 when in use
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(7) var body_sdf: texture_3d<f32>;
@group(0) @binding(8) var obj_sdf: texture_3d<f32>;
@group(0) @binding(9) var sdf_samp: sampler;

// What the set-up contains. The solver is built with these switched off where they can be:
// leaving the code out makes it about a quarter faster on integrated graphics.
override HAS_OBJECT: bool = true;    // an imported object in the flow
override HAS_MESH_BODY: bool = true; // an imported projectile

var<private> g_bx: f32;      // projectile centre x in the window
var<private> g_ox: f32;      // object centre x in the window
var<private> g_barrel: f32;  // window displacement, moves the barrel backwards

fn sd_profile(ax: f32, r: f32) -> f32 {
    let n = i32(P.body2.y);
    var d2 = 1e30;
    var s = 1.0;
    let p = vec2<f32>(ax, r);
    var a = P.pts[0].xy;
    for (var i = 1; i <= n; i++) {
        let closing = i == n;
        let b = P.pts[select(i, 0, closing)].xy;
        let e = b - a;
        let w = p - a;
        if (!closing) { // the closing edge lies on the axis and is not a surface
            let q = w - e * clamp(dot(w, e) / max(dot(e, e), 1e-20), 0.0, 1.0);
            d2 = min(d2, dot(q, q));
        }
        let c1 = p.y >= a.y;
        let c2 = p.y < b.y;
        let c3 = e.x * w.y > e.y * w.x;
        if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) { s = -s; }
        a = b;
    }
    return s * sqrt(d2);
}

fn body_axis() -> vec3<f32> { return vec3<f32>(P.body.z, P.body.w, 0.0); }

fn sd_mesh(t: texture_3d<f32>, m: MeshSlot, rel: vec3<f32>) -> f32 {
    let q = vec3<f32>(dot(m.r0.xyz, rel), dot(m.r1.xyz, rel), dot(m.r2.xyz, rel)) / m.r0.w + m.off.xyz;
    let h = m.r1.w;
    let size = vec3<f32>(textureDimensions(t)) * h;
    let half_size = 0.5 * size - 0.5 * h;
    let outside = length(max(abs(q) - half_size, vec3<f32>(0.0)));
    // The field has over three voxels of margin, so this never overestimates.
    if (outside > 0.0) { return (outside + 2.0 * h) * m.r0.w; }
    return textureSampleLevel(t, sdf_samp, q / size + 0.5, 0.0).x * h * m.r0.w;
}

fn sd_object(p: vec3<f32>) -> f32 {
    if (!HAS_OBJECT || P.obj_mesh.r2.w < 0.5) { return 1e9; }
    return sd_mesh(obj_sdf, P.obj_mesh, p - vec3<f32>(g_ox, P.obj.x, P.obj.y));
}

fn sd_body(p: vec3<f32>) -> f32 {
    let rel = p - vec3<f32>(g_bx, P.body.x, P.body.y);
    if (HAS_MESH_BODY && P.body_mesh.r2.w > 0.5) { return sd_mesh(body_sdf, P.body_mesh, rel); }
    let ax = dot(rel, body_axis());
    let r = length(rel - ax * body_axis());
    // Cheap lower bound away from the surface.
    let bound = max(abs(ax) - 0.5 * P.body2.w, r - P.body2.z);
    if (bound > 4.0 * P.grid.x) { return bound; }
    return sd_profile(ax, r);
}

fn sd_box2(p: vec2<f32>, lo: vec2<f32>, hi: vec2<f32>) -> f32 {
    let q = abs(p - 0.5 * (lo + hi)) - 0.5 * (hi - lo);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0);
}

fn sd_barrel(p: vec3<f32>) -> f32 {
    if (P.barrel.y <= P.barrel.x) { return 1e9; }
    let q = vec2<f32>(p.x + g_barrel, length(p.yz - P.body.xy));
    let back = P.barrel.x - P.column.w;
    // A thinner end with the thread on it, up to the shoulder. The tubes overlap so that no
    // seam is left between them.
    let shoulder = P.barrel.y - P.thread.y;
    var tube = sd_box2(q, vec2<f32>(back, P.barrel.z), vec2<f32>(shoulder, P.barrel.w));
    if (P.thread.y > 0.0) {
        tube = min(tube, sd_box2(q, vec2<f32>(back, P.barrel.z), vec2<f32>(P.barrel.y, P.thread.x)));
    }
    let breech = sd_box2(q, vec2<f32>(back, -P.barrel.w), vec2<f32>(P.barrel.x, P.barrel.w));
    return min(tube, breech);
}
