// Ray-marched view of the 3D workspace: gas volume, slices, solids and box.

struct View {
    eye: vec4<f32>,
    right: vec4<f32>,   // w: tan(half fov) * aspect
    up: vec4<f32>,      // w: tan(half fov)
    fwd: vec4<f32>,
    mode: vec4<u32>,    // field, flags, max steps, how the barrel and imported object are drawn
    slices: vec4<f32>,  // x, y, z slice positions in metres (<0: off), w: volume opacity
    temp: vec4<f32>,    // T min, T ambient, T max, background grid spacing [m]
    press: vec4<f32>,   // p/p0 min, p/p0 max, speed max, schlieren gain
};

@group(0) @binding(1) var<uniform> V: View;
@group(0) @binding(2) var<storage, read> ctrl: array<u32>;
@group(0) @binding(3) var field0: texture_3d<f32>;
@group(0) @binding(4) var field1: texture_3d<f32>;
@group(0) @binding(5) var samp: sampler;

const CUT: u32 = 1u;         // remove the near half
const SURFACE: u32 = 2u;     // paint solids with the field
const NO_BODY: u32 = 4u;
const NO_VOLUME: u32 = 8u;
const PROBE: u32 = 16u;

// Values of V.mode.w. Anything else: solid.
const XRAY: u32 = 1u;
const HIDDEN: u32 = 2u;
fn see_through() -> bool { return V.mode.w == XRAY || V.mode.w == HIDDEN; }

struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return VOut(vec4<f32>(p, 0.0, 1.0), p);
}

// Colour maps. Keep in step with the legend in app.rs.
fn diverging(s: f32) -> vec3<f32> {
    let neutral = vec3<f32>(0.23, 0.25, 0.29);
    if (s < 0.0) {
        let k = -s;
        return mix(mix(neutral, vec3<f32>(0.12, 0.42, 0.95), min(2.0 * k, 1.0)),
                   vec3<f32>(0.55, 0.92, 1.0), max(2.0 * k - 1.0, 0.0));
    }
    if (s < 0.33) { return mix(neutral, vec3<f32>(0.78, 0.14, 0.10), s / 0.33); }
    if (s < 0.66) { return mix(vec3<f32>(0.78, 0.14, 0.10), vec3<f32>(1.0, 0.58, 0.10), (s - 0.33) / 0.33); }
    return mix(vec3<f32>(1.0, 0.58, 0.10), vec3<f32>(1.0, 0.98, 0.80), (s - 0.66) / 0.34);
}
fn sequential(s: f32) -> vec3<f32> {
    let c0 = vec3<f32>(0.18, 0.12, 0.34); let c1 = vec3<f32>(0.20, 0.38, 0.55);
    let c2 = vec3<f32>(0.13, 0.62, 0.55); let c3 = vec3<f32>(0.55, 0.82, 0.32);
    let c4 = vec3<f32>(0.99, 0.91, 0.20);
    let x = clamp(s, 0.0, 1.0) * 4.0;
    if (x < 1.0) { return mix(c0, c1, x); }
    if (x < 2.0) { return mix(c1, c2, x - 1.0); }
    if (x < 3.0) { return mix(c2, c3, x - 2.0); }
    return mix(c3, c4, x - 3.0);
}

fn signed_log(v: f32, lo: f32, mid: f32, hi: f32) -> f32 {
    let q = log(max(v, 1e-6) / mid);
    if (q < 0.0) { return -min(q / log(lo / mid), 1.0); }
    return min(q / log(hi / mid), 1.0);
}

// rgb + strength in [0, 1]
fn shade(p: vec3<f32>, mode: u32) -> vec4<f32> {
    let uvw = p / (vec3<f32>(P.dims.xyz) * P.grid.x);
    let a = textureSampleLevel(field0, samp, uvw, 0.0);
    let ts = signed_log(a.x, V.temp.x, V.temp.y, V.temp.z);
    let sch = 1.0 - exp(-a.z * V.press.w);
    switch (mode) {
        case 1u: { return vec4<f32>(diverging(ts), abs(ts)); }
        case 2u: {
            let s = signed_log(a.y, V.press.x, 1.0, V.press.y);
            return vec4<f32>(diverging(s), abs(s));
        }
        case 3u: {
            let b = textureSampleLevel(field1, samp, uvw, 0.0);
            let s = min(length(b.xyz) / V.press.z, 1.0);
            return vec4<f32>(sequential(s), s);
        }
        case 4u: { return vec4<f32>(vec3<f32>(sch), sch); }
        case 6u: { // gas flowing back towards the shooter
            let b = textureSampleLevel(field1, samp, uvw, 0.0);
            let v = length(b.xyz);
            let s = min(v / V.press.z, 1.0) * f32(b.x < -0.3 * v);
            return vec4<f32>(sequential(s), min(2.0 * s, 1.0));
        }
        case 5u: { return vec4<f32>(sequential(a.w), clamp(a.w, 0.0, 1.0)); }
        default: { // shock waves in grey over hot / cold gas
            let k = abs(ts);
            let w = max(k, 0.55 * sch);
            return vec4<f32>(mix(vec3<f32>(0.80, 0.86, 0.95), diverging(ts), k / max(k + 0.35 * sch, 1e-4)), w);
        }
    }
}

fn sd_barrel_view(p: vec3<f32>) -> f32 {
    if (see_through()) { return 1e9; }
    var d = sd_barrel(p);
    // Ridges of the thread, for show: they are far smaller than the cells of the solver.
    let at = P.barrel.y - p.x - g_barrel;
    if (P.thread.y > 0.0 && d < 2.0 * P.thread.w && at > 0.0 && at < P.thread.y) {
        let q = p.yz - P.body.xy;
        let turn = fract(at / abs(P.thread.z) + sign(P.thread.z) * atan2(q.y, q.x) / 6.2831853);
        let cut = P.thread.w * abs(2.0 * turn - 1.0);
        d = max(d, 0.6 * (length(q) - P.thread.x + cut));
    }
    if ((V.mode.y & CUT) != 0u) { return max(d, p.z - P.body.y); }
    return d;
}
fn sd_body_view(p: vec3<f32>) -> f32 {
    if ((V.mode.y & NO_BODY) != 0u) { return 1e9; }
    return sd_body(p);
}
fn sd_object_view(p: vec3<f32>) -> f32 {
    if (see_through()) { return 1e9; }
    let d = sd_object(p);
    if ((V.mode.y & CUT) != 0u) { return max(d, p.z - P.body.y); }
    return d;
}
fn sd_scene(p: vec3<f32>) -> f32 { return min(min(sd_body_view(p), sd_barrel_view(p)), sd_object_view(p)); }

fn scene_normal(p: vec3<f32>) -> vec3<f32> {
    let h = 0.2 * P.grid.x; let k = vec2<f32>(1.0, -1.0);
    return normalize(k.xyy * sd_scene(p + h * k.xyy) + k.yyx * sd_scene(p + h * k.yyx)
                   + k.yxy * sd_scene(p + h * k.yxy) + k.xxx * sd_scene(p + h * k.xxx));
}

// ---------------------------------------------------------------- X-ray

fn sd_shell(p: vec3<f32>) -> f32 { return min(sd_barrel(p), sd_object(p)); }

// Each surface the ray goes through is a faint film, stronger where it is seen edge on.
// Distance along the ray and opacity of each, nearest first.
const FILMS: i32 = 24;
var<private> film_at: array<f32, 24>;
var<private> film_alpha: array<f32, 24>;

fn find_films(ro: vec3<f32>, rd: vec3<f32>, t0: f32, t1: f32) -> i32 {
    let least = 0.12 * P.grid.x;
    var n = 0;
    var t = t0;
    var d = sd_shell(ro + rd * t);
    for (var i = 0; i < 500 && n < FILMS; i++) {
        let step = max(abs(d), least);
        let next = t + step;
        if (next > t1) { break; }
        let e = sd_shell(ro + rd * next);
        if ((d > 0.0) != (e > 0.0)) {
            let at = t + step * abs(d) / max(abs(d) + abs(e), 1e-12);
            let p = ro + rd * at;
            let h = 0.2 * P.grid.x; let k = vec2<f32>(1.0, -1.0);
            let g = k.xyy * sd_shell(p + h * k.xyy) + k.yyx * sd_shell(p + h * k.yyx)
                  + k.yxy * sd_shell(p + h * k.yxy) + k.xxx * sd_shell(p + h * k.xxx);
            let edge = 1.0 - abs(dot(g, rd)) / max(length(g), 1e-12);
            film_at[n] = at;
            film_alpha[n] = 0.035 + 0.40 * edge * edge * edge;
            n++;
        }
        t = next;
        d = e;
    }
    return n;
}

// Box frame and evenly spaced grid lines on a wall of the domain.
fn wall_lines(p: vec3<f32>, size: vec3<f32>, t: f32, back: bool) -> f32 {
    let w = t * V.up.w * 0.0022;
    let e = min(p, size - p);
    // distance to the nearest box edge = second smallest distance to a wall
    let mid = max(min(e.x, e.y), min(max(e.x, e.y), e.z));
    var line = 0.55 * (1.0 - smoothstep(w, 2.0 * w, mid));
    if (back) {
        let s = V.temp.w;
        let g = abs(fract(p / s - 0.5) - 0.5) * s;
        let on_x = min(e.x, 1e9) <= min(e.y, e.z);
        let on_y = !on_x && e.y <= e.z;
        var m = min(g.x, g.y);
        if (on_x) { m = min(g.y, g.z); } else if (on_y) { m = min(g.x, g.z); }
        line = max(line, 0.10 * (1.0 - smoothstep(0.5 * w, 1.5 * w, m)));
    }
    return line;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    g_bx = bitcast<f32>(ctrl[10]);
    g_barrel = f32(ctrl[13]) * P.grid.x;
    g_ox = bitcast<f32>(ctrl[28]);
    let size = vec3<f32>(P.dims.xyz) * P.grid.x;
    let ro = V.eye.xyz;
    var rd = normalize(V.fwd.xyz + in.uv.x * V.right.w * V.right.xyz + in.uv.y * V.up.w * V.up.xyz);
    rd = select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let bg = mix(vec3<f32>(0.045, 0.052, 0.068), vec3<f32>(0.085, 0.098, 0.125), 0.5 + 0.5 * in.uv.y);

    let ta = -ro / rd;
    let tb = (size - ro) / rd;
    let lo = min(ta, tb); let hi = max(ta, tb);
    let t0 = max(max(lo.x, max(lo.y, lo.z)), 0.0);
    let t1 = min(hi.x, min(hi.y, hi.z));
    if (t1 <= t0) { return vec4<f32>(bg, 1.0); }

    // Solids
    var t = t0;
    var hit = false;
    for (var i = 0; i < 160; i++) {
        let d = sd_scene(ro + rd * t);
        if (d < 0.02 * P.grid.x) { hit = true; break; }
        t += max(d, 0.02 * P.grid.x);
        if (t > t1) { break; }
    }
    var back = bg + vec3<f32>(0.55, 0.65, 0.8) * wall_lines(ro + rd * t1, size, t1, true);
    var t_end = t1;
    if (hit) {
        t_end = t;
        let p = ro + rd * t;
        let n = scene_normal(p);
        let db = sd_body_view(p); let dt_ = sd_barrel_view(p); let dob = sd_object_view(p);
        var albedo = vec3<f32>(0.80, 0.56, 0.34);
        if (dt_ < min(db, dob)) { albedo = vec3<f32>(0.34, 0.37, 0.42); }
        if (dob < min(db, dt_)) { albedo = vec3<f32>(0.38, 0.55, 0.60); }
        if ((V.mode.y & SURFACE) != 0u && dt_ > min(db, dob)) {
            var m = V.mode.x;
            if (m == 0u) { m = 1u; }
            albedo = shade(p + n * 1.2 * P.grid.x, m).rgb;
        }
        let key = normalize(vec3<f32>(0.35, 0.8, 0.55));
        let dif = max(dot(n, key), 0.0);
        let head = max(dot(n, -rd), 0.0);
        let spec = pow(max(dot(n, normalize(key - rd)), 0.0), 40.0);
        back = albedo * (0.22 + 0.6 * dif + 0.28 * head) + 0.25 * spec;
    }

    // Gas volume and slices, front to back
    var col = vec3<f32>(0.0);
    var alpha = 0.0;
    let front = wall_lines(ro + rd * t0, size, t0, false);
    if (t0 > 0.0) { col = vec3<f32>(0.55, 0.65, 0.8) * front * 0.5; alpha = front * 0.5; }

    var st = vec3<f32>(-1.0);
    for (var a = 0; a < 3; a++) {
        if (V.slices[a] >= 0.0) { st[a] = (V.slices[a] - ro[a]) / rd[a]; }
    }
    let volume = (V.mode.y & NO_VOLUME) == 0u;
    let diag = length(size);
    let h = max(diag / f32(V.mode.z), 0.7 * P.grid.x);
    let noise = fract(52.9829189 * fract(dot(in.pos.xy, vec2<f32>(0.06711056, 0.00583715))));
    // Opacity is per domain height so that it does not depend on the scale of the case.
    // X-ray thins the gas so that the outlines inside it can be seen.
    let density = V.slices.w * 14.0 / size.y * select(1.0, 0.4, V.mode.w == XRAY);
    var films = 0;
    var film = 0;
    if (V.mode.w == XRAY) { films = find_films(ro, rd, t0, t_end); }
    // Cells inside solids hold helper values for the solver, not gas.
    let mask = see_through() || (V.mode.y & NO_BODY) != 0u;
    var tm = t0;
    var first = noise;
    for (var i = 0; i < 1024; i++) {
        if (tm >= t_end || alpha > 0.985) { break; }
        let tn = min(tm + h * first, t_end);
        first = 1.0;
        for (; film < films && film_at[film] <= tn; film++) {
            let a = film_alpha[film];
            col += (1.0 - alpha) * a * vec3<f32>(0.62, 0.82, 0.95);
            alpha += (1.0 - alpha) * a;
        }
        if (volume) {
            let p = ro + rd * (0.5 * (tm + tn));
            if (((V.mode.y & CUT) == 0u || p.z < P.body.y) && !(mask && min(sd_shell(p), sd_body(p)) <= 0.0)) {
                let s = shade(p, V.mode.x);
                let k = max(s.a - 0.04, 0.0);
                let da = 1.0 - exp(-density * k * k * (tn - tm) * 2.5);
                col += (1.0 - alpha) * da * s.rgb;
                alpha += (1.0 - alpha) * da;
            }
        }
        for (var a = 0; a < 3; a++) {
            if (st[a] > tm && st[a] <= tn) {
                let p = ro + rd * st[a];
                // The cut face lies in this plane. Unseen solids leave a gap in the slice.
                if (min(sd_scene(p), min(sd_shell(p), sd_body(p))) > 0.05 * P.grid.x) {
                    let s = shade(p, V.mode.x);
                    col += (1.0 - alpha) * 0.94 * s.rgb;
                    alpha += (1.0 - alpha) * 0.94;
                }
            }
        }
        tm = tn;
    }
    var out = col + (1.0 - alpha) * back;
    var glow = 1.0;
    for (var i = 0; i < films; i++) { glow *= 1.0 - 0.6 * max(film_alpha[i] - 0.035, 0.0); }
    out = mix(vec3<f32>(0.75, 0.92, 1.0), out, glow); // outlines shine through dense gas

    if ((V.mode.y & PROBE) != 0u) { // probe marker, drawn on top
        let c = (vec3<f32>(P.probe.xyz) + 0.5) * P.grid.x - ro;
        let along = dot(c, rd);
        let miss = length(c - along * rd) / max(along * V.up.w, 1e-9);
        let ring = smoothstep(0.004, 0.0, abs(miss - 0.018)) + smoothstep(0.006, 0.003, miss);
        if (along > 0.0) { out = mix(out, vec3<f32>(0.35, 1.0, 0.6), clamp(ring, 0.0, 1.0)); }
    }
    return vec4<f32>(out, 1.0);
}
