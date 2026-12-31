// Packs the display fields into 8 bytes per cell for the timeline, and back.

@group(0) @binding(0) var in0: texture_3d<f32>;
@group(0) @binding(1) var in1: texture_3d<f32>;
@group(0) @binding(2) var<storage, read_write> data: array<vec2<u32>>;
@group(0) @binding(3) var out0: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var out1: texture_storage_3d<rgba16float, write>;

const EDGE_MAX: f32 = 4.0; // largest density gradient kept; the picture saturates well before

@compute @workgroup_size(8, 8, 4)
fn pack(@builtin(global_invocation_id) c: vec3<u32>) {
    let n = textureDimensions(in0);
    if (any(c >= n)) { return; }
    let a = textureLoad(in0, c, 0);
    // The sign tells gas that flows backwards; see field 6 in render.wgsl.
    let u = textureLoad(in1, c, 0).xyz;
    let speed = min(length(u), 6e4) * select(1.0, -1.0, u.x < -0.3 * length(u));
    let edge = u32(round(255.0 * sqrt(clamp(a.z / EDGE_MAX, 0.0, 1.0))));
    let hot = u32(round(255.0 * clamp(a.w, 0.0, 1.0)));
    data[c.x + n.x * (c.y + n.y * c.z)] = vec2<u32>(
        pack2x16float(a.xy),
        (pack2x16float(vec2<f32>(speed, 0.0)) & 0xffffu) | (edge << 16u) | (hot << 24u));
}

@compute @workgroup_size(8, 8, 4)
fn unpack(@builtin(global_invocation_id) c: vec3<u32>) {
    let n = textureDimensions(out0);
    if (any(c >= n)) { return; }
    let d = data[c.x + n.x * (c.y + n.y * c.z)];
    let edge = f32((d.y >> 16u) & 0xffu) / 255.0;
    textureStore(out0, c, vec4<f32>(unpack2x16float(d.x), edge * edge * EDGE_MAX, f32(d.y >> 24u) / 255.0));
    textureStore(out1, c, vec4<f32>(unpack2x16float(d.y & 0xffffu).x, 0.0, 0.0, 1.0));
}