// Puts the finished picture of the 3D view in the window.

@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return VOut(vec4<f32>(2.0 * p - 1.0, 0.0, 1.0), vec2<f32>(p.x, 1.0 - p.y));
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> { return textureSampleLevel(picture, samp, in.uv, 0.0); }
