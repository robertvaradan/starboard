// starboard-render `post::composite`: written for starboard (no code taken
// from other projects). Placeholders {{...}} are filled in by composite.rs.
struct Params {
    // Glow weights of levels 1..4.
    weights: vec4<f32>,
    // 1 / output width, 1 / output height, exposure, 1 to encode sRGB.
    output_exposure: vec4<f32>,
    // 1 / source width, 1 / source height, 0, 0 (the downsample passes).
    texel: vec4<f32>,
};
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: Params;
{{LEVEL_BINDINGS}}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// The first glow level: four bilinear taps one texel out (a 4x4 box),
// each weighted down by its brightness so a single hot texel cannot
// flicker the whole glow.
@fragment
fn fs_down_first(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = at.xy * params.output_exposure.xy;
    let t = params.texel.xy;
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var i = 0; i < 4; i++) {
        let o = vec2<f32>(select(-1.0, 1.0, (i & 1) == 1), select(-1.0, 1.0, (i & 2) == 2));
        let s = textureSampleLevel(source, samp, uv + o * t, 0.0).rgb;
        let w = 1.0 / (1.0 + luma(s));
        sum += s * w;
        total += w;
    }
    return vec4<f32>(sum / total, 1.0);
}

// The later levels: a 3x3 tent.
@fragment
fn fs_down(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = at.xy * params.output_exposure.xy;
    let t = params.texel.xy;
    var sum = vec3<f32>(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let w = (2.0 - abs(f32(x))) * (2.0 - abs(f32(y)));
            sum += w * textureSampleLevel(source, samp, uv + vec2<f32>(f32(x), f32(y)) * t, 0.0).rgb;
        }
    }
    return vec4<f32>(sum / 16.0, 1.0);
}

// Cubic B-spline interpolation from four bilinear fetches.
fn bicubic(tex: texture_2d<f32>, uv: vec2<f32>) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(tex, 0));
    let p = uv * size - 0.5;
    let i = floor(p);
    let f = p - i;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
    let w1 = (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0;
    let w2 = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0;
    let w3 = f3 / 6.0;
    let g0 = w0 + w1;
    let g1 = w2 + w3;
    let h0 = (i + 0.5 - 1.0 + w1 / g0) / size;
    let h1 = (i + 0.5 + 1.0 + w3 / g1) / size;
    return g0.y * (g0.x * textureSampleLevel(tex, samp, vec2<f32>(h0.x, h0.y), 0.0).rgb
                 + g1.x * textureSampleLevel(tex, samp, vec2<f32>(h1.x, h0.y), 0.0).rgb)
         + g1.y * (g0.x * textureSampleLevel(tex, samp, vec2<f32>(h0.x, h1.y), 0.0).rgb
                 + g1.x * textureSampleLevel(tex, samp, vec2<f32>(h1.x, h1.y), 0.0).rgb);
}

// A filmic curve (Narkowicz's fit of the ACES reference), 0..1 out.
fn filmic(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn srgb_encode(c: vec3<f32>) -> vec3<f32> {
    let low = c * 12.92;
    let high = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(high, low, c <= vec3<f32>(0.0031308));
}

{{GRADE}}

@fragment
fn fs_composite(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = at.xy * params.output_exposure.xy;
    var c = textureSampleLevel(source, samp, uv, 0.0).rgb;
{{GLOW_ADD}}
    c = filmic(c * params.output_exposure.z);
    c = sb_grade(c);
    if (params.output_exposure.w > 0.5) {
        c = srgb_encode(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)));
    }
    return vec4<f32>(c, 1.0);
}
