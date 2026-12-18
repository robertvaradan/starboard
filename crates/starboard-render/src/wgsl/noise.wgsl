// Noise: a PCG hash, value noise in 2D and 3D, and fractal sums. All
// outputs are in 0..1 (hash, noise) and are stable across devices.
fn sb_hash(seed: u32) -> u32 {
    let state = seed * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
fn sb_hash_unit(seed: u32) -> f32 {
    return f32(sb_hash(seed) >> 8u) * (1.0 / 16777216.0);
}
fn sb_hash2(cell: vec2<i32>) -> f32 {
    return sb_hash_unit(sb_hash(bitcast<u32>(cell.x)) ^ (bitcast<u32>(cell.y) * 0x9e3779b9u));
}
fn sb_hash3(cell: vec3<i32>) -> f32 {
    let h = sb_hash(bitcast<u32>(cell.x)) ^ (bitcast<u32>(cell.y) * 0x9e3779b9u);
    return sb_hash_unit(sb_hash(h) ^ (bitcast<u32>(cell.z) * 0x85ebca6bu));
}
fn sb_noise2(p: vec2<f32>) -> f32 {
    let cell = floor(p);
    let f = p - cell;
    let u = f * f * (3.0 - 2.0 * f);
    let c = vec2<i32>(cell);
    let a = sb_hash2(c);
    let b = sb_hash2(c + vec2<i32>(1, 0));
    let d = sb_hash2(c + vec2<i32>(0, 1));
    let e = sb_hash2(c + vec2<i32>(1, 1));
    return mix(mix(a, b, u.x), mix(d, e, u.x), u.y);
}
fn sb_noise3(p: vec3<f32>) -> f32 {
    let cell = floor(p);
    let f = p - cell;
    let u = f * f * (3.0 - 2.0 * f);
    let c = vec3<i32>(cell);
    let x00 = mix(sb_hash3(c), sb_hash3(c + vec3<i32>(1, 0, 0)), u.x);
    let x10 = mix(sb_hash3(c + vec3<i32>(0, 1, 0)), sb_hash3(c + vec3<i32>(1, 1, 0)), u.x);
    let x01 = mix(sb_hash3(c + vec3<i32>(0, 0, 1)), sb_hash3(c + vec3<i32>(1, 0, 1)), u.x);
    let x11 = mix(sb_hash3(c + vec3<i32>(0, 1, 1)), sb_hash3(c + vec3<i32>(1, 1, 1)), u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}
// `octaves` (at most 8) layers of sb_noise3, each twice the frequency and
// half the weight; the result is in 0..1.
fn sb_fbm3(p: vec3<f32>, octaves: u32) -> f32 {
    var sum = 0.0;
    var weight = 0.5;
    var total = 0.0;
    var q = p;
    for (var i = 0u; i < min(octaves, 8u); i++) {
        sum += weight * sb_noise3(q);
        total += weight;
        weight *= 0.5;
        q = q * 2.0 + vec3<f32>(17.0, 31.0, 7.0);
    }
    return sum / max(total, 1e-6);
}
