// Quaternions (x, y, z, w) and placement. No vertex format is implied.
fn sb_quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
        a.w * b.w - dot(a.xyz, b.xyz),
    );
}
fn sb_quat_conjugate(q: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.xyz, q.w);
}
fn sb_quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}
// Local point to world: scale, rotate, then translate.
fn sb_place(position: vec3<f32>, rotation: vec4<f32>, scale: vec3<f32>, local: vec3<f32>) -> vec3<f32> {
    return position + sb_quat_rotate(rotation, local * scale);
}
