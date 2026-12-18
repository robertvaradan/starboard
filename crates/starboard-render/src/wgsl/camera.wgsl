// Camera and depth-convention helpers. They read `sb_frame`, so they work
// for either convention (0 = reverse-Z with an infinite far plane, 1 =
// standard depth).
fn sb_reverse_z() -> bool {
    return sb_frame.depth.z < 0.5;
}
// Depth value of the near plane and of the far plane (or infinity).
fn sb_near_depth() -> f32 {
    return select(0.0, 1.0, sb_reverse_z());
}
fn sb_far_depth() -> f32 {
    return select(1.0, 0.0, sb_reverse_z());
}
// True where depth holds nothing drawn (the cleared value).
fn sb_depth_is_far(depth: f32) -> bool {
    return select(depth >= 1.0, depth <= 0.0, sb_reverse_z());
}
// Distance along the view axis for a depth-buffer value (infinite at far).
fn sb_linear_depth(depth: f32) -> f32 {
    let near = sb_frame.depth.x;
    let far = sb_frame.depth.y;
    if (sb_reverse_z()) {
        return near / max(depth, 1e-30);
    }
    return near * far / max(far - depth * (far - near), 1e-30);
}
// Screen uv (0..1, y down) and depth to a world position. At the far plane
// of an infinite projection, a point a very long way off along the ray.
fn sb_world_from_depth(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let p = sb_frame.inverse_view_projection * ndc;
    if (abs(p.w) < 1e-12) {
        let near_p = sb_frame.inverse_view_projection
            * vec4<f32>(ndc.x, ndc.y, sb_near_depth(), 1.0);
        let dir = normalize(near_p.xyz / near_p.w - sb_frame.eye_time.xyz);
        return sb_frame.eye_time.xyz + dir * 1.0e9;
    }
    return p.xyz / p.w;
}
// Unit world-space direction of the eye ray through screen uv.
fn sb_view_ray(uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, sb_near_depth(), 1.0);
    let p = sb_frame.inverse_view_projection * ndc;
    return normalize(p.xyz / p.w - sb_frame.eye_time.xyz);
}
// World position to (uv, depth); uv y down. w <= 0 means behind the eye.
fn sb_uv_depth_from_world(world: vec3<f32>) -> vec3<f32> {
    let clip = sb_frame.view_projection * vec4<f32>(world, 1.0);
    let ndc = clip.xyz / clip.w;
    return vec3<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}
fn sb_view_distance(world: vec3<f32>) -> f32 {
    return distance(world, sb_frame.eye_time.xyz);
}
