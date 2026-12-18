fn sb_light(albedo: vec3<f32>, normal: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32> {
    let sun = sb_lighting.sun_color.rgb * max(dot(normal, sb_lighting.sun_direction.xyz), 0.0);
    return albedo * (sun + sb_lighting.ambient.rgb);
}
