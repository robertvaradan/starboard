// The standard distance fog (starboard-render `fog` feature).
fn sb_fog(color: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32> {
    let start = sb_fog_params.color_start.w;
    let end = sb_fog_params.end_density.x;
    let density = sb_fog_params.end_density.y;
    let curve = sb_fog_params.end_density.z;
    let x = max(distance(world, sb_frame.eye_time.xyz) - start, 0.0);
    var amount = clamp(x / max(end - start, 1e-3), 0.0, 1.0);
    if (curve > 1.5) {
        let t = density * x;
        amount = 1.0 - exp(-t * t);
    } else if (curve > 0.5) {
        amount = 1.0 - exp(-density * x);
    }
    var strength = 1.0;
    if (kind < 32u) {
        strength = sb_fog_params.kinds[kind >> 2u][kind & 3u];
    }
    strength = strength * sb_fog_scale(world, kind);
    return mix(color, sb_fog_params.color_start.rgb, clamp(amount * strength, 0.0, 1.0));
}
