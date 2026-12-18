use super::*;
use glam::Vec2;

#[cfg(not(target_arch = "wasm32"))]
mod gpu;

/// Clip space to (ndc x, ndc y, depth).
fn ndc(m: Mat4, p: Vec3) -> Vec3 {
    let c = m * p.extend(1.0);
    c.truncate() / c.w
}

/// `sb_shadow_coord` on the CPU.
fn shadow_coord(m: Mat4, p: Vec3) -> Vec3 {
    let n = ndc(m, p);
    Vec3::new(n.x * 0.5 + 0.5, 0.5 - n.y * 0.5, n.z)
}

fn lights() -> [Vec3; 5] {
    [
        Vec3::new(0.3, 0.8, 0.5).normalize(),
        Vec3::new(-0.7, 0.2, 0.1).normalize(),
        Vec3::Y,
        Vec3::new(0.01, -1.0, 0.02).normalize(),
        Vec3::new(0.0, 0.5, -0.9).normalize(),
    ]
}

fn inside_unit_box(n: Vec3) -> bool {
    n.x.abs() <= 1.0 + 1e-5 && n.y.abs() <= 1.0 + 1e-5 && (-1e-5..=1.0 + 1e-5).contains(&n.z)
}

fn corners(min: Vec3, max: Vec3) -> impl Iterator<Item = Vec3> {
    (0..8).map(move |i| {
        Vec3::new(
            if i & 1 == 0 { min.x } else { max.x },
            if i & 2 == 0 { min.y } else { max.y },
            if i & 4 == 0 { min.z } else { max.z },
        )
    })
}

#[test]
fn fit_box_holds_every_corner() {
    let boxes = [
        (Vec3::new(-5.0, 0.0, -5.0), Vec3::new(5.0, 3.0, 5.0)),
        (Vec3::new(100.0, -2.0, 40.0), Vec3::new(130.0, 20.0, 41.0)),
        (Vec3::splat(-0.5), Vec3::splat(0.5)),
    ];
    for light in lights() {
        for (min, max) in boxes {
            let center = (min + max) * 0.5;
            // An unsteady view's up is always Y: no straight-down light.
            let unsteady = (light.y.abs() < 0.99).then(|| light_view(light, Some(center)));
            for view in std::iter::once(light_view(light, None)).chain(unsteady) {
                let (m, [width, depth]) = fit_box(view, min, max, None);
                assert!(width > 0.0 && depth > 8.0);
                let mut held = 0.0;
                let steady = Steady {
                    texels: 2048,
                    held: &mut held,
                    room: 1.25,
                };
                let (s, _) = fit_box(view, min, max, Some(steady));
                for p in corners(min, max) {
                    assert!(inside_unit_box(ndc(m, p)), "{light} {p}: {}", ndc(m, p));
                    assert!(inside_unit_box(ndc(s, p)), "{light} {p}: {}", ndc(s, p));
                }
            }
        }
    }
}

/// Where the world origin falls in texel units: a steady map keeps its
/// fraction while the box moves by less than the held size allows.
fn lattice_phase(m: Mat4, texels: u32) -> Vec2 {
    let n = ndc(m, Vec3::ZERO).truncate();
    let t = (n * 0.5 + 0.5) * texels as f32;
    t - t.round()
}

#[test]
fn steady_fit_keeps_its_texel_lattice() {
    let texels = 1024;
    for light in lights() {
        let view = light_view(light, None);
        let mut held = 0.0;
        let (min, max) = (Vec3::new(-4.0, 0.0, -4.0), Vec3::new(4.0, 2.0, 4.0));
        fn steady(texels: u32, held: &mut f32) -> Steady<'_> {
            Steady {
                texels,
                held,
                room: 1.25,
            }
        }
        let (first, _) = fit_box(view, min, max, Some(steady(texels, &mut held)));
        let size = held;
        let phase = lattice_phase(first, texels);
        let texel = size * 2.0 / texels as f32;
        for k in 1..40 {
            // Sub-texel and multi-texel moves in every direction.
            let shift = Vec3::new(0.37, 0.11, -0.23) * texel * k as f32;
            let (m, _) = fit_box(
                view,
                min + shift,
                max + shift,
                Some(steady(texels, &mut held)),
            );
            assert_eq!(held, size, "held size changed");
            let p = lattice_phase(m, texels);
            assert!((p - phase).abs().max_element() < 2e-3, "{p} vs {phase}");
            // The snapped centre stays within half a texel of the box's.
            let c = ndc(m, (min + max) * 0.5 + shift);
            assert!(c.x.abs() <= 1.0 / texels as f32 + 1e-4, "{c}");
            assert!(c.y.abs() <= 1.0 / texels as f32 + 1e-4, "{c}");
        }
    }
}

#[test]
fn hold_size_has_hysteresis() {
    let mut held = 0.0;
    assert_eq!(hold_size(&mut held, 10.0, 1.25), 12.5);
    // Inside 0.6..=1 × held: unchanged.
    for needed in [12.5, 10.0, 8.0, 7.6] {
        assert_eq!(hold_size(&mut held, needed, 1.25), 12.5);
    }
    // Shrunk below 0.6 × held, then grown past it.
    assert_eq!(hold_size(&mut held, 7.0, 1.25), 8.75);
    assert_eq!(hold_size(&mut held, 9.0, 1.25), 11.25);
}

#[test]
fn hold_center_moves_only_past_its_distance() {
    let held = Vec3::new(1.0, 2.0, 3.0);
    assert_eq!(hold_center(held, held + Vec3::X * 4.9, 5.0), held);
    assert_eq!(hold_center(held, held + Vec3::Y * 5.0, 5.0), held);
    let far = held + Vec3::new(3.0, 0.0, 4.5);
    assert_eq!(hold_center(held, far, 5.0), far);
}

fn ortho(center: Vec3, toward_light: Vec3, steady_texels: Option<u32>) -> OrthoFit {
    OrthoFit {
        center,
        toward_light,
        half_extent: 20.0,
        back: 50.0,
        near: 1.0,
        far: 120.0,
        steady_texels,
    }
}

#[test]
fn ortho_fit_centres_its_box() {
    let centers = [Vec3::ZERO, Vec3::new(37.2, -4.0, 1012.5), Vec3::splat(-3.3)];
    for light in lights() {
        for center in centers {
            let expected_depth = (50.0 - 1.0) / (120.0 - 1.0);
            let n = ndc(ortho(center, light, None).view_projection(), center);
            assert!(n.truncate().length() < 1e-4, "{light} {center}: {n}");
            assert!((n.z - expected_depth).abs() < 1e-4, "{n}");

            let texels = 2048;
            let m = ortho(center, light, Some(texels)).view_projection();
            let n = ndc(m, center);
            // Snapped by at most half a texel.
            assert!(
                n.x.abs() <= 1.0 / texels as f32 + 1e-4,
                "{light} {center}: {n}"
            );
            assert!(
                n.y.abs() <= 1.0 / texels as f32 + 1e-4,
                "{light} {center}: {n}"
            );
            assert!((n.z - expected_depth).abs() < 1e-3, "{n}");
            // A point `near` in front of the eye is at depth 0, `far` at 1.
            let eye = center + light * 50.0;
            assert!(ndc(m, eye - light * 1.0).z.abs() < 1e-3);
            assert!((ndc(m, eye - light * 120.0).z - 1.0).abs() < 1e-3);
        }
    }
}

#[test]
fn steady_ortho_fit_keeps_its_texel_lattice() {
    let texels = 512;
    for light in lights() {
        let phase = lattice_phase(
            ortho(Vec3::ZERO, light, Some(texels)).view_projection(),
            texels,
        );
        for k in 1..50 {
            let center = Vec3::new(0.013, -0.007, 0.021) * k as f32;
            let m = ortho(center, light, Some(texels)).view_projection();
            let p = lattice_phase(m, texels);
            assert!(
                (p - phase).abs().max_element() < 2e-3,
                "{light}: {p} vs {phase}"
            );
        }
    }
}

/// Hardware cube sampling (Vulkan/D3D table): the face, then (u, v) with v
/// running down the rows.
fn hardware_cube(d: Vec3) -> (usize, Vec2) {
    let a = d.abs();
    let (face, ma, sc, tc) = if a.z >= a.x && a.z >= a.y {
        if d.z >= 0.0 {
            (4, a.z, d.x, -d.y)
        } else {
            (5, a.z, -d.x, -d.y)
        }
    } else if a.y >= a.x {
        if d.y >= 0.0 {
            (2, a.y, d.x, d.z)
        } else {
            (3, a.y, d.x, -d.z)
        }
    } else if d.x >= 0.0 {
        (0, a.x, -d.z, -d.y)
    } else {
        (1, a.x, d.z, -d.y)
    };
    (face, Vec2::new(sc / ma + 1.0, tc / ma + 1.0) * 0.5)
}

/// Directions on every face, off its centre in both axes.
fn cube_directions() -> Vec<Vec3> {
    let offsets = [
        (0.5, 0.3),
        (-0.4, 0.6),
        (0.3, -0.5),
        (-0.6, -0.35),
        (0.0, 0.0),
    ];
    let mut out = Vec::new();
    for (forward, up) in CUBE_FACES {
        let side = forward.cross(up);
        for (a, b) in offsets {
            out.push((forward + side * a + up * b).normalize());
        }
    }
    out
}

#[test]
fn cube_faces_match_hardware_cube_sampling() {
    let (at, near, far) = (Vec3::new(0.3, -0.2, 0.5), 0.05, 40.0);
    let faces = cube_face_view_projections(at, near, far);
    for (k, (forward, _)) in CUBE_FACES.iter().enumerate() {
        for distance in [0.1, 1.0, 39.0] {
            let n = ndc(faces[k], at + *forward * distance);
            assert!(n.truncate().length() < 1e-5, "face {k}: {n}");
            assert!(n.z > 0.0 && n.z < 1.0, "face {k}: {n}");
        }
    }
    for d in cube_directions() {
        let (face, uv) = hardware_cube(d);
        let c = shadow_coord(faces[face], at + d * 3.0);
        assert!((c.truncate() - uv).length() < 1e-5, "{d}: {c} vs {uv}");
        assert!(c.z > 0.0 && c.z < 1.0, "{d}: {c}");
    }
}

fn state(key: u64, eye: Vec3, light: Vec3) -> CacheState {
    CacheState {
        key: CacheKey(key),
        eye,
        light,
    }
}

#[test]
fn stale_follows_key_eye_light_and_invalidate() {
    let light = Vec3::new(0.0, 1.0, 0.0);
    let drawn = state(7, Vec3::ZERO, light);
    let mut cache = Cache {
        rule: RedrawRule {
            eye_distance: Some(2.0),
            light_angle: Some(0.1),
        },
        drawn: None,
        invalid: false,
    };
    assert!(cache.stale(&drawn), "never drawn");
    cache.drawn = Some(drawn);
    assert!(!cache.stale(&drawn));
    assert!(cache.stale(&state(8, Vec3::ZERO, light)), "key");
    assert!(!cache.stale(&state(7, Vec3::new(1.9, 0.0, 0.0), light)));
    assert!(
        cache.stale(&state(7, Vec3::new(1.5, 0.0, 1.5), light)),
        "eye"
    );
    let turned = |angle: f32| Vec3::new(angle.sin(), angle.cos(), 0.0);
    assert!(!cache.stale(&state(7, Vec3::ZERO, turned(0.09))));
    assert!(cache.stale(&state(7, Vec3::ZERO, turned(0.11))), "light");

    cache.invalid = true;
    assert!(cache.stale(&drawn), "invalidated");
    cache.invalid = false;

    cache.rule = RedrawRule {
        eye_distance: None,
        light_angle: Some(0.0),
    };
    assert!(
        !cache.stale(&state(7, Vec3::splat(1e6), light)),
        "eye ignored"
    );
    assert!(!cache.stale(&drawn));
    let nudged = Vec3::new(1e-7, 1.0, 0.0);
    assert!(
        cache.stale(&state(7, Vec3::ZERO, nudged)),
        "any light change"
    );
    cache.rule.light_angle = None;
    assert!(!cache.stale(&state(7, Vec3::ZERO, -light)), "light ignored");
}

#[test]
fn desc_constructors() {
    let bias = DepthBias {
        constant: 2,
        slope: 1.5,
        clamp: 0.0,
    };
    let o = DepthViewsDesc::ortho("o", 1024, 3, bias);
    assert_eq!((o.kind, o.layers, o.live), (DepthKind::Ortho, 3, false));
    let c = DepthViewsDesc::cube("c", 512, bias);
    assert_eq!((c.kind, c.layers, c.size), (DepthKind::Cube, 6, 512));
    let s = bias.state();
    assert_eq!((s.constant, s.slope_scale, s.clamp), (2, 1.5, 0.0));
}

/// Parses and validates WGSL as a browser would, reporting naga's error.
pub(super) fn validate(source: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
}

#[test]
fn shadow_module_validates_alone_and_used_from_every_stage() {
    let module = crate::shadows::WGSL;
    assert!(!module.contains("diagnostic"), "compose adds the prefix");
    validate(module);
    let user = r#"
@group(0) @binding(16) var map: texture_depth_2d;
@group(0) @binding(17) var layers: texture_depth_2d_array;
@group(0) @binding(18) var cmp: sampler_comparison;
@group(0) @binding(19) var<uniform> light: mat4x4<f32>;
@group(0) @binding(20) var<storage, read_write> out: array<f32>;

fn lit(world: vec3<f32>) -> f32 {
    let coord = sb_shadow_coord(light * vec4<f32>(world, 1.0));
    let face = sb_cube_face(world);
    return sb_shadow_pcf(map, cmp, coord, 3u, 1.5)
        * sb_shadow_pcf_layer(layers, cmp, coord, face, 2u, 1.0);
}

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(lit(vec3<f32>(f32(i))));
}

@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    // Non-uniform control flow around the lookups.
    if (p.x > 10.0) {
        return vec4<f32>(lit(p.xyz));
    }
    return vec4<f32>(0.0);
}

@compute @workgroup_size(8) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    out[id.x] = lit(vec3<f32>(id));
}
"#;
    validate(&format!("{}{module}{user}", crate::wgsl::UNIFORMITY));
}
