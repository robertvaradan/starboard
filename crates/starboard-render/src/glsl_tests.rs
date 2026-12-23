//! Every shader this crate ships, and a game shader using what it hands a
//! game, translated to GLSL ES 3.0 as wgpu does for WebGL2 (naga's `glsl-out`,
//! no `GL_EXT_texture_shadow_lod`). Needs no GPU and no browser, so CI
//! catches a shader that would fail only on the fallback.
use crate::GameSlots;
use crate::wgsl::{Hooks, Module, compose};
use naga::back::glsl;

/// Fails with the reason when `source` does not translate.
fn translates(name: &str, source: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{name}: {e:?}\n{source}"));
    let options = glsl::Options {
        version: glsl::Version::Embedded {
            version: 300,
            is_webgl: true,
        },
        writer_flags: glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
        binding_map: Default::default(),
        zero_initialize_workgroup_memory: true,
    };
    for entry in &module.entry_points {
        let pipeline = glsl::PipelineOptions {
            shader_stage: entry.stage,
            entry_point: entry.name.clone(),
            multiview: None,
        };
        let mut out = String::new();
        glsl::Writer::new(
            &mut out,
            &module,
            &info,
            &options,
            &pipeline,
            naga::proc::BoundsCheckPolicies::default(),
        )
        .and_then(|mut writer| writer.write().map(|_| ()))
        .unwrap_or_else(|e| panic!("{name}, {}: {e}", entry.name));
    }
}

/// A fragment and vertex stage using every hook.
const GAME: &str = r#"
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment
fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let world = vec3<f32>(at.xy, 1.0);
    var c = sb_light(vec3<f32>(1.0), vec3<f32>(0.0, 1.0, 0.0), world, SB_SURFACE);
    c = sb_fog(c, world, SB_PARTICLE);
    return vec4<f32>(c, 1.0);
}
"#;

/// Uses every function of every module.
fn uses(modules: &[Module]) -> String {
    let mut body = String::new();
    if modules.contains(&Module::Noise) {
        body +=
            "v += sb_noise2(at.xy) + sb_noise3(at.xyz) + sb_fbm3(at.xyz, 4u) + sb_hash_unit(7u);\n";
    }
    if modules.contains(&Module::Camera) {
        body += "let w = sb_world_from_depth(at.xy, 0.5) + sb_view_ray(at.xy) + sb_uv_depth_from_world(at.xyz);\n\
                 v += sb_linear_depth(0.25) + sb_view_distance(w) + f32(sb_depth_is_far(0.0));\n";
    }
    if modules.contains(&Module::Transform) {
        body += "let q = sb_quat_rotate(sb_quat_mul(at, sb_quat_conjugate(at)), at.xyz);\n\
                 v += sb_place(at.xyz, at, vec3<f32>(1.0), q).x;\n";
    }
    let mut extra = String::new();
    if modules.contains(&Module::Shadow) && cfg!(feature = "shadows") {
        extra += "@group(1) @binding(0) var map: texture_depth_2d;\n\
                  @group(1) @binding(1) var layers: texture_depth_2d_array;\n\
                  @group(1) @binding(2) var compare: sampler_comparison;\n";
        body += "let coord = sb_shadow_coord(at);\n\
                 v += sb_shadow_pcf(map, compare, coord, 2u, 1.0);\n\
                 v += sb_shadow_pcf_layer(layers, compare, coord, sb_cube_face(at.xyz), 2u, 1.0);\n";
    }
    format!(
        "{extra}
@fragment
fn fs_uses(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{
    var v = 0.0;
    {body}
    return vec4<f32>(v);
}}
"
    )
}

fn hook_sets() -> Vec<(&'static str, Hooks)> {
    let mut sets = vec![("default hooks", Hooks::default())];
    sets.push((
        "game hooks",
        Hooks {
            fog: Some(crate::wgsl::HookSource::Game(
                "fn sb_fog(color: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32> { return color; }\n"
                    .into(),
            )),
            light: Some(
                "fn sb_light(albedo: vec3<f32>, normal: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32> { return albedo; }\n"
                    .into(),
            ),
            sky: Some("fn sb_sky(direction: vec3<f32>) -> vec3<f32> { return abs(direction); }\n".into()),
        },
    ));
    #[cfg(feature = "fog")]
    {
        sets.push((
            "standard fog",
            Hooks {
                fog: Some(crate::wgsl::HookSource::Standard),
                ..Default::default()
            },
        ));
        sets.push((
            "scaled fog",
            Hooks {
                fog: Some(crate::wgsl::HookSource::StandardScaled(
                    "fn sb_fog_scale(world: vec3<f32>, kind: u32) -> f32 { return 0.5; }\n".into(),
                )),
                ..Default::default()
            },
        ));
    }
    sets
}

#[test]
fn every_composed_module_combination_translates() {
    const ALL: [Module; 4] = [
        Module::Noise,
        Module::Camera,
        Module::Shadow,
        Module::Transform,
    ];
    for (name, hooks) in hook_sets() {
        for mask in 0..1u32 << ALL.len() {
            let modules: Vec<Module> = (0..ALL.len())
                .filter(|i| mask & (1 << i) != 0)
                .map(|i| ALL[i])
                .collect();
            let game = format!("{GAME}{}", uses(&modules));
            translates(
                &format!("{name} {modules:?}"),
                &compose(&GameSlots::default(), &hooks, &modules, &game),
            );
        }
    }
}

#[test]
#[cfg(feature = "post")]
fn the_composite_translates() {
    use crate::post::composite::{CompositeSettings, Glow, shader_source};
    for levels in 0..=4u32 {
        let settings = CompositeSettings {
            glow: (levels > 0).then(|| Glow {
                levels,
                weights: vec![0.5; levels as usize],
            }),
            ..Default::default()
        };
        translates(
            &format!("composite with {levels} glow levels"),
            &format!("{}{}", crate::wgsl::UNIFORMITY, shader_source(&settings)),
        );
    }
}

#[test]
fn the_gl_copies_translate() {
    for (name, source) in crate::blit::shader_sources() {
        translates(name, &source);
    }
}

/// What a game's scene shader does with a cube shadow map, a 2D shadow map
/// and the scene depth as GL declares it.
#[test]
fn a_games_shadow_and_scene_depth_sampling_translates() {
    let source = r#"
@group(1) @binding(0) var point: texture_depth_cube;
@group(1) @binding(1) var sun: texture_depth_2d;
@group(1) @binding(2) var compare: sampler_comparison;
@group(1) @binding(3) var scene: texture_2d<f32>;
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i), 0.0, 0.0, 1.0);
}
@fragment
fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let a = textureSampleCompareLevel(point, compare, at.xyz, 0.5);
    let b = textureSampleCompareLevel(sun, compare, at.xy, 0.5);
    let c = textureLoad(scene, vec2<i32>(at.xy), 0).x;
    return vec4<f32>(a, b, c, f32(textureDimensions(point).x));
}
"#;
    translates("game shadows", source);
}

/// A game's vertex shader reading a texture it declared in its group-0 game
/// slots (a height map, a wind field).
#[test]
fn a_vertex_stage_game_slot_sample_translates() {
    let slots = GameSlots {
        entries: Vec::new(),
        wgsl: "@group(0) @binding(16) var height: texture_2d<f32>;\n\
               @group(0) @binding(17) var height_sampler: sampler;\n"
            .into(),
    };
    let game = r#"
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let h = textureSampleLevel(height, height_sampler, vec2<f32>(f32(i), 0.0), 0.0).x;
    return vec4<f32>(0.0, h, 0.0, 1.0);
}
@fragment
fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
"#;
    translates(
        "vertex slot sample",
        &compose(&slots, &Hooks::default(), &[], game),
    );
}

/// Why GL declares the scene depth as `texture_2d<f32>`: naga cannot
/// translate `textureLoad` on a depth texture. If this starts passing, the
/// GL variants can go.
#[test]
#[should_panic(expected = "textureLoad` from depth textures is not supported")]
fn a_depth_texture_load_does_not_translate() {
    translates(
        "depth load",
        "@group(0) @binding(0) var depth: texture_depth_2d;
@fragment
fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(textureLoad(depth, vec2<i32>(at.xy), 0));
}",
    );
}
