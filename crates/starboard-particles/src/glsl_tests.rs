//! The CPU path's draw shaders through naga's GLSL ES 3.0 writer (what the
//! WebGL2 backend compiles). No GPU needed.
use crate::base::wgsl::{self, Flavour};
use crate::base::{Blend, DrawRecipe, ParticleHooks, ParticleSlots, ProgramOptions, Soft};
use crate::continuous::wgsl::billboard_wgsl;
use naga::back::glsl;
use starboard_render::wgsl::{Hooks, Module, compose};
use starboard_render::{GameSlots, Stage};

/// GL ES 3.0 allows at least this many vertex attributes.
const MAX_ATTRIBUTES: usize = 16;

/// Writes every entry point of `source` as GLSL ES 3.00.
fn to_glsl(source: &str, what: &str) -> Vec<String> {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{what}: {e:?}"));
    let options = glsl::Options {
        version: glsl::Version::new_gles(300),
        ..Default::default()
    };
    module
        .entry_points
        .iter()
        .map(|entry| {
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
            .and_then(|mut writer| writer.write())
            .unwrap_or_else(|e| panic!("{what} {}: {e}", entry.name));
            if entry.stage == naga::ShaderStage::Vertex {
                let attributes = out
                    .lines()
                    .filter(|l| l.contains(" in ") && l.starts_with("layout(location"))
                    .count();
                assert!(
                    attributes <= MAX_ATTRIBUTES,
                    "{what}: {attributes} attributes"
                );
            }
            out
        })
        .collect()
}

#[test]
fn the_cpu_paths_draws_are_valid_gles_300() {
    for blend in [Blend::Opaque, Blend::Additive, Blend::Alpha, Blend::Smoke] {
        for lit in [false, true] {
            for soft in [false, true] {
                if soft && blend == Blend::Opaque {
                    continue;
                }
                let mut draw = DrawRecipe::new(
                    "puff",
                    Vec::new(),
                    &if soft {
                        // The stock billboard does not call sb_soft.
                        billboard_wgsl("puff", blend, lit)
                            .replace("v.color.a", "v.color.a * sb_soft(v.clip)")
                    } else {
                        billboard_wgsl("puff", blend, lit)
                    },
                    blend,
                    Stage::Transparent,
                    0..8,
                );
                draw.soft = soft.then_some(Soft { fade: 0.5 });
                // A depth texture cannot be read in GLSL, so soft draws use
                // the float flavour there.
                let flavours: &[Flavour] = if soft {
                    &[Flavour::DataFloatDepth]
                } else {
                    &[Flavour::Data]
                };
                for &flavour in flavours {
                    let modules: &[Module] = if soft { &[Module::Camera] } else { &[] };
                    let prelude = compose(&GameSlots::default(), &Hooks::default(), modules, "");
                    let source = wgsl::compose_draw_flavour(
                        flavour,
                        &prelude,
                        &ParticleSlots::default(),
                        &ParticleHooks::default(),
                        &ProgramOptions::default(),
                        &draw,
                        8,
                        1,
                    )
                    .unwrap();
                    assert!(!source.contains("var<storage"), "{blend:?}");
                    let written = to_glsl(&source, &format!("{blend:?} lit {lit} soft {soft}"));
                    assert_eq!(written.len(), 2);
                }
            }
        }
    }
}

/// The loaders a game's WGSL may call exist in both flavours, and are added to
/// the storage one only when called (so other draws are unchanged).
#[test]
fn the_loaders_are_added_to_storage_draws_only_when_called() {
    let compose_one = |wgsl_text: &str| {
        let draw = DrawRecipe::new(
            "d",
            Vec::new(),
            wgsl_text,
            Blend::Alpha,
            Stage::Transparent,
            0..2,
        );
        wgsl::compose_draw(
            &compose(&GameSlots::default(), &Hooks::default(), &[], ""),
            &ParticleSlots::default(),
            &ParticleHooks::default(),
            &ProgramOptions::default(),
            &draw,
            2,
        )
        .unwrap()
    };
    assert!(!compose_one("// none").contains("sb_load_"));
    let called = compose_one("fn f() -> vec4<f32> { return sb_load_particle(0u).color; }");
    assert!(called.contains("fn sb_load_particle(") && called.contains("fn sb_load_instance("));
}
