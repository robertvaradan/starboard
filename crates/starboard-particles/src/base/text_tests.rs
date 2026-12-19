//! Text-level tests: every composed shader validates with naga, and the
//! generated text is fingerprinted. No GPU needed.
use super::wgsl::{self, compose_draw, compose_draw_for, compose_program, fingerprint};
use super::*;
use starboard_render::GameSlots;
use starboard_render::wgsl::{HookSource, Hooks, Module, compose};

/// A program shaped like the first explosion renderer's aftermath: four
/// ranges, 601 slots.
pub(crate) fn aftermath_layout() -> Layout {
    let mut layout = Layout::default();
    layout.add("smoke", 384);
    layout.add("debris", 24);
    layout.add("trail", 192);
    layout.add("wave", 1);
    layout
}

pub(crate) fn recipes_for(layout: &Layout) -> Vec<Recipe> {
    layout
        .ranges()
        .map(|(name, _)| Recipe {
            name: name.to_owned(),
            wgsl: format!(
                "fn {name}_update(i: SbInstance, local: u32, slot: u32) {{\n    \
                 if i.time.x > 1.0 {{ sb_hide(slot); return; }}\n    \
                 let f = sb_flight(vec3(0.0, 2.0, 0.0), vec3(1.0, 3.0, 0.0), 0.5, 0.4, i.motion.w, i.time.x);\n    \
                 sb_write(slot, mat4x4(vec4(1.0, 0.0, 0.0, 0.0), vec4(0.0, 1.0, 0.0, 0.0), \
                 vec4(0.0, 0.0, 1.0, 0.0), vec4(f.p, 1.0)), vec4(sb_view_right(), f.landed), vec4(f32(local)));\n}}\n"
            ),
        })
        .collect()
}

fn core_prelude(hooks: &Hooks, modules: &[Module]) -> String {
    compose(&GameSlots::default(), hooks, modules, "")
}

fn prelude() -> String {
    core_prelude(&Hooks::default(), &[])
}

#[test]
fn every_core_prelude_validates() {
    for (hooks, modules) in [
        (Hooks::default(), vec![]),
        (
            Hooks::default(),
            vec![Module::Noise, Module::Camera, Module::Transform],
        ),
        (
            Hooks {
                fog: Some(HookSource::Game(
                    "fn sb_fog(color: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32> { return color * 0.5; }"
                        .into(),
                )),
                light: Some(
                    "fn sb_light(albedo: vec3<f32>, normal: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32> { return albedo; }"
                        .into(),
                ),
                sky: None,
            },
            vec![],
        ),
    ] {
        wgsl::validate(&core_prelude(&hooks, &modules))
            .unwrap_or_else(|e| panic!("{hooks:?}: {e:#}"));
    }
}

#[test]
fn the_library_validates_in_both_stages() {
    // The shared library on top of the prelude, then each stage's bindings.
    let slots = ParticleSlots::default();
    let hooks = ParticleHooks::default();
    let options = ProgramOptions::default();
    let layout = aftermath_layout();
    let source = compose_program(
        &prelude(),
        &slots,
        &hooks,
        &options,
        &layout,
        &recipes_for(&layout),
    )
    .unwrap();
    wgsl::validate(&source).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(source.contains("fn sb_main("));
    assert!(source.contains("smoke_update(i, local - SMOKE_BASE, slot);"));
    assert!(source.contains("else { wave_update(i, local - WAVE_BASE, slot); }"));
}

#[test]
fn single_range_programs_dispatch_without_a_chain() {
    let mut layout = Layout::default();
    layout.add("only", 3);
    let recipes = recipes_for(&layout);
    let source = compose_program(
        &prelude(),
        &ParticleSlots::default(),
        &ParticleHooks::default(),
        &ProgramOptions::default(),
        &layout,
        &recipes,
    )
    .unwrap();
    wgsl::validate(&source).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(source.contains("    only_update(i, local - ONLY_BASE, slot);\n"));
    assert!(!source.contains("else"));
}

#[test]
fn game_hooks_replace_the_defaults() {
    let mut layout = Layout::default();
    layout.add("fire", 2);
    let slots = ParticleSlots {
        entries: Vec::new(),
        wgsl: "const WIND_SCALE: f32 = 2.0;\n".into(),
        modules: Vec::new(),
    };
    let hooks = ParticleHooks {
        wind: Some(
            "fn sb_wind(p: vec3<f32>, t: f32) -> vec3<f32> { return vec3(WIND_SCALE, 0.0, t); }"
                .into(),
        ),
        ground: Some("fn sb_ground(xz: vec2<f32>) -> f32 { return xz.x * 0.5; }".into()),
    };
    let source = compose_program(
        &prelude(),
        &slots,
        &hooks,
        &ProgramOptions::default(),
        &layout,
        &recipes_for(&layout),
    )
    .unwrap();
    wgsl::validate(&source).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(
        source.matches("fn sb_wind(").count(),
        1,
        "exactly one definition"
    );
    assert_eq!(source.matches("fn sb_ground(").count(), 1);
    assert!(source.contains("WIND_SCALE"));
    assert!(!source.contains("return SB_NO_GROUND; }"));
    // The defaults come back when the hooks are not given.
    let default = compose_program(
        &prelude(),
        &ParticleSlots::default(),
        &ParticleHooks::default(),
        &ProgramOptions::default(),
        &layout,
        &recipes_for(&layout),
    )
    .unwrap();
    assert!(default.contains(wgsl::DEFAULT_WIND) && default.contains(wgsl::DEFAULT_GROUND));
}

#[test]
fn bad_programs_are_errors_not_panics() {
    let layout = aftermath_layout();
    let good = recipes_for(&layout);
    let compose = |recipes: &[Recipe]| {
        compose_program(
            &prelude(),
            &ParticleSlots::default(),
            &ParticleHooks::default(),
            &ProgramOptions::default(),
            &layout,
            recipes,
        )
    };
    assert!(
        compose(&good[1..])
            .unwrap_err()
            .to_string()
            .contains("`smoke` has no recipe")
    );
    let mut extra = good.clone();
    extra.push(Recipe {
        name: "ghost".into(),
        wgsl: String::new(),
    });
    assert!(
        compose(&extra)
            .unwrap_err()
            .to_string()
            .contains("matches no layout range")
    );
    let mut twice = good.clone();
    twice.push(good[0].clone());
    assert!(
        compose(&twice)
            .unwrap_err()
            .to_string()
            .contains("given twice")
    );
    let empty = compose_program(
        &prelude(),
        &ParticleSlots::default(),
        &ParticleHooks::default(),
        &ProgramOptions::default(),
        &Layout::default(),
        &[],
    );
    assert!(empty.is_err());
    // A recipe with a type error is caught by validation, and names the line.
    let mut broken = good.clone();
    broken[0].wgsl =
        "fn smoke_update(i: SbInstance, local: u32, slot: u32) { let x: u32 = 1.5; }".into();
    let source = compose(&broken).unwrap();
    let error = format!("{:#}", wgsl::validate(&source).unwrap_err());
    assert!(
        error.contains("smoke_update") || error.contains("1.5"),
        "{error}"
    );
}

fn draw_wgsl(name: &str, smoke: bool) -> String {
    let out = if smoke {
        "struct SmokeOut { @location(0) accumulation: vec4<f32>, @location(1) reveal: vec4<f32> };"
    } else {
        ""
    };
    let fragment = if smoke {
        format!(
            "@fragment fn fs_{name}(v: Out) -> SmokeOut {{ var o: SmokeOut; \
             o.accumulation = vec4(sb_fog(v.color.rgb, v.world, SB_PARTICLE), v.color.a); \
             o.reveal = vec4(v.color.a); return o; }}"
        )
    } else {
        format!(
            "@fragment fn fs_{name}(v: Out) -> @location(0) vec4<f32> {{ \
             return vec4(sb_light(sb_fog(v.color.rgb, v.world, SB_PARTICLE), vec3(0.0, 1.0, 0.0), v.world, SB_PARTICLE), v.color.a); }}"
        )
    };
    format!(
        "struct Vertex {{ @location(0) position: vec3<f32> }};\n\
         struct Out {{ @builtin(position) clip: vec4<f32>, @location(0) @interpolate(flat) color: vec4<f32>, @location(1) world: vec3<f32> }};\n\
         {out}\n\
         @vertex fn vs_{name}(v: Vertex, @builtin(instance_index) i: u32) -> Out {{\n\
             var o: Out; let s = sb_draw_state(i);\n\
             if !sb_draw_valid(i) || s.color.a <= 0.0 {{ o.clip = vec4(2.0, 2.0, 2.0, 1.0); return o; }}\n\
             let world = s.transform * vec4(v.position, 1.0);\n\
             o.clip = sb_frame.view_projection * world; o.color = s.color; o.world = world.xyz; return o; }}\n\
         {fragment}\n"
    )
}

#[test]
fn draws_validate_for_every_blend_mode() {
    let layout = aftermath_layout();
    for blend in [Blend::Opaque, Blend::Additive, Blend::Alpha, Blend::Smoke] {
        let draw = DrawRecipe::new(
            "puff",
            vec![],
            &draw_wgsl("puff", blend == Blend::Smoke),
            blend,
            starboard_render::Stage::Transparent,
            layout.get("smoke").unwrap(),
        );
        let source = compose_draw(
            &prelude(),
            &ParticleSlots::default(),
            &ParticleHooks::default(),
            &ProgramOptions::default(),
            &draw,
            layout.slots(),
        )
        .unwrap();
        wgsl::validate(&source).unwrap_or_else(|e| panic!("{blend:?}: {e:#}"));
        assert!(source.contains("const SB_DRAW_FIRST: u32 = 0u;"));
        assert!(source.contains("const SB_DRAW_SLOTS: u32 = 384u;"));
    }
    assert!(wgsl::validate(smoke::resolve_wgsl()).is_ok());
}

#[test]
fn draw_ranges_are_checked() {
    let layout = aftermath_layout();
    let make = |range| {
        let draw = DrawRecipe::new(
            "d",
            vec![],
            &draw_wgsl("d", false),
            Blend::Opaque,
            starboard_render::Stage::Opaque,
            range,
        );
        compose_draw(
            &prelude(),
            &ParticleSlots::default(),
            &ParticleHooks::default(),
            &ProgramOptions::default(),
            &draw,
            layout.slots(),
        )
    };
    assert!(make(384..408).is_ok());
    assert!(make(600..601).is_ok());
    assert!(make(5..5).is_err());
    assert!(make(600..602).is_err());
}

#[test]
fn draw_blend_modes_pick_the_usual_culling() {
    let cull = |blend| {
        DrawRecipe::new(
            "x",
            vec![],
            "",
            blend,
            starboard_render::Stage::Opaque,
            0..1,
        )
        .cull
    };
    assert_eq!(cull(Blend::Opaque), Some(wgpu::Face::Back));
    assert_eq!(cull(Blend::Smoke), Some(wgpu::Face::Back));
    assert_eq!(cull(Blend::Additive), None);
    assert_eq!(cull(Blend::Alpha), None);
}

// ----- The byte-level guards -----
//
// Each number fingerprints generated text. A failure means the text a
// recipe is composed with changed: if that is intended, update the number in
// the same commit and say why; recipes that must stay bit-identical to
// another implementation depend on these exact expressions.

#[test]
fn guard_particle_library() {
    assert_eq!(
        fingerprint(&wgsl::library()),
        0x466b_f253_45ca_bda9,
        "{:#018x}",
        fingerprint(&wgsl::library())
    );
}

#[test]
fn guard_writers_and_bindings() {
    let text = [wgsl::COMPUTE_BINDINGS, wgsl::RENDER_BINDINGS, wgsl::WRITERS].concat();
    assert_eq!(
        fingerprint(&text),
        0xf462_b3c4_6e43_745f,
        "{:#018x}",
        fingerprint(&text)
    );
}

#[test]
fn guard_default_hooks() {
    let text = [wgsl::DEFAULT_WIND, wgsl::DEFAULT_GROUND].concat();
    assert_eq!(
        fingerprint(&text),
        0xb63c_cb05_cda6_3b07,
        "{:#018x}",
        fingerprint(&text)
    );
}

#[test]
fn guard_entry_point_and_composition() {
    // The whole composed program for a fixed layout and fixed recipes: the
    // library, constants, recipes and entry point together, after an empty
    // prelude (the core's text is the core's to guard).
    let layout = aftermath_layout();
    let source = compose_program(
        "",
        &ParticleSlots::default(),
        &ParticleHooks::default(),
        &ProgramOptions::default(),
        &layout,
        &recipes_for(&layout),
    )
    .unwrap();
    assert_eq!(
        fingerprint(&source),
        0xe342_0a0e_1aa9_2758,
        "{:#018x}",
        fingerprint(&source)
    );
}

#[test]
fn guard_draw_helpers() {
    let text = wgsl::draw_helpers(&(384..408));
    assert_eq!(
        fingerprint(&text),
        0xd6dd_46d7_d0cf_97ab,
        "{:#018x}",
        fingerprint(&text)
    );
}

#[test]
fn guard_unchanged_draws() {
    // The whole composed text of draws that do not ask for anything new, for
    // every blend mode, after an empty prelude: adding options to the base
    // must leave these byte-identical.
    let layout = aftermath_layout();
    let mut text = String::new();
    for blend in [Blend::Opaque, Blend::Additive, Blend::Alpha, Blend::Smoke] {
        let draw = DrawRecipe::new(
            "puff",
            vec![],
            &draw_wgsl("puff", blend == Blend::Smoke),
            blend,
            starboard_render::Stage::Transparent,
            layout.get("smoke").unwrap(),
        );
        text.push_str(
            &compose_draw(
                "",
                &ParticleSlots::default(),
                &ParticleHooks::default(),
                &ProgramOptions::default(),
                &draw,
                layout.slots(),
            )
            .unwrap(),
        );
    }
    assert_eq!(
        fingerprint(&text),
        0x8a03_7ba7_d75b_6d3b,
        "{:#018x}",
        fingerprint(&text)
    );
}

// ----- Soft particles -----

fn soft_draw(blend: Blend, fade: f32) -> DrawRecipe {
    let layout = aftermath_layout();
    // The fragment shader multiplies its alpha by the fade.
    let wgsl = draw_wgsl("puff", blend == Blend::Smoke)
        .replace("v.color.a", "v.color.a * sb_soft(v.clip)");
    let mut draw = DrawRecipe::new(
        "puff",
        vec![],
        &wgsl,
        blend,
        starboard_render::Stage::Transparent,
        layout.get("smoke").unwrap(),
    );
    draw.soft = Some(Soft { fade });
    draw
}

fn compose_soft(draw: &DrawRecipe, samples: u32) -> anyhow::Result<String> {
    compose_draw_for(
        &core_prelude(&Hooks::default(), &[Module::Camera]),
        &ParticleSlots::default(),
        &ParticleHooks::default(),
        &ProgramOptions::default(),
        draw,
        aftermath_layout().slots(),
        samples,
    )
}

#[test]
fn soft_draws_validate_for_each_blend_mode_and_sample_count() {
    for blend in [Blend::Additive, Blend::Alpha, Blend::Smoke] {
        for samples in [1, 4] {
            let source = compose_soft(&soft_draw(blend, 0.5), samples)
                .unwrap_or_else(|e| panic!("{blend:?} x{samples}: {e:#}"));
            wgsl::validate(&source).unwrap_or_else(|e| panic!("{blend:?} x{samples}: {e:#}"));
            let texture = if samples > 1 {
                "var sb_scene_depth: texture_depth_multisampled_2d;"
            } else {
                "var sb_scene_depth: texture_depth_2d;"
            };
            assert!(source.contains(texture), "{blend:?} x{samples}");
            assert!(source.contains("const SB_SOFT_FADE: f32 = 0.5;"));
        }
    }
}

#[test]
fn soft_needs_a_draw_that_does_not_write_depth_and_a_positive_fade() {
    let opaque = soft_draw(Blend::Opaque, 0.5);
    let error = compose_soft(&opaque, 1).unwrap_err();
    assert!(error.to_string().contains("opaque"), "{error:#}");
    for fade in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(
            compose_soft(&soft_draw(Blend::Additive, fade), 1).is_err(),
            "fade {fade}"
        );
    }
}

#[test]
fn a_draw_that_is_not_soft_does_not_see_the_option() {
    let layout = aftermath_layout();
    for blend in [Blend::Opaque, Blend::Additive, Blend::Alpha, Blend::Smoke] {
        let draw = DrawRecipe::new(
            "puff",
            vec![],
            &draw_wgsl("puff", blend == Blend::Smoke),
            blend,
            starboard_render::Stage::Transparent,
            layout.get("smoke").unwrap(),
        );
        assert!(draw.soft.is_none());
        let compose = |samples| {
            compose_draw_for(
                &prelude(),
                &ParticleSlots::default(),
                &ParticleHooks::default(),
                &ProgramOptions::default(),
                &draw,
                layout.slots(),
                samples,
            )
            .unwrap()
        };
        let plain = compose(1);
        assert_eq!(plain, compose(4), "samples do not touch a hard draw");
        assert!(!plain.contains("sb_scene_depth") && !plain.contains("sb_soft"));
        let old = compose_draw(
            &prelude(),
            &ParticleSlots::default(),
            &ParticleHooks::default(),
            &ProgramOptions::default(),
            &draw,
            layout.slots(),
        )
        .unwrap();
        assert_eq!(plain, old);
    }
}

#[test]
fn guard_soft_helpers() {
    let text = [
        wgsl::soft_helpers(0.5, false),
        wgsl::soft_helpers(2.0, true),
    ]
    .concat();
    assert_eq!(
        fingerprint(&text),
        0x83ba_3f6d_cead_c11e,
        "{:#018x}",
        fingerprint(&text)
    );
}
