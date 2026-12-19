//! Composing WGSL from starboard's library, the view's group 0 and the
//! named hooks a game may replace.
//!
//! Group 0 (`@group(0)`) of every view:
//!
//! ```wgsl
//! struct SbFrame {
//!     view: mat4x4<f32>,
//!     projection: mat4x4<f32>,
//!     view_projection: mat4x4<f32>,
//!     inverse_view_projection: mat4x4<f32>,
//!     eye_time: vec4<f32>,      // eye xyz, time
//!     viewport: vec4<f32>,      // width, height, 1/width, 1/height
//!     depth: vec4<f32>,         // near, far (0 for infinite), convention id, 0
//!     frame: vec4<u32>,         // frame number, samples, 0, 0
//! };
//! struct SbLighting {           // read only by the default sb_light
//!     sun_direction: vec4<f32>, // towards the sun
//!     sun_color: vec4<f32>,
//!     ambient: vec4<f32>,
//! };
//! @group(0) @binding(0) var<uniform> sb_frame: SbFrame;
//! @group(0) @binding(1) var<uniform> sb_lighting: SbLighting;
//! // binding 2: SbFog, with the `fog` feature (see crate::fog)
//! // bindings 3..16: reserved for starboard
//! // bindings 16..: the view's GameSlots
//! ```
//!
//! Hooks are plain WGSL functions with fixed signatures. A composed shader
//! gets exactly one definition of each: the game's, or starboard's default.
//!
//! ```wgsl
//! const SB_SURFACE: u32 = 0u;   // kinds below 16 are starboard's
//! const SB_PARTICLE: u32 = 1u;  // games number their own kinds from 16
//! fn sb_fog(color: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32>
//! // with `HookSource::StandardScaled`, the game's, read by the standard fog:
//! fn sb_fog_scale(world: vec3<f32>, kind: u32) -> f32
//! fn sb_light(albedo: vec3<f32>, normal: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32>
//! fn sb_sky(direction: vec3<f32>) -> vec3<f32>
//! ```
//!
//! Defaults: `sb_fog` returns `color` unchanged; `sb_light` is
//! `albedo * (sun_color * max(dot(normal, sun_direction), 0) + ambient)`;
//! `sb_sky` returns black. All colours are linear. `sb_sky` exists only with
//! the `sky` feature or a game-supplied definition.
use glam::Vec3;

/// First binding of a view's [`crate::GameSlots`] in group 0.
pub const GAME_SLOT_START: u32 = 16;
/// Kinds below this are starboard's; games number theirs from here.
pub const GAME_KINDS: u32 = 16;
pub const SB_SURFACE: u32 = 0;
pub const SB_PARTICLE: u32 = 1;

/// Turns off browsers' derivative-uniformity check; added once per shader.
pub const UNIFORMITY: &str = "diagnostic(off, derivative_uniformity);\n";

/// Values behind `sb_lighting`, for the default `sb_light`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameLighting {
    /// Towards the sun; normalised when written.
    pub sun_direction: Vec3,
    pub sun_color: Vec3,
    pub ambient: Vec3,
}
impl Default for FrameLighting {
    /// A white sun straight overhead and a dim grey ambient.
    fn default() -> Self {
        Self {
            sun_direction: Vec3::Y,
            sun_color: Vec3::ONE,
            ambient: Vec3::splat(0.1),
        }
    }
}

/// Starboard WGSL a shader can include.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Module {
    /// `sb_hash`, `sb_noise2`, `sb_noise3`, `sb_fbm3`.
    Noise,
    /// `sb_world_from_depth(uv, depth)`, `sb_view_distance(world)`, for
    /// the view's depth convention.
    Camera,
    /// `sb_shadow_coord`, `sb_shadow_pcf`, `sb_shadow_pcf_layer` and
    /// `sb_cube_face`, with the `shadows` feature; signatures in
    /// `crate::shadows`.
    Shadow,
    /// Quaternion and placement helpers (`sb_quat_*`, `sb_place`).
    Transform,
}

/// One definition per hook. `None` keeps starboard's default.
#[derive(Clone, Debug, Default)]
pub struct Hooks {
    pub fog: Option<HookSource>,
    pub light: Option<String>,
    pub sky: Option<String>,
}
#[derive(Clone, Debug)]
pub enum HookSource {
    /// The game's WGSL defining the hook.
    Game(String),
    /// Starboard's standard distance fog, reading `SbFog` (`fog` feature).
    /// Its per-fragment strength `sb_fog_scale` is 1.
    #[cfg(feature = "fog")]
    Standard,
    /// [`HookSource::Standard`] with the game's WGSL defining
    /// `fn sb_fog_scale(world: vec3<f32>, kind: u32) -> f32`, which the
    /// standard fog multiplies into the strength of the kind (so 0 is clear
    /// there, 0.5 halves the fog, 1 leaves it). It may read the view's
    /// group-0 game slots, so per-fragment fog (a height, a density volume, a
    /// room) comes from the game's own data; `sb_fog`'s signature and
    /// everything else about the fog are unchanged. Not defined by the game
    /// anywhere else.
    #[cfg(feature = "fog")]
    StandardScaled(String),
}

/// The uniformity prefix, starboard's group-0 declarations, the view's
/// game-slot WGSL, the chosen hooks, the requested modules, then the game's
/// source. Stable text for the same inputs, so composed shaders can be
/// hashed to prove a step changed nothing.
///
/// Modules are included once each, in the order first requested.
/// `Module::Shadow` adds nothing without the `shadows` feature. `sb_sky` is
/// defined only with the `sky` feature or when `hooks.sky` is set.
pub fn compose(slots: &crate::GameSlots, hooks: &Hooks, modules: &[Module], game: &str) -> String {
    let mut out = String::new();
    out.push_str(UNIFORMITY);
    out.push_str(include_str!("wgsl/group0.wgsl"));
    #[cfg(feature = "fog")]
    out.push_str(include_str!("wgsl/group0_fog.wgsl"));
    out.push_str(&slots.wgsl);
    out.push('\n');
    out.push_str(include_str!("wgsl/hook_consts.wgsl"));
    match &hooks.fog {
        None => out.push_str(include_str!("wgsl/fog_default.wgsl")),
        Some(HookSource::Game(source)) => out.push_str(source),
        #[cfg(feature = "fog")]
        Some(HookSource::Standard) => {
            out.push_str(include_str!("wgsl/fog_standard.wgsl"));
            out.push_str(include_str!("wgsl/fog_scale_default.wgsl"));
        }
        #[cfg(feature = "fog")]
        Some(HookSource::StandardScaled(scale)) => {
            out.push_str(include_str!("wgsl/fog_standard.wgsl"));
            out.push_str(scale);
        }
    }
    out.push('\n');
    match &hooks.light {
        None => out.push_str(include_str!("wgsl/light_default.wgsl")),
        Some(source) => out.push_str(source),
    }
    out.push('\n');
    match &hooks.sky {
        Some(source) => out.push_str(source),
        #[cfg(feature = "sky")]
        None => out.push_str(include_str!("wgsl/sky_default.wgsl")),
        #[cfg(not(feature = "sky"))]
        None => {}
    }
    out.push('\n');
    let mut seen: Vec<Module> = Vec::new();
    for module in modules {
        if seen.contains(module) {
            continue;
        }
        seen.push(*module);
        out.push_str(module.source());
        out.push('\n');
    }
    out.push_str(game);
    out
}

impl Module {
    /// The module's WGSL (empty for `Shadow` without the `shadows` feature).
    pub fn source(self) -> &'static str {
        match self {
            Module::Noise => include_str!("wgsl/noise.wgsl"),
            Module::Camera => include_str!("wgsl/camera.wgsl"),
            Module::Transform => include_str!("wgsl/transform.wgsl"),
            #[cfg(feature = "shadows")]
            Module::Shadow => crate::shadows::WGSL,
            #[cfg(not(feature = "shadows"))]
            Module::Shadow => "",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GameSlots;

    /// A fragment and vertex stage using every hook and the library.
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
    c = sb_fog(c, world, 16u);
    return vec4<f32>(c, 1.0);
}
"#;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}\n{source}", e.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}\n{source}"));
    }

    const ALL: [Module; 4] = [
        Module::Noise,
        Module::Camera,
        Module::Shadow,
        Module::Transform,
    ];

    #[test]
    fn defaults_validate() {
        validate(&compose(
            &GameSlots::default(),
            &Hooks::default(),
            &[],
            GAME,
        ));
    }

    #[test]
    fn every_module_validates() {
        validate(&compose(
            &GameSlots::default(),
            &Hooks::default(),
            &ALL,
            GAME,
        ));
        for module in ALL {
            validate(&compose(
                &GameSlots::default(),
                &Hooks::default(),
                &[module],
                GAME,
            ));
        }
    }

    #[test]
    fn modules_are_used_by_a_game() {
        let game = format!(
            "{GAME}
fn uses(uv: vec2<f32>, p: vec3<f32>) -> f32 {{
    let w = sb_world_from_depth(uv, 0.5) + sb_view_ray(uv) + sb_uv_depth_from_world(p);
    let d = sb_linear_depth(0.25) + sb_view_distance(w);
    let q = sb_quat_rotate(sb_quat_mul(vec4<f32>(0.0, 0.0, 0.0, 1.0), sb_quat_conjugate(vec4<f32>(0.0, 1.0, 0.0, 0.0))), p);
    let n = sb_noise2(uv) + sb_noise3(p) + sb_fbm3(p, 4u) + sb_hash_unit(7u);
    let place = sb_place(p, vec4<f32>(0.0, 0.0, 0.0, 1.0), vec3<f32>(1.0), q);
    return select(0.0, d + n + place.x, sb_depth_is_far(0.0));
}}"
        );
        validate(&compose(
            &GameSlots::default(),
            &Hooks::default(),
            &ALL,
            &game,
        ));
    }

    #[test]
    fn game_slots_and_hook_overrides_validate() {
        let slots = GameSlots {
            entries: Vec::new(),
            wgsl: "struct Env { color: vec4<f32>, range: vec2<f32> };\n\
                   @group(0) @binding(16) var<uniform> env: Env;\n"
                .into(),
        };
        let hooks = Hooks {
            fog: Some(HookSource::Game(
                "fn sb_fog(color: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32> {\n\
                 let d = distance(world, sb_frame.eye_time.xyz);\n\
                 let f = clamp((d - env.range.x) / (env.range.y - env.range.x), 0.0, 1.0);\n\
                 return mix(color, env.color.rgb, f);\n}\n"
                    .into(),
            )),
            light: Some(
                "fn sb_light(albedo: vec3<f32>, normal: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32> {\n\
                 return albedo * env.color.rgb;\n}\n"
                    .into(),
            ),
            sky: Some("fn sb_sky(direction: vec3<f32>) -> vec3<f32> { return abs(direction); }\n".into()),
        };
        validate(&compose(&slots, &hooks, &ALL, GAME));
    }

    #[test]
    #[cfg(feature = "fog")]
    fn standard_fog_validates() {
        let hooks = Hooks {
            fog: Some(HookSource::Standard),
            ..Default::default()
        };
        validate(&compose(&GameSlots::default(), &hooks, &ALL, GAME));
    }

    #[test]
    #[cfg(feature = "fog")]
    fn standard_fog_scale_comes_from_the_game_and_defaults_to_one() {
        let slots = GameSlots {
            entries: Vec::new(),
            wgsl: "struct Env { rooms: vec4<f32> };\n\
                   @group(0) @binding(16) var<uniform> env: Env;\n"
                .into(),
        };
        let hooks = Hooks {
            fog: Some(HookSource::StandardScaled(
                "fn sb_fog_scale(world: vec3<f32>, kind: u32) -> f32 {\n\
                 return clamp(1.0 - env.rooms.x * step(world.y, env.rooms.y), 0.0, 1.0);\n}\n"
                    .into(),
            )),
            ..Default::default()
        };
        let text = compose(&slots, &hooks, &ALL, GAME);
        validate(&text);
        assert_eq!(text.matches("fn sb_fog_scale").count(), 1);
        // Without a game scale the standard fog still has one, as 1.0.
        let plain = Hooks {
            fog: Some(HookSource::Standard),
            ..Default::default()
        };
        let text = compose(&GameSlots::default(), &plain, &ALL, GAME);
        validate(&text);
        assert_eq!(text.matches("fn sb_fog_scale").count(), 1);
        assert!(text.contains("sb_fog_scale(world, kind)"));
        // Other hooks never define it.
        let none = compose(&GameSlots::default(), &Hooks::default(), &ALL, GAME);
        assert!(!none.contains("sb_fog_scale"));
    }

    #[test]
    #[cfg(feature = "sky")]
    fn default_sky_exists() {
        let game = format!("{GAME}\nfn sky(d: vec3<f32>) -> vec3<f32> {{ return sb_sky(d); }}");
        validate(&compose(
            &GameSlots::default(),
            &Hooks::default(),
            &[],
            &game,
        ));
    }

    #[test]
    fn composed_text_is_stable_and_ordered() {
        let a = compose(&GameSlots::default(), &Hooks::default(), &ALL, GAME);
        let b = compose(&GameSlots::default(), &Hooks::default(), &ALL, GAME);
        assert_eq!(a, b);
        assert!(a.starts_with(UNIFORMITY));
        assert_eq!(a.matches("diagnostic(off").count(), 1);
        let at = |needle: &str| a.find(needle).unwrap_or_else(|| panic!("{needle}"));
        assert!(at("struct SbFrame") < at("fn sb_fog"));
        assert!(at("fn sb_fog") < at("fn sb_noise2"));
        assert!(at("fn sb_noise2") < at("fn vs"));
        // Repeating a module adds it once.
        let twice = compose(
            &GameSlots::default(),
            &Hooks::default(),
            &[Module::Noise, Module::Noise],
            GAME,
        );
        assert_eq!(twice.matches("fn sb_noise2").count(), 1);
    }

    #[test]
    fn default_hooks_change_nothing() {
        let a = compose(&GameSlots::default(), &Hooks::default(), &[], "");
        assert!(a.contains("return color;"));
    }
}
