//! The particle WGSL library and how programs and draws are composed.
//!
//! Everything here is plain text work, testable without a GPU. The text of
//! each piece is fixed (a test hashes it): recipes that must stay
//! bit-identical to another implementation rely on these exact
//! expressions.
use super::{DrawRecipe, Layout, ParticleHooks, ParticleSlots, ProgramOptions, Recipe};
use anyhow::{Result, ensure};
use std::fmt::Write as _;
use std::ops::Range;

/// Threads per workgroup of every generated entry point. It does not
/// change results: each invocation handles one slot on its own.
pub const WORKGROUP_SIZE: u32 = 64;
/// Most workgroups along x in one dispatch (WebGPU's default limit).
pub const MAX_WORKGROUPS_X: u32 = 65_535;
/// Invocations in one row of a dispatch that spills into y: the entry
/// point's linear index is `id.x + id.y * ROW`.
pub const ROW: u32 = MAX_WORKGROUPS_X * WORKGROUP_SIZE;

/// The structs of the contract. Bytes per slot: 96. Bytes per instance: 144.
pub const TYPES: &str = "\
struct SbParticle { transform: mat4x4<f32>, color: vec4<f32>, params: vec4<f32> };
struct SbInstance {
    transform: mat4x4<f32>,
    time: vec4<f32>,
    motion: vec4<f32>,
    slots: vec4<u32>,
    params: array<vec4<f32>, 2>,
};
struct SbFlight { p: vec3<f32>, landed: f32 };
struct SbViewAxes { right: vec4<f32>, up: vec4<f32>, forward: vec4<f32> };
";

/// Group 1 of a compute program: states (read and write), instances, the
/// dispatch window and the camera basis. Binding 2 is reserved for
/// continuous emitters; bindings from 5 are free for [`ProgramOptions`]
/// buffers.
pub const COMPUTE_BINDINGS: &str = "\
struct SbDispatch { first: u32, count: u32, unused0: u32, unused1: u32 };
@group(1) @binding(0) var<storage, read_write> sb_particles: array<SbParticle>;
@group(1) @binding(1) var<storage, read> sb_instances: array<SbInstance>;
@group(1) @binding(3) var<uniform> sb_dispatch: SbDispatch;
@group(1) @binding(4) var<uniform> sb_view_axes: SbViewAxes;
";

/// Group 1 of a draw: states and instances, read only (vertex stages
/// cannot write storage), and the camera basis.
pub const RENDER_BINDINGS: &str = "\
@group(1) @binding(0) var<storage, read> sb_particles: array<SbParticle>;
@group(1) @binding(1) var<storage, read> sb_instances: array<SbInstance>;
@group(1) @binding(4) var<uniform> sb_view_axes: SbViewAxes;
";

/// Group 1 of a draw on the CPU path: states and instances as data textures
/// (WebGL2 has no storage buffers), read by functions with the names and
/// meaning of the storage flavour's, and the camera basis. See
/// `docs/cpu-path.md`.
pub const DATA_BINDINGS: &str = "\
@group(1) @binding(0) var sb_state_data: texture_2d<u32>;
@group(1) @binding(1) var sb_instance_data: texture_2d<u32>;
@group(1) @binding(4) var<uniform> sb_view_axes: SbViewAxes;
fn sb_state_texel(slot: u32, k: u32) -> vec4<f32> {
    let at = vec2<i32>(i32((slot % 256u) * 6u + k), i32(slot / 256u));
    return bitcast<vec4<f32>>(textureLoad(sb_state_data, at, 0));
}
fn sb_load_particle(slot: u32) -> SbParticle {
    var s: SbParticle;
    s.transform = mat4x4<f32>(sb_state_texel(slot, 0u), sb_state_texel(slot, 1u),
        sb_state_texel(slot, 2u), sb_state_texel(slot, 3u));
    s.color = sb_state_texel(slot, 4u);
    s.params = sb_state_texel(slot, 5u);
    return s;
}
fn sb_instance_texel(index: u32, k: u32) -> vec4<u32> {
    let at = vec2<i32>(i32((index % 128u) * 9u + k), i32(index / 128u));
    return textureLoad(sb_instance_data, at, 0);
}
fn sb_load_instance(index: u32) -> SbInstance {
    var i: SbInstance;
    i.transform = mat4x4<f32>(bitcast<vec4<f32>>(sb_instance_texel(index, 0u)),
        bitcast<vec4<f32>>(sb_instance_texel(index, 1u)),
        bitcast<vec4<f32>>(sb_instance_texel(index, 2u)),
        bitcast<vec4<f32>>(sb_instance_texel(index, 3u)));
    i.time = bitcast<vec4<f32>>(sb_instance_texel(index, 4u));
    i.motion = bitcast<vec4<f32>>(sb_instance_texel(index, 5u));
    i.slots = sb_instance_texel(index, 6u);
    i.params = array<vec4<f32>, 2>(bitcast<vec4<f32>>(sb_instance_texel(index, 7u)),
        bitcast<vec4<f32>>(sb_instance_texel(index, 8u)));
    return i;
}
";

/// The same two loaders for the storage flavour, added only to a draw whose
/// WGSL calls them: code that reads a slot or an instance by index through
/// these, not `sb_particles` or `sb_instances`, runs on both paths.
pub const STORAGE_LOADERS: &str = "\
fn sb_load_particle(slot: u32) -> SbParticle { return sb_particles[slot]; }
fn sb_load_instance(index: u32) -> SbInstance { return sb_instances[index]; }
";

/// The draw helpers of the CPU path: the same functions as
/// [`draw_helpers`], over the data textures.
pub fn data_draw_helpers(range: &Range<u32>) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "const SB_DRAW_FIRST: u32 = {}u;", range.start);
    let _ = writeln!(
        out,
        "const SB_DRAW_SLOTS: u32 = {}u;",
        range.end - range.start
    );
    out.push_str(
        "\
fn sb_draw_instance(i: u32) -> SbInstance { return sb_load_instance(i / SB_DRAW_SLOTS); }
fn sb_draw_local(i: u32) -> u32 { return i % SB_DRAW_SLOTS; }
// False for a slot past the instance's own count (instances may use fewer slots than the layout).
fn sb_draw_valid(i: u32) -> bool {
    return SB_DRAW_FIRST + i % SB_DRAW_SLOTS < sb_instance_texel(i / SB_DRAW_SLOTS, 6u).y;
}
fn sb_draw_slot(i: u32) -> u32 {
    return sb_instance_texel(i / SB_DRAW_SLOTS, 6u).x + SB_DRAW_FIRST + i % SB_DRAW_SLOTS;
}
fn sb_draw_state(i: u32) -> SbParticle { return sb_load_particle(sb_draw_slot(i)); }
",
    );
    out
}

/// Constants every particle shader sees.
pub const CONSTANTS: &str = "\
const SB_GRAVITY: f32 = 9.8;
// Pass as `ground` to `sb_flight` for free flight; what `sb_ground` returns by default.
const SB_NO_GROUND: f32 = -3.0e38;
";

/// Default hooks, replaced by [`ParticleHooks`].
pub const DEFAULT_WIND: &str = "\
fn sb_wind(p: vec3<f32>, t: f32) -> vec3<f32> { return vec3<f32>(0.0); }
";
pub const DEFAULT_GROUND: &str = "\
fn sb_ground(xz: vec2<f32>) -> f32 { return SB_NO_GROUND; }
";

/// The camera's basis in world space, for particles that face it. Written
/// by the base each frame from the view (see `view_axes`).
pub const VIEW: &str = "\
fn sb_view_right() -> vec3<f32> { return sb_view_axes.right.xyz; }
fn sb_view_up() -> vec3<f32> { return sb_view_axes.up.xyz; }
fn sb_view_forward() -> vec3<f32> { return sb_view_axes.forward.xyz; }
";

/// Thrown particles. The maths of the first explosion recipes, kept
/// expression for expression: linear air drag, one damped bounce off a
/// plane, then rest. Do not reorder or "simplify" it; results are compared
/// bit for bit.
pub const TRAJECTORY: &str = "\
// Linear air drag: light flakes reach terminal speed quickly, chunks carry through.
fn sb_drift(p0: vec3<f32>, v0: vec3<f32>, drag: f32, t: f32) -> vec3<f32> {
    let terminal = vec3(0.0, -SB_GRAVITY / drag, 0.0);
    return p0 + terminal * t + (v0 - terminal) * (1.0 - exp(-drag * t)) / drag;
}
fn sb_drift_velocity(v0: vec3<f32>, drag: f32, t: f32) -> vec3<f32> {
    let terminal = vec3(0.0, -SB_GRAVITY / drag, 0.0);
    return terminal + (v0 - terminal) * exp(-drag * t);
}
// When the falling arc reaches `ground`. Height is concave in time, so Newton's method
// started past the apex converges from above the root.
fn sb_landing(p0: vec3<f32>, v0: vec3<f32>, drag: f32, ground: f32) -> f32 {
    let g = SB_GRAVITY / drag;
    let apex = select(0.0, log((v0.y + g) / g) / drag, v0.y > 0.0);
    let vy = max(v0.y, 0.0);
    var t = max((vy + sqrt(vy * vy + 2.0 * SB_GRAVITY * max(p0.y - ground, 0.0))) / SB_GRAVITY, apex + 0.001);
    for (var i = 0; i < 10; i++) {
        t -= (sb_drift(p0, v0, drag, t).y - ground) / min(sb_drift_velocity(v0, drag, t).y, -1e-3);
    }
    return max(t, 0.0);
}
// A thrown particle: one damped bounce off the ground plane, then rest.
// `landed` is the time since coming to rest, or negative while airborne.
// `ground` at or below SB_NO_GROUND is free flight.
fn sb_flight(p0: vec3<f32>, v0: vec3<f32>, drag: f32, restitution: f32, ground: f32, t: f32) -> SbFlight {
    var f: SbFlight; f.landed = -1.0;
    let time = max(t, 0.0);
    if ground <= SB_NO_GROUND { f.p = sb_drift(p0, v0, drag, time); return f; }
    let start = vec3(p0.x, max(p0.y, ground), p0.z);
    let first = sb_landing(start, v0, drag, ground);
    if time < first { f.p = sb_drift(start, v0, drag, time); return f; }
    let hit = sb_drift(start, v0, drag, first);
    let impact = sb_drift_velocity(v0, drag, first);
    let bounce = vec3(impact.x * 0.45, -impact.y * restitution, impact.z * 0.45);
    let after = time - first;
    f.p = hit; f.landed = after;
    if bounce.y > 0.3 {
        let second = sb_landing(hit, bounce, drag, ground);
        if after < second {
            f.p = sb_drift(hit, bounce, drag, after); f.p.y = max(f.p.y, ground); f.landed = -1.0;
            return f;
        }
        f.p = sb_drift(hit, bounce, drag, second); f.landed = after - second;
    }
    f.p.y = ground;
    return f;
}
";

/// Writing states, compute programs only.
pub const WRITERS: &str = "\
fn sb_write(slot: u32, transform: mat4x4<f32>, color: vec4<f32>, params: vec4<f32>) {
    sb_particles[slot].transform = transform;
    sb_particles[slot].color = color;
    sb_particles[slot].params = params;
}
// Identity transform, zero colour and params. Draws skip a slot whose colour alpha is 0.
fn sb_hide(slot: u32) {
    sb_write(slot, mat4x4(vec4(1.0, 0.0, 0.0, 0.0), vec4(0.0, 1.0, 0.0, 0.0), vec4(0.0, 0.0, 1.0, 0.0),
        vec4(0.0, 0.0, 0.0, 1.0)), vec4(0.0), vec4(0.0));
}
";

/// The particle library as composed into every shader, without the
/// writers. Hashed by a test.
pub fn library() -> String {
    [TYPES, CONSTANTS, VIEW, TRAJECTORY].concat()
}

/// Wraps a binding's declaration for a composed shader.
fn extras_wgsl(options: &ProgramOptions) -> String {
    let mut text = String::new();
    for binding in &options.bindings {
        text.push_str(&binding.wgsl);
        if !binding.wgsl.ends_with('\n') {
            text.push('\n');
        }
    }
    text
}

fn hook_text(game: &Option<String>, default: &str) -> String {
    match game {
        Some(wgsl) => {
            if wgsl.ends_with('\n') {
                wgsl.clone()
            } else {
                format!("{wgsl}\n")
            }
        }
        None => default.to_owned(),
    }
}

/// The text of everything the base adds before a program's recipes or a
/// draw's own source (after the prelude).
fn body(
    out: &mut String,
    bindings: &str,
    extras: &ProgramOptions,
    slots: &ParticleSlots,
    hooks: &ParticleHooks,
    writers: bool,
) {
    out.push_str(TYPES);
    out.push_str(bindings);
    out.push_str(&extras_wgsl(extras));
    if !slots.wgsl.is_empty() {
        out.push_str(&slots.wgsl);
        if !slots.wgsl.ends_with('\n') {
            out.push('\n');
        }
    }
    out.push_str(CONSTANTS);
    out.push_str(&hook_text(&hooks.wind, DEFAULT_WIND));
    out.push_str(&hook_text(&hooks.ground, DEFAULT_GROUND));
    out.push_str(VIEW);
    out.push_str(TRAJECTORY);
    if writers {
        out.push_str(WRITERS);
    }
}

/// The compute program: prelude, library, the layout's constants, each
/// recipe in layout order, then the entry point `sb_main`.
///
/// The entry point runs one invocation per slot of each instance of the
/// dispatch: invocation `n` handles instance `first + n / slots` and local
/// slot `n % slots`, and writes state slot `instance.slots.x + local`. It
/// does nothing for local slots past `instance.slots.y`.
pub fn compose_program(
    prelude: &str,
    slots: &ParticleSlots,
    hooks: &ParticleHooks,
    options: &ProgramOptions,
    layout: &Layout,
    recipes: &[Recipe],
) -> Result<String> {
    ensure!(layout.slots() > 0, "The layout has no ranges");
    for (name, _) in layout.ranges() {
        ensure!(
            recipes.iter().any(|r| r.name == name),
            "Layout range `{name}` has no recipe"
        );
    }
    for (i, recipe) in recipes.iter().enumerate() {
        ensure!(
            layout.get(&recipe.name).is_some(),
            "Recipe `{}` matches no layout range",
            recipe.name
        );
        ensure!(
            !recipes[..i].iter().any(|r| r.name == recipe.name),
            "Recipe `{}` is given twice",
            recipe.name
        );
    }
    let mut out = String::from(prelude);
    body(&mut out, COMPUTE_BINDINGS, options, slots, hooks, true);
    out.push_str(&layout.wgsl());
    for (name, _) in layout.ranges() {
        let recipe = recipes
            .iter()
            .find(|r| r.name == name)
            .expect("checked above");
        let _ = writeln!(out, "// recipe `{name}`");
        out.push_str(&recipe.wgsl);
        if !recipe.wgsl.ends_with('\n') {
            out.push('\n');
        }
    }
    out.push_str(&entry_point(layout));
    Ok(out)
}

fn entry_point(layout: &Layout) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "@compute @workgroup_size({WORKGROUP_SIZE})");
    out.push_str("fn sb_main(@builtin(global_invocation_id) id: vec3<u32>) {\n");
    let _ = writeln!(out, "    let n = id.x + id.y * {ROW}u;");
    out.push_str("    if n >= sb_dispatch.count * SB_SLOTS_PER_INSTANCE { return; }\n");
    out.push_str("    let i = sb_instances[sb_dispatch.first + n / SB_SLOTS_PER_INSTANCE];\n");
    out.push_str("    let local = n % SB_SLOTS_PER_INSTANCE;\n");
    out.push_str("    if local >= i.slots.y { return; }\n");
    out.push_str("    let slot = i.slots.x + local;\n");
    let ranges: Vec<_> = layout.ranges().collect();
    let last = ranges.len() - 1;
    for (index, (name, _)) in ranges.iter().enumerate() {
        let upper = name.to_ascii_uppercase();
        let call = format!("{name}_update(i, local - {upper}_BASE, slot);");
        let test = format!("local < {upper}_BASE + {upper}_SLOTS");
        let _ = match (index, index == last) {
            (0, true) => writeln!(out, "    {call}"),
            (0, false) => writeln!(out, "    if {test} {{ {call} }}"),
            (_, true) => writeln!(out, "    else {{ {call} }}"),
            _ => writeln!(out, "    else if {test} {{ {call} }}"),
        };
    }
    out.push_str("}\n");
    out
}

/// One draw's shader: prelude, library, the draw's slot window and helpers,
/// then the game's `vs_<name>` and `fs_<name>`.
///
/// A draw instances `range.len()` slots per instance: the vertex shader's
/// `instance_index` `i` is `instance * range.len() + k`, where `instance`
/// indexes `sb_instances` (draws start at the first instance of their
/// batch, so `i` is already absolute) and `k` the draw's slot within it.
pub fn compose_draw(
    prelude: &str,
    slots: &ParticleSlots,
    hooks: &ParticleHooks,
    options: &ProgramOptions,
    draw: &DrawRecipe,
    program_slots: u32,
) -> Result<String> {
    compose_draw_for(prelude, slots, hooks, options, draw, program_slots, 1)
}

/// [`compose_draw`] for a view of `samples` samples, which a soft draw's
/// scene-depth texture type depends on (multisampled or not). Draws that are
/// not soft do not depend on it. A soft draw's `prelude` must include the
/// core's `Camera` module (`Prelude::camera_wgsl`).
pub fn compose_draw_for(
    prelude: &str,
    slots: &ParticleSlots,
    hooks: &ParticleHooks,
    options: &ProgramOptions,
    draw: &DrawRecipe,
    program_slots: u32,
    samples: u32,
) -> Result<String> {
    compose_draw_flavour(
        Flavour::Storage,
        prelude,
        slots,
        hooks,
        options,
        draw,
        program_slots,
        samples,
    )
}

/// Where a draw reads its states and instances from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flavour {
    /// Storage buffers (WebGPU).
    Storage,
    /// Data textures (the CPU path; WebGL2).
    Data,
    /// [`Flavour::Data`] where the scene depth comes as a float texture:
    /// naga cannot write a `textureLoad` of a depth texture as GLSL.
    DataFloatDepth,
}

/// [`compose_draw_for`] in either flavour.
#[allow(clippy::too_many_arguments)]
pub fn compose_draw_flavour(
    flavour: Flavour,
    prelude: &str,
    slots: &ParticleSlots,
    hooks: &ParticleHooks,
    options: &ProgramOptions,
    draw: &DrawRecipe,
    program_slots: u32,
    samples: u32,
) -> Result<String> {
    ensure!(
        draw.range.start < draw.range.end && draw.range.end <= program_slots,
        "Draw `{}` covers slots {:?}, outside the program's {program_slots}",
        draw.name,
        draw.range
    );
    let mut out = String::from(prelude);
    let bindings = match flavour {
        Flavour::Storage => RENDER_BINDINGS,
        Flavour::Data | Flavour::DataFloatDepth => DATA_BINDINGS,
    };
    body(&mut out, bindings, options, slots, hooks, false);
    match flavour {
        Flavour::Storage => {
            out.push_str(&draw_helpers(&draw.range));
            if draw.wgsl.contains("sb_load_") {
                out.push_str(STORAGE_LOADERS);
            }
        }
        Flavour::Data | Flavour::DataFloatDepth => {
            out.push_str(&data_draw_helpers(&draw.range));
        }
    }
    if let Some(soft) = draw.soft {
        ensure!(
            draw.blend != super::Blend::Opaque,
            "Draw `{}` is opaque and writes depth: only additive, alpha and smoke draws can be soft",
            draw.name
        );
        ensure!(
            soft.fade.is_finite() && soft.fade > 0.0,
            "Draw `{}` has a soft fade of {} m; it must be above zero",
            draw.name,
            soft.fade
        );
        if flavour == Flavour::DataFloatDepth {
            out.push_str(&float_depth_soft_helpers(soft.fade));
        } else {
            out.push_str(&soft_helpers(soft.fade, samples > 1));
        }
    }
    out.push_str(&draw.wgsl);
    if !draw.wgsl.ends_with('\n') {
        out.push('\n');
    }
    Ok(out)
}

/// The WGSL type of the scene depth for a view of `samples` samples: the one
/// the core's `ViewCtx::scene_depth_wgsl_type` names (`prepare` checks).
pub fn soft_depth_type(samples: u32) -> &'static str {
    if samples > 1 {
        "texture_depth_multisampled_2d"
    } else {
        "texture_depth_2d"
    }
}

/// What a soft draw gets (see [`super::Soft`]): the scene depth texture at
/// group 1 binding 3 and `sb_soft`. The core's `sb_linear_depth` and
/// `sb_depth_is_far` come from the prelude's `Camera` module.
pub fn soft_helpers(fade: f32, multisampled: bool) -> String {
    let texture = soft_depth_type(if multisampled { 2 } else { 1 });
    let mut out = String::new();
    let _ = writeln!(out, "@group(1) @binding(3) var sb_scene_depth: {texture};");
    let _ = writeln!(out, "const SB_SOFT_FADE: f32 = {fade:?};");
    out.push_str(
        "\
// 0 at the surface (or behind it), 1 at `fade` metres in front of it.
// Both depths are view distances (sb_linear_depth).
fn sb_soft_fade(particle_depth: f32, scene_depth: f32, fade: f32) -> f32 {
    return clamp((scene_depth - particle_depth) / fade, 0.0, 1.0);
}
// The fade for a fragment: pass its @builtin(position). Reads sample 0 of
// the scene depth at its pixel; 1 where nothing was drawn.
fn sb_soft(position: vec4<f32>) -> f32 {
    let scene = textureLoad(sb_scene_depth, vec2<i32>(position.xy), 0);
    if (sb_depth_is_far(scene)) {
        return 1.0;
    }
    return sb_soft_fade(sb_linear_depth(position.z), sb_linear_depth(scene), SB_SOFT_FADE);
}
",
    );
    out
}

/// [`soft_helpers`] reading a single-sample scene depth held in a float
/// texture (how the core hands it out on GL).
pub fn float_depth_soft_helpers(fade: f32) -> String {
    soft_helpers(fade, false)
        .replace(
            "var sb_scene_depth: texture_depth_2d;",
            "var sb_scene_depth: texture_2d<f32>;",
        )
        .replace(
            "vec2<i32>(position.xy), 0);",
            "vec2<i32>(position.xy), 0).x;",
        )
}

/// The window constants and helpers a draw's WGSL may use.
pub fn draw_helpers(range: &Range<u32>) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "const SB_DRAW_FIRST: u32 = {}u;", range.start);
    let _ = writeln!(
        out,
        "const SB_DRAW_SLOTS: u32 = {}u;",
        range.end - range.start
    );
    out.push_str(
        "\
fn sb_draw_instance(i: u32) -> SbInstance { return sb_instances[i / SB_DRAW_SLOTS]; }
fn sb_draw_local(i: u32) -> u32 { return i % SB_DRAW_SLOTS; }
// False for a slot past the instance's own count (instances may use fewer slots than the layout).
fn sb_draw_valid(i: u32) -> bool {
    return SB_DRAW_FIRST + i % SB_DRAW_SLOTS < sb_instances[i / SB_DRAW_SLOTS].slots.y;
}
fn sb_draw_slot(i: u32) -> u32 {
    return sb_instances[i / SB_DRAW_SLOTS].slots.x + SB_DRAW_FIRST + i % SB_DRAW_SLOTS;
}
fn sb_draw_state(i: u32) -> SbParticle { return sb_particles[sb_draw_slot(i)]; }
",
    );
    out
}

/// On wasm32 there is no naga (the browser's WebGPU validates when the
/// module is created), so this accepts everything.
#[cfg(target_arch = "wasm32")]
pub fn validate(_source: &str) -> Result<()> {
    Ok(())
}

/// Parses and validates WGSL with the same front end and validator wgpu
/// uses, with no optional capabilities (what every WebGPU browser has).
/// The error names the line.
#[cfg(not(target_arch = "wasm32"))]
pub fn validate(source: &str) -> Result<()> {
    use anyhow::Context as _;
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .map_err(|e| anyhow::anyhow!("{}", e.emit_to_string(source)))
        .context("WGSL syntax")?;
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|e| anyhow::anyhow!("{}", e.emit_to_string(source)))
    .context("WGSL validation")?;
    Ok(())
}

/// FNV-1a over bytes: a stable fingerprint of generated text, for the
/// tests that guard it against accidental change.
pub fn fingerprint(text: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}
