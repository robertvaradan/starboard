//! States, slot layout and allocation, recipe programs, draws and smoke.
//!
//! WGSL contract (composed into every particle shader):
//!
//! ```wgsl
//! // 96 bytes per slot; the recipe decides what color and params mean.
//! struct SbParticle { transform: mat4x4<f32>, color: vec4<f32>, params: vec4<f32> };
//! // One per burst or emitter, written by the CPU each frame (144 bytes).
//! struct SbInstance {
//!     transform: mat4x4<f32>,
//!     time: vec4<f32>,     // age or clock (s), kind, flags, dt (s) this frame
//!     motion: vec4<f32>,   // velocity xyz, ground plane y
//!     slots: vec4<u32>,    // first state slot, slots in use, 0, 0
//!     params: array<vec4<f32>, 2>,  // the game's
//! };
//! @group(1) @binding(0) var<storage, read_write> sb_particles: array<SbParticle>; // read in draws
//! @group(1) @binding(1) var<storage, read> sb_instances: array<SbInstance>;
//! // binding 2: reserved for continuous emitters (`sb_emitters`).
//! // binding 3: the compute dispatch window (generated code only).
//! // bindings 4..: a program's or draw's own buffers (`ProgramOptions`).
//! ```
//!
//! On the CPU path (`docs/cpu-path.md`) a draw has no storage buffers; it
//! reads the same states through `sb_draw_state`, or `sb_load_particle(slot)`
//! and `sb_load_instance(index)`, which exist on both paths.
//!
//! Dispatch: a program runs one invocation per slot of each instance it is
//! given, `instances × Layout::slots()` in all. Invocation `i` handles
//! instance `i / slots()` and local slot `i % slots()`, and writes state
//! slot `instance.slots.x + local`. An instance's `slots.x` is the start of
//! a range from the `SlotAllocator`; it stays put while the instance lives,
//! so ranges survive other instances being removed. Continuous emitters
//! keep theirs until removed; one-shot bursts take the next free position
//! of their program's region each frame (see `crate::oneshot`). Local slots
//! at or past `instance.slots.y` are skipped, so an instance may use fewer
//! slots than the layout has.
//!
//! ```wgsl
//! fn sb_write(slot: u32, transform: mat4x4<f32>, color: vec4<f32>, params: vec4<f32>)
//! // Identity transform, zero colour and params. Draws skip colour alpha 0.
//! fn sb_hide(slot: u32)
//! // Thrown particles: linear drag, one damped bounce off a plane, then rest.
//! fn sb_drift(p0: vec3<f32>, v0: vec3<f32>, drag: f32, t: f32) -> vec3<f32>
//! fn sb_landing(p0: vec3<f32>, v0: vec3<f32>, drag: f32, ground: f32) -> f32
//! fn sb_flight(p0: vec3<f32>, v0: vec3<f32>, drag: f32, restitution: f32,
//!              ground: f32, t: f32) -> SbFlight   // ground <= SB_NO_GROUND: free flight
//! // Hooks the game may replace (defaults: no wind, no ground):
//! fn sb_wind(p: vec3<f32>, t: f32) -> vec3<f32>
//! fn sb_ground(xz: vec2<f32>) -> f32
//! ```
//!
//! A recipe named `smoke` defines `fn smoke_update(i: SbInstance, local: u32, slot: u32)`:
//! `local` counts from the start of its own range, `slot` is the state slot
//! to write. Generated per program: `const SMOKE_BASE: u32`, `const
//! SMOKE_SLOTS: u32`, `const SB_SLOTS_PER_INSTANCE: u32`, and the entry
//! point `sb_main` dispatching each slot to its recipe.
//!
//! A draw instances the slots of one local range. Its vertex shader gets
//! `SB_DRAW_FIRST`, `SB_DRAW_SLOTS` and the helpers `sb_draw_instance(i)`,
//! `sb_draw_local(i)`, `sb_draw_slot(i)`, `sb_draw_state(i)` and
//! `sb_draw_valid(i)` for its `@builtin(instance_index)` `i`.
//!
//! # The view
//!
//! Group 0 is the render core's: particle WGSL is composed through the
//! core's `compose` (see [`Prelude`]), so it sees `sb_frame`, `sb_lighting`,
//! the view's game slots and the hooks (`sb_fog(color, world, SB_PARTICLE)`,
//! `sb_light`). [`Particles`] is a `RenderFeature`: add it to the view, queue
//! instances before the frame, and the view's frame runs the programs at
//! `Stage::Compute` and draws at the stages the draws name. The camera basis
//! (`sb_view_right()`, `sb_view_up()`, `sb_view_forward()`) is the base's
//! own uniform, written in `prepare`.
//!
//! # Soft particles
//!
//! A draw may opt in to fading by the gap between its depth and the
//! scene's ([`DrawRecipe::soft`], see [`Soft`]): `sb_soft(position)` in its
//! fragment shader gives a factor from 0 at the surface it meets to 1 `fade`
//! metres in front, to multiply into its alpha. It is a pure function of the
//! particle's view depth, the scene's and the distance
//! ([`reference::soft_fade`] mirrors it), with the core's depth helpers, so
//! both depth conventions work; with MSAA it reads sample 0 of the scene
//! depth. No host work is needed: soft smoke reads the view's stored depth in
//! [`SmokeResolve`] (the view needs `store_depth`), and soft additive and
//! alpha draws read the depth the core hands pass B (`prepare` asks for it
//! on frames with such draws; they must be in `Stage::Refract` or
//! `Stage::Transparent`, which `add_draw` checks, and cost nothing when
//! there are none). [`Particles::set_scene_depth`] remains as an override. A
//! draw that does not opt in is unchanged, byte for byte.
mod alloc;
pub mod cpu;
mod gpu;
mod layout;
mod prelude;
pub mod reference;
mod smoke;
pub mod wgsl;

pub use alloc::SlotAllocator;
pub use cpu::{CpuBudget, CpuConfig, CpuHooks, CpuRecipe, CpuSlots, CpuStats, SbParticle};
pub use gpu::{Config, Particles, SbInstance, ViewSetup};
pub use layout::Layout;
pub use prelude::{GpuViewAxes, Prelude, view_axes};
pub use smoke::{SmokeResolve, WeightedBlend, resolve_wgsl};

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod gpu_tests;
#[cfg(test)]
mod text_tests;

/// Bytes per particle state (`SbParticle`).
pub const STATE_BYTES: u64 = 96;
/// Bytes per instance (`SbInstance`).
pub const INSTANCE_BYTES: u64 = 144;

/// The game's resources for particle shaders (wind texture, heightmap),
/// at group 2. Declared like [`starboard_render::GameSlots`]. Entries the
/// compute stage reads must be visible to it.
#[derive(Clone, Debug, Default)]
pub struct ParticleSlots {
    pub entries: Vec<wgpu::BindGroupLayoutEntry>,
    pub wgsl: String,
    /// The core's WGSL modules (noise, camera, transform, shadow) the
    /// particle shaders use.
    pub modules: Vec<starboard_render::wgsl::Module>,
}

/// The game's replacements for the particle hooks. `None` keeps the
/// default: no wind, no ground. A replacement defines the hook with the
/// documented signature and may read the declarations of
/// [`ParticleSlots::wgsl`].
#[derive(Clone, Debug, Default)]
pub struct ParticleHooks {
    /// `fn sb_wind(p: vec3<f32>, t: f32) -> vec3<f32>`: the air's velocity.
    pub wind: Option<String>,
    /// `fn sb_ground(xz: vec2<f32>) -> f32`: the ground's height;
    /// `SB_NO_GROUND` for none.
    pub ground: Option<String>,
}

/// The game's WGSL for one compute program.
#[derive(Clone, Debug)]
pub struct Recipe {
    /// Matches a [`Layout`] range; defines `fn <name>_update(...)`.
    pub name: String,
    pub wgsl: String,
}

/// A buffer a program or draw reads or writes besides starboard's: the
/// extension point for layers on the base (continuous emitters bind their
/// `sb_emitters` at group 1 binding 2).
#[derive(Clone, Debug)]
pub struct ProgramBinding {
    /// Group 1 binding: 2, or 4 and up (0, 1 and 3 are the base's).
    pub binding: u32,
    /// WGSL declaring it at `@group(1) @binding(binding)`, with the types
    /// it uses. Added after the base's own bindings, before the game's
    /// group-2 declarations.
    pub wgsl: String,
    pub buffer: wgpu::Buffer,
    /// Only `Uniform` and storage buffers; writable storage in compute
    /// programs only.
    pub ty: wgpu::BufferBindingType,
}

/// Extra bindings of one program or draw.
#[derive(Clone, Debug, Default)]
pub struct ProgramOptions {
    pub bindings: Vec<ProgramBinding>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    /// Writes depth.
    Opaque,
    /// Adds light (source alpha times colour); tests depth, never writes it.
    Additive,
    /// Ordinary alpha blending (over); tests depth, never writes it. For
    /// soft shadows and decals; order matters, unlike smoke.
    Alpha,
    /// Weighted blended transparency into [`WeightedBlend`]; order-free.
    Smoke,
}

/// One instanced draw: a mesh per slot of a layout range.
pub struct DrawRecipe {
    pub name: String,
    /// Vertex buffer layouts of the mesh; vertex shader reads the slot's
    /// state from `sb_particles` (storage in the vertex stage: core WebGPU).
    /// One layout: the mesh is one vertex buffer.
    pub vertex_layouts: Vec<wgpu::VertexBufferLayout<'static>>,
    /// Defines `vs_<name>` and `fs_<name>`. For [`Blend::Smoke`], `fs_<name>`
    /// returns two `vec4` at locations 0 (premultiplied accumulation) and 1
    /// (reveal; only `.r` is blended).
    pub wgsl: String,
    pub blend: Blend,
    pub stage: starboard_render::Stage,
    /// The local slots of the program's layout this draw instances (a
    /// [`Layout::get`] range, or part of one). `slots_per_instance =
    /// range.len()`.
    pub range: std::ops::Range<u32>,
    /// Faces to cull: the usual choice is `Some(Back)` for solid things and
    /// None for flat ones. [`DrawRecipe::new`] picks by blend mode.
    pub cull: Option<wgpu::Face>,
    /// Opt-in soft edges against the scene depth; see [`Soft`]. `None`
    /// (what [`DrawRecipe::new`] gives) changes nothing about the draw.
    pub soft: Option<Soft>,
}

/// Soft particles: the draw may fade by the gap between its own view depth
/// and the scene's, so steam and vapour show no hard line where they meet
/// the ground or a wall.
///
/// Set on a [`Blend::Additive`], [`Blend::Alpha`] or [`Blend::Smoke`] draw
/// (never one that writes depth). The draw's WGSL then has
/// `sb_soft(position: vec4<f32>) -> f32`, to be called in the fragment
/// shader with its `@builtin(position)`, and multiplied into its alpha:
///
/// ```text
/// fn sb_soft_fade(particle_depth: f32, scene_depth: f32, fade: f32) -> f32 {
///     return clamp((scene_depth - particle_depth) / fade, 0.0, 1.0);
/// }
/// ```
///
/// Depths are the core's `sb_linear_depth` (distance along the view axis,
/// in metres, for either depth convention), the scene's read from the scene
/// depth texture at the fragment's pixel (sample 0 with MSAA). Where nothing
/// was drawn (`sb_depth_is_far`) the fade is 1. [`reference::soft_fade`]
/// is the CPU mirror.
///
/// The scene depth is bound at group 1 binding 3 of a soft draw. Smoke gets
/// it from the view's stored depth (needs `store_depth`, as smoke does
/// anyway). Additive and alpha draws in `Stage::Refract` or
/// `Stage::Transparent` get the depth the core copies for pass B, which
/// [`Particles`] asks for in `prepare` on frames with such draws; the host
/// can override it with [`Particles::set_scene_depth`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Soft {
    /// Metres over which the particle fades in from the surface it meets:
    /// fully faded at the surface, fully visible `fade` metres in front.
    pub fade: f32,
}
impl DrawRecipe {
    /// A draw with the usual culling for its blend mode: back faces of
    /// opaque and smoke draws, nothing for additive and alpha.
    pub fn new(
        name: &str,
        vertex_layouts: Vec<wgpu::VertexBufferLayout<'static>>,
        wgsl: &str,
        blend: Blend,
        stage: starboard_render::Stage,
        range: std::ops::Range<u32>,
    ) -> Self {
        Self {
            name: name.to_owned(),
            vertex_layouts,
            wgsl: wgsl.to_owned(),
            blend,
            stage,
            range,
            cull: match blend {
                Blend::Opaque | Blend::Smoke => Some(wgpu::Face::Back),
                Blend::Additive | Blend::Alpha => None,
            },
            soft: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ProgramId(pub(crate) u32);

pub struct Mesh {
    pub vertices: wgpu::Buffer,
    pub indices: Option<(wgpu::Buffer, wgpu::IndexFormat)>,
    pub count: u32,
}
