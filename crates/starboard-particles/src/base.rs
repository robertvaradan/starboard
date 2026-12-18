//! States, slot layout and allocation, recipe programs, draws and smoke.
//!
//! WGSL contract (composed into every particle shader):
//!
//! ```wgsl
//! // 96 bytes per slot; the recipe decides what color and params mean.
//! struct SbParticle { transform: mat4x4<f32>, color: vec4<f32>, params: vec4<f32> };
//! // One per burst or emitter, written by the CPU each frame.
//! struct SbInstance {
//!     transform: mat4x4<f32>,
//!     time: vec4<f32>,     // age or clock (s), kind, flags, dt (s) this frame
//!     motion: vec4<f32>,   // velocity xyz, ground plane y
//!     slots: vec4<u32>,    // first state slot, slot count, 0, 0
//!     params: array<vec4<f32>, 2>,  // the game's
//! };
//! @group(1) @binding(0) var<storage, read_write> sb_particles: array<SbParticle>;
//! @group(1) @binding(1) var<storage, read> sb_instances: array<SbInstance>;
//! // binding 2: reserved for continuous emitters (`sb_emitters`).
//! ```
//!
//! Dispatch: a program runs one invocation per slot of each instance it is
//! given, `instances × Layout::slots()` in all. Invocation `i` handles
//! instance `i / slots()` and local slot `i % slots()`, and writes state
//! slot `instance.slots.x + local`. An instance's `slots.x` is the start of
//! a range from the `SlotAllocator`; it stays put while the instance lives,
//! so ranges survive other instances being removed. One-shot bursts get a
//! range each when spawned; continuous emitters keep theirs until removed.
//!
//! ```wgsl
//! fn sb_write(slot: u32, transform: mat4x4<f32>, color: vec4<f32>, params: vec4<f32>)
//! fn sb_hide(slot: u32)   // zero scale; drawn but covers nothing
//! // Thrown particles: linear drag, one damped bounce off a plane, then rest.
//! fn sb_drift(p0: vec3<f32>, v0: vec3<f32>, drag: f32, t: f32) -> vec3<f32>
//! fn sb_landing(p0: vec3<f32>, v0: vec3<f32>, drag: f32, ground: f32) -> f32
//! fn sb_flight(p0: vec3<f32>, v0: vec3<f32>, drag: f32, restitution: f32,
//!              ground: f32, t: f32) -> SbFlight
//! // Hooks the game may replace (defaults: no wind, no ground):
//! fn sb_wind(p: vec3<f32>, t: f32) -> vec3<f32>
//! fn sb_ground(xz: vec2<f32>) -> f32
//! ```
//!
//! A recipe named `smoke` defines `fn smoke_update(i: SbInstance, local: u32, slot: u32)`.
//! Generated per program: `const SMOKE_BASE: u32`, `const SMOKE_SLOTS: u32`,
//! `const SB_SLOTS_PER_INSTANCE: u32`, and the entry point dispatching each
//! slot to its recipe.
use anyhow::Result;
use std::ops::Range;

/// Bytes per particle state (`SbParticle`).
pub const STATE_BYTES: u64 = 96;

/// Named slot ranges within one instance, the only place counts are written.
#[derive(Clone, Debug, Default)]
pub struct Layout {
    ranges: Vec<(String, Range<u32>)>,
}
impl Layout {
    /// Appends `slots` slots named `name` (a WGSL identifier).
    pub fn add(&mut self, name: &str, slots: u32) -> Range<u32> {
        todo!()
    }
    pub fn get(&self, name: &str) -> Option<Range<u32>> {
        todo!()
    }
    pub fn slots(&self) -> u32 {
        todo!()
    }
    /// `const <NAME>_BASE`, `const <NAME>_SLOTS`, `SB_SLOTS_PER_INSTANCE`.
    pub fn wgsl(&self) -> String {
        todo!()
    }
}

/// Hands out ranges of one large state buffer (emitters that come and go).
pub struct SlotAllocator {
    _private: (),
}
impl SlotAllocator {
    pub fn new(capacity: u32) -> Self {
        todo!()
    }
    pub fn allocate(&mut self, slots: u32) -> Option<Range<u32>> {
        todo!()
    }
    pub fn free(&mut self, range: Range<u32>) {
        todo!()
    }
}

/// The game's resources for particle shaders (wind texture, heightmap),
/// at group 2. Declared like [`starboard_render::GameSlots`].
#[derive(Clone, Debug, Default)]
pub struct ParticleSlots {
    pub entries: Vec<wgpu::BindGroupLayoutEntry>,
    pub wgsl: String,
}

/// The game's WGSL for one compute program.
#[derive(Clone, Debug)]
pub struct Recipe {
    /// Matches a [`Layout`] range; defines `fn <name>_update(...)`.
    pub name: String,
    pub wgsl: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    /// Writes depth.
    Opaque,
    /// Adds light; tests depth, never writes it.
    Additive,
    /// Weighted blended transparency into [`WeightedBlend`]; order-free.
    Smoke,
}

/// One instanced draw: a mesh per slot of a layout range.
pub struct DrawRecipe {
    pub name: String,
    /// Vertex buffer layouts of the mesh; vertex shader reads the slot's
    /// state from `sb_particles` (storage in the vertex stage: core WebGPU).
    pub vertex_layouts: Vec<wgpu::VertexBufferLayout<'static>>,
    /// Defines `vs_<name>` and `fs_<name>`.
    pub wgsl: String,
    pub blend: Blend,
    pub stage: starboard_render::Stage,
}

/// Particle states, programs and draws for one view. A RenderFeature.
pub struct Particles {
    _private: (),
}
impl Particles {
    pub fn new(
        view: &starboard_render::ViewCtx<'_>,
        capacity: u32,
        slots: ParticleSlots,
        hooks: &starboard_render::wgsl::Hooks,
    ) -> Result<Self> {
        todo!()
    }
    /// A compute program over `instances × layout.slots()` slots.
    pub fn add_program(&mut self, layout: &Layout, recipes: &[Recipe]) -> Result<ProgramId> {
        todo!()
    }
    pub fn add_draw(&mut self, program: ProgramId, draw: DrawRecipe, mesh: Mesh) -> Result<()> {
        todo!()
    }
    pub fn set_slots(&mut self, entries: &[wgpu::BindGroupEntry<'_>]) -> Result<()> {
        todo!()
    }
    /// Smoke drawn this frame, for [`SmokeResolve`].
    pub fn has_smoke(&self) -> bool {
        todo!()
    }
}
impl starboard_render::RenderFeature for Particles {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProgramId(pub(crate) u32);

pub struct Mesh {
    pub vertices: wgpu::Buffer,
    pub indices: Option<(wgpu::Buffer, wgpu::IndexFormat)>,
    pub count: u32,
}

/// Accumulation targets for [`Blend::Smoke`], sized and sampled like the
/// view. Resolved over the scene by [`SmokeResolve`], an in-place post step
/// that needs the view's `store_depth`.
pub struct WeightedBlend {
    _private: (),
}
pub struct SmokeResolve {
    _private: (),
}
impl starboard_render::post::PostStep for SmokeResolve {
    fn in_place(&self) -> bool {
        true
    }
    fn resize(&mut self, setup: &starboard_render::post::PostSetup<'_>) -> Result<()> {
        todo!()
    }
    fn encode(&mut self, ctx: &mut starboard_render::post::PostCtx<'_>) -> Result<()> {
        todo!()
    }
}
