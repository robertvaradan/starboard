//! Emitters that run all the time: wisps rising from a crack, dust drifting
//! along the ground in the wind, a vent that puffs on a timetable.
//!
//! Two modes, chosen per emitter:
//! - **Looping**: stateless. Every slot respawns on a fixed cycle, so a
//!   slot's state is a pure function of absolute time: seekable, replayable,
//!   nothing kept between frames. Constant rate only. Wind is sampled once
//!   at the spawn point and applied as drift.
//! - **Simulated**: a ring of slots kept between frames. The CPU counts how
//!   many particles are due this frame from the [`Rate`] (constant, keyed
//!   by time, or set every frame) and the GPU spawns them over the oldest
//!   slots, then steps every live one through `sb_wind` and `sb_ground`.
//!   Not seekable: [`Emitters::reset`] empties it.
//!
//! Bursts on a timetable reuse the one-shot pool: a [`Schedule`] says
//! which of the game's bursts are due between two times (or alive at a
//! time, after a seek), and the game spawns them as one-shot bursts.
//!
//! Each emitter owns a fixed slot budget, taken from the base's
//! `SlotAllocator` when it is added and given back when it is removed; it
//! never draws more. Emitters run starboard's standard recipe
//! ([`recipe`]) or a game recipe built on the same WGSL helpers.
//!
//! WGSL composed into continuous programs. They add one binding to the
//! base's group 1: binding 2, `sb_emitters`, one entry per emitter, written
//! by [`Emitters::upload`]. Each emitter's `SbInstance` carries its
//! placement (`transform`), the clock (`time.x`) and this frame's step
//! (`time.w`, simulated only).
//!
//! ```wgsl
//! struct SbEmitter {
//!     shape: vec4<f32>,          // kind (0 point, 1 disc, 2 box, 3 line), extents xyz
//!     velocity: vec4<f32>,       // emitter-space velocity xyz (m/s), cone half-angle
//!     life: vec4<f32>,           // lifetime min, max (s), drag towards the wind (1/s), ground clearance (m, any sign; used when SB_EMIT_GROUND is set)
//!     spawn: vec4<u32>,          // looping: slots in use, cycle seed; simulated: head, count due, spawned so far
//!     mode: vec4<u32>,           // mode (0 looping, 1 simulated), fog kind, 0, 0
//!     size: vec4<f32>,           // up to four sizes (m) over life
//!     size_at: vec4<f32>,        // their life fractions, rising
//!     color: array<vec4<f32>, 4>,// up to four linear rgba over life
//!     color_at: vec4<f32>,
//!     counts: vec4<u32>,         // size keys, colour keys, flags (SB_EMIT_*), 0
//! };
//! const SB_EMIT_GROUND: u32 = 1u; // counts.z: keep particles life.w above sb_ground
//! // The emitter's state slots and budget are its SbInstance.slots (first,
//! // count): the one source, kept by SlotAllocator.
//! @group(1) @binding(2) var<storage, read> sb_emitters: array<SbEmitter>;
//!
//! // A spawn point in emitter space from a seed (uniform over the shape).
//! fn sb_spawn_point(e: SbEmitter, seed: u32) -> vec3<f32>
//! // A start velocity in emitter space: `velocity` turned within the cone.
//! fn sb_spawn_velocity(e: SbEmitter, seed: u32) -> vec3<f32>
//! // Looping: this slot's age and life at time t, and the cycle it is in
//! // (age < 0: the slot is between lives and draws nothing).
//! fn sb_loop_age(e: SbEmitter, local: u32, t: f32) -> vec3<f32>
//! // Keys over a life fraction in 0..1, linear between keys.
//! fn sb_size_over_life(e: SbEmitter, life: f32) -> f32
//! fn sb_color_over_life(e: SbEmitter, life: f32) -> vec4<f32>
//! ```
//!
//! The standard recipe writes, per slot: `transform` (placement and
//! size), `color` (over life, linear) and `params` = (age, lifetime,
//! `bitcast<f32>(fog kind)`, emitter index). Dead or waiting slots are
//! hidden with `sb_hide`. Any [`crate::base::DrawRecipe`] can draw them;
//! [`billboard`] is a ready one: hard-edged, depth-tested, lit through
//! `sb_light` (or not) and fogged through `sb_fog` with the emitter's kind
//! (`SB_PARTICLE` unless the game gives its own).
use crate::base::{Blend, DrawRecipe, Mesh, Particles, ProgramId, Recipe};
use anyhow::Result;
use glam::{Quat, Vec3, Vec4};

/// Where particles appear, in emitter space (placed by the emitter's
/// position and orientation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Point,
    /// In the XZ plane, centred.
    Disc {
        radius: f32,
    },
    /// Centred.
    Box {
        half_extents: Vec3,
    },
    /// Along X, centred.
    Line {
        length: f32,
    },
}

/// Particles per second.
#[derive(Clone, Debug, PartialEq)]
pub enum Rate {
    Constant(f32),
    /// (time in seconds, rate) keys, linear between, held past the ends;
    /// repeated every `period` seconds when given. Simulated mode only.
    Keys {
        keys: Vec<(f32, f32)>,
        period: Option<f32>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Looping,
    Simulated,
}

/// Up to four (life fraction, value) keys, rising, linear between.
#[derive(Clone, Debug, PartialEq)]
pub struct OverLife<T>(pub Vec<(f32, T)>);
impl<T: Copy> OverLife<T> {
    /// The same value all life.
    pub fn constant(value: T) -> Self {
        todo!()
    }
}

/// One emitter, as the game describes it.
#[derive(Clone, Debug, PartialEq)]
pub struct EmitterDesc {
    pub mode: Mode,
    pub shape: Shape,
    pub rate: Rate,
    /// Each particle lives a random time in this range, seconds.
    pub lifetime: [f32; 2],
    /// Start velocity in emitter space, m/s.
    pub velocity: Vec3,
    /// Start directions spread within this cone around `velocity`, radians.
    pub spread: f32,
    /// How fast particles take on the wind's velocity (`sb_wind`), per
    /// second; 0 ignores the wind.
    pub drag: f32,
    /// Keep particles at least this high above `sb_ground`, metres; None
    /// ignores the ground.
    pub ground: Option<f32>,
    /// Size in metres over life.
    pub size: OverLife<f32>,
    /// Linear rgba over life. Alpha is used by additive and smoke draws.
    pub color: OverLife<Vec4>,
    /// Most slots this emitter may use. Looping uses
    /// `min(budget, ceil(rate × lifetime max))`; simulated overwrites its
    /// oldest particles when the rate outruns the budget.
    pub budget: u32,
    /// Passed to `sb_fog` and `sb_light`: `SB_PARTICLE`, or a game kind (16+).
    pub kind: u32,
    /// Varies the random streams between otherwise equal emitters.
    pub seed: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EmitterId(pub(crate) u32);

/// The continuous emitters of one [`Particles`]. Emitters are added and
/// removed at any time; each one's state slots stay put while it lives.
pub struct Emitters {
    _private: (),
}
impl Emitters {
    /// At most `capacity` emitters (the size of `sb_emitters`).
    pub fn new(particles: &mut Particles, capacity: u32) -> Result<Self> {
        todo!()
    }
    /// Takes `desc.budget` slots and places the emitter. Fails when the
    /// slots or emitter capacity run out, or `desc` is invalid (over four
    /// keys, a keyed rate in looping mode, a bad range).
    pub fn add(
        &mut self,
        program: ProgramId,
        desc: EmitterDesc,
        position: Vec3,
        orientation: Quat,
    ) -> Result<EmitterId> {
        todo!()
    }
    /// Gives the emitter's slots back at once; its particles vanish.
    pub fn remove(&mut self, id: EmitterId) {
        todo!()
    }
    pub fn set_placement(&mut self, id: EmitterId, position: Vec3, orientation: Quat) {
        todo!()
    }
    /// Simulated: replaces the rate from the next [`Self::advance`]. A game
    /// scripting the rate itself sets `Rate::Constant` every frame.
    pub fn set_rate(&mut self, id: EmitterId, rate: Rate) {
        todo!()
    }
    /// Off: no new particles; live ones finish their lives.
    pub fn set_enabled(&mut self, id: EmitterId, on: bool) {
        todo!()
    }
    /// `time`: the game's clock, seconds (looping emitters are a function
    /// of it, so a jump is a seek). `dt`: seconds simulated this frame
    /// (0 while paused); spawn counts accumulate from it.
    pub fn advance(&mut self, time: f32, dt: f32) {
        todo!()
    }
    /// Empties every simulated emitter; looping ones are unaffected.
    pub fn reset(&mut self) {
        todo!()
    }
    /// Writes this frame's emitters and instances. One buffer write each.
    pub fn upload(&self, particles: &mut Particles, queue: &wgpu::Queue) -> Result<()> {
        todo!()
    }
}

/// Starboard's standard continuous recipe named `name`, for
/// [`Particles::add_program`]: spawns, moves and ages each emitter's slots
/// as [`EmitterDesc`] says. The program's layout is one range of the same
/// name; its slot count is the largest budget any of its emitters may ask.
pub fn recipe(name: &str) -> Recipe {
    todo!()
}

/// A ready draw for the standard recipe's slots: a camera-facing square of
/// the particle's size and colour. `lit`: shaded by `sb_light` with the
/// normal towards the eye; otherwise the colour is the light it gives.
/// Always fogged by `sb_fog` with the slot's kind. Returns the draw and its
/// four-corner mesh.
pub fn billboard(
    device: &wgpu::Device,
    name: &str,
    blend: Blend,
    stage: starboard_render::Stage,
    lit: bool,
) -> (DrawRecipe, Mesh) {
    todo!()
}

/// Entries due on a timetable: `(offset, entry)` pairs within each period.
/// The entries are the game's (for example one-shot bursts).
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule<T> {
    /// Seconds per cycle; None runs the entries once from time 0.
    pub period: Option<f32>,
    /// Offsets in seconds from the start of a cycle, rising.
    pub entries: Vec<(f32, T)>,
}
impl<T> Schedule<T> {
    /// Indices of the entries whose time falls in `(from, to]`, oldest
    /// first, every cycle crossed included (appended to `out`).
    pub fn due(&self, from: f32, to: f32, out: &mut Vec<usize>) {
        todo!()
    }
    /// Entries alive at `time`, with their ages, given how long each lasts:
    /// what to respawn after a seek (appended to `out` as (index, age)).
    pub fn alive(&self, time: f32, duration: impl Fn(&T) -> f32, out: &mut Vec<(usize, f32)>) {
        todo!()
    }
}
