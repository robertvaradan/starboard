//! Emitters that run all the time: wisps rising from a crack, dust drifting
//! along the ground in the wind, a vent that puffs on a timetable.
//!
//! Two modes, chosen per emitter:
//! - **Looping**: stateless. Every slot respawns on a fixed cycle, so a
//!   slot's state is a pure function of absolute time: seekable, replayable,
//!   nothing kept between frames. Constant rate only. Wind is sampled once
//!   at the spawn point and applied as drift. Particles follow the emitter's
//!   placement (move the emitter and they all move with it).
//! - **Simulated**: a ring of slots kept between frames. The CPU counts how
//!   many particles are due this frame from the [`Rate`] (constant, keyed
//!   by time, or set every frame) and the GPU spawns them over the oldest
//!   slots, then steps every live one through `sb_wind` and `sb_ground`.
//!   Particles keep their place in the world when the emitter moves. Not
//!   seekable: [`Emitters::reset`] empties it.
//!
//! Bursts on a timetable reuse the one-shot pool: a [`Schedule`] says
//! which of the game's bursts are due between two times (or alive at a
//! time, after a seek), and the game spawns them as one-shot bursts. The
//! schedule knows nothing of the one-shot layer.
//!
//! Each emitter owns a fixed slot budget, taken from the base's
//! `SlotAllocator` when it is added and given back when it is removed; it
//! never draws more. Emitters run starboard's standard recipe
//! ([`recipe`]) or a game recipe built on the same WGSL helpers.
//!
//! # Using it
//!
//! ```ignore
//! let mut emitters = Emitters::new(&device, &particles, 64)?;
//! // One program per recipe; its slots are the most any one emitter takes.
//! let program = emitters.add_program(&mut particles, "wisp", 128)?;
//! let (draw, mesh) = billboard(&device, "wisp", Blend::Smoke, Stage::Transparent, true, 128);
//! particles.add_draw(program, draw, mesh)?;
//! let id = emitters.add(&mut particles, program, desc, position, orientation)?;
//! // Every frame, before the view renders:
//! emitters.advance(game_time, dt);
//! emitters.upload(&mut particles, &queue)?;
//! ```
//!
//! # WGSL
//!
//! A program built with [`Emitters::options`] (or [`Emitters::add_program`])
//! gets two more bindings in the base's group 1: binding 2, `sb_emitters`,
//! one `SbEmitter` per emitter written by [`Emitters::upload`], and binding
//! 5, `sb_motion`, two `vec4` per state slot for each simulated particle:
//! its drag velocity and serial, then the velocity it has gathered from the
//! acceleration and the age at which it landed (-1: not yet).
//! The helpers below come with binding 2. Each emitter's `SbInstance`
//! carries its placement (`transform`), the clock (`time.x`), this frame's
//! step (`time.w`, simulated only) and its index into `sb_emitters`
//! (`slots.z`).
//!
//! ```wgsl
//! struct SbEmitter {
//!     shape: vec4<f32>,          // kind (0 point, 1 disc, 2 box, 3 line), then radius | half extents | half length
//!     velocity: vec4<f32>,       // emitter-space velocity xyz (m/s), cone half-angle
//!     axis: vec4<f32>,           // the velocity's unit direction (0 when still), its speed
//!     life: vec4<f32>,           // aging rates 1/max life and 1/min life (1/s), drag (1/s), ground clearance (m, any sign; used when SB_EMIT_GROUND is set)
//!     timing: vec4<f32>,         // looping cycle period (s), cos(half-angle), spawn window start, end (the game's clock)
//!     recip: vec4<f32>,          // 1/period, 1/slots in use, 1/particles due this frame (simulated), 0
//!     spawn: vec4<u32>,          // seed, slots in use, ring head and particles due this frame (simulated)
//!     mode: vec4<u32>,           // mode (0 looping, 1 simulated), fog kind, particles spawned so far (simulated), ground hit (SB_HIT_*)
//!     size: array<f32, 8>,       // up to eight sizes (m) over life
//!     size_at: array<f32, 8>,    // their life fractions, rising
//!     size_inv: array<f32, 8>,   // 1 / (size_at[k+1] - size_at[k])
//!     color: array<vec4<f32>, 8>,// up to eight linear rgba over life (alpha is the w of the same track)
//!     color_at: array<f32, 8>,
//!     color_inv: array<f32, 8>,  // the same for colour
//!     counts: vec4<u32>,         // size keys, colour keys, flags (SB_EMIT_*), 0
//!     accel: vec4<f32>,          // acceleration xyz (m/s², world space), 0
//!     hit: vec4<f32>,            // ground friction (1/s), 1 / fade seconds (0: none), spawn offset above the ground (SB_EMIT_SNAP), 0
//! };
//! const SB_EMIT_GROUND: u32 = 1u; // counts.z: keep particles life.w above sb_ground
//! const SB_EMIT_RESET: u32 = 2u;  // counts.z: simulated slots start empty this frame
//! const SB_EMIT_ACCEL: u32 = 4u;  // counts.z: accel is not zero
//! const SB_EMIT_SNAP: u32 = 8u;   // counts.z: spawn points follow sb_ground
//! const SB_HIT_KEEP: u32 = 0u;    // mode.w: the position is held above the ground, nothing else
//! const SB_HIT_SETTLE: u32 = 1u;  // mode.w: rest, lose the vertical velocity, skid, fade
//! const SB_HIT_KILL: u32 = 2u;    // mode.w: end at the ground
//! // The emitter's state slots and budget are its SbInstance.slots (first,
//! // count): the one source, kept by SlotAllocator.
//! @group(1) @binding(2) var<storage, read> sb_emitters: array<SbEmitter>;
//!
//! // Random streams: integer hashing, the same bits on every machine.
//! fn sb_rng_key(a: u32, b: u32, c: u32) -> u32          // a stream from three numbers
//! fn sb_rng(key: u32, k: u32) -> f32                    // its k-th number, [0, 1), 24 bits
//! fn sb_rng_sym(key: u32, k: u32) -> f32                // [-1, 1), 12 bits
//! fn sb_unit_disc(key: u32, first: u32) -> vec3<f32>    // (x, y, x² + y²) uniform in the unit disc
//! fn sb_loop_key(e: SbEmitter, local: u32, cycle: f32) -> u32  // a looping particle's stream
//! fn sb_sim_key(e: SbEmitter, serial: u32) -> u32              // a simulated particle's
//! // Numbers below SB_STREAM_FREE (64) are the standard recipe's; use 64 and up.
//!
//! // A spawn point in emitter space from a particle's key (uniform over the shape).
//! fn sb_spawn_point(e: SbEmitter, key: u32) -> vec3<f32>
//! // A start velocity in emitter space: `velocity` turned within the cone.
//! fn sb_spawn_velocity(e: SbEmitter, key: u32) -> vec3<f32>
//! // A particle's aging rate (1 / its lifetime): uniform between the two
//! // rates in `life`, so lifetimes are weighted towards the short end.
//! fn sb_particle_rate(e: SbEmitter, key: u32) -> f32
//! // Looping: this slot's age, aging rate at time t, and the cycle it is in
//! // (age < 0: the slot is between lives and draws nothing).
//! fn sb_loop_age(e: SbEmitter, local: u32, t: f32) -> vec3<f32>
//! // Keys over a life fraction in 0..1, linear between keys.
//! fn sb_size_over_life(e: SbEmitter, life: f32) -> f32
//! fn sb_color_over_life(e: SbEmitter, life: f32) -> vec4<f32>
//! // Carried by the air: velocity relaxes towards the wind w.
//! fn sb_drag_move(p, v, w: vec3<f32>, drag, t: f32) -> vec3<f32>
//! fn sb_drag_velocity(v, w: vec3<f32>, drag, t: f32) -> vec3<f32>
//! fn sb_clear_ground(p: vec3<f32>, e: SbEmitter) -> vec3<f32>
//! // The constant acceleration: where it moves a particle in t seconds (g: the
//! // velocity it has gathered; 0 from rest). Not damped by the drag.
//! fn sb_accel_move(g: vec3<f32>, a: vec3<f32>, t: f32) -> vec3<f32>
//! // A spawn point moved to sb_ground's height at its xz plus hit.z (when SB_EMIT_SNAP is set).
//! fn sb_snap_to_ground(p: vec3<f32>, e: SbEmitter) -> vec3<f32>
//! // The height particles are kept above at p (SB_NO_GROUND: none).
//! fn sb_ground_floor(p: vec3<f32>, e: SbEmitter) -> f32
//! // The standard recipe, in pieces a game recipe may call:
//! fn sb_loop_update(i, e, local, slot)    fn sb_sim_update(i, e, local, slot)
//! fn sb_continuous_write(i, e, slot, p, age, rate)
//! fn sb_continuous_write_faded(i, e, slot, p, age, rate, fade)  // colour times fade
//! fn sb_continuous_update(i, local, slot)
//! ```
//!
//! The standard recipe writes, per slot: `transform` (placement and
//! size: a uniform scale with the position in the last column), `color`
//! (over life, linear) and `params` = (age, aging rate
//! (1 / lifetime), `bitcast<f32>(fog kind)`, emitter index). Dead or waiting slots are
//! hidden with `sb_hide`. Any [`crate::base::DrawRecipe`] can draw them;
//! [`billboard`] is a ready one: hard-edged, depth-tested, lit through
//! `sb_light` (or not) and fogged through `sb_fog` with the emitter's kind
//! (`SB_PARTICLE` unless the game gives its own).
//!
//! The motion law of a particle born at `p0` with velocity `v0` into wind
//! `w`, `t` seconds ago, is `p = p0 + w t + (v0 - w) t / (1 + drag t / 2) +
//! a t² / 2`: the launch velocity relaxes towards the wind and the
//! acceleration `a` comes on top of that, undamped (there is no terminal
//! velocity). Looping emitters evaluate it in closed form; simulated
//! ones integrate it step by step (each step is exact for a constant
//! acceleration) and so agree with it up to rounding until the ground is
//! reached.
//!
//! The drag law (`drag` per second towards the wind): velocity relaxes as
//! `1 / (1 + drag t / 2)²`, which starts at the rate of `exp(-drag t)` and
//! needs nothing but `+ - * /`, so the CPU mirror in [`mod@reference`] and
//! every GPU produce the same bits, and any step size is stable. See
//! `docs/continuous.md` for the determinism guarantees.
use crate::base::cpu::Ask;
use crate::base::{
    Blend, CpuBudget, CpuRecipe, DrawRecipe, Layout, Mesh, Particles, ProgramBinding, ProgramId,
    ProgramOptions, Recipe,
};
use anyhow::{Result, ensure};
use glam::{Quat, Vec3};

mod count;
mod cpu;
mod desc;
mod gpu_emitter;
pub mod reference;
mod schedule;
mod table;
pub mod wgsl;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod gpu_tests;
#[cfg(test)]
mod text_tests;

pub use count::{MAX_DUE, Ring, Spawn, SpawnCounter};
pub use desc::{EmitterDesc, GroundHit, MAX_KEYS, Mode, OverLife, Rate, Shape};
pub use gpu_emitter::{
    EMIT_ACCEL, EMIT_GROUND, EMIT_RESET, EMIT_SNAP, EMITTER_BYTES, GpuEmitter, HIT_KEEP, HIT_KILL,
    HIT_SETTLE, WINDOW_OPEN,
};
pub use schedule::Schedule;
pub use table::{EmitterId, SlotSource};

use table::Table;

/// The continuous emitters of one [`Particles`]. Emitters are added and
/// removed at any time; each one's state slots stay put while it lives.
pub struct Emitters {
    emitters: wgpu::Buffer,
    motion: wgpu::Buffer,
    table: Table,
    /// The CPU path's emitters and motion; `None` on the GPU path.
    cpu: Option<cpu::Shared>,
}

impl Emitters {
    /// At most `capacity` emitters (the size of `sb_emitters`; 1 to 65535),
    /// with room for a velocity per state slot of `particles`.
    ///
    /// `device` is the one the particles were made with.
    pub fn new(device: &wgpu::Device, particles: &Particles, capacity: u32) -> Result<Self> {
        let table = Table::new(capacity)?;
        let limits = device.limits();
        let emitter_bytes = u64::from(capacity) * EMITTER_BYTES;
        let motion_bytes = u64::from(particles.config().state_slots) * 32;
        let on_cpu = particles.is_cpu();
        for (what, bytes) in [("emitters", emitter_bytes), ("velocities", motion_bytes)] {
            ensure!(
                on_cpu
                    || (bytes <= u64::from(limits.max_storage_buffer_binding_size)
                        && bytes <= limits.max_buffer_size),
                "The {what} take {bytes} bytes, past the device's storage buffer limit"
            );
        }
        let buffer = |label, size| {
            let storage = if on_cpu {
                wgpu::BufferUsages::empty()
            } else {
                wgpu::BufferUsages::STORAGE
            };
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: storage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        // The CPU path keeps the motion in memory and writes neither buffer:
        // they only stand for this layer in its programs' bindings.
        let emitters = buffer("sb_emitters", if on_cpu { 16 } else { emitter_bytes });
        let motion = buffer("sb_motion", if on_cpu { 16 } else { motion_bytes });
        let cpu = on_cpu.then(|| cpu::shared(particles.config().state_slots));
        if let Some(data) = &cpu {
            particles.add_standard_cpu_recipe(
                emitters.clone(),
                |name| wgsl::standard_recipe(name).wgsl,
                cpu::standard_recipe(data),
            );
        }
        Ok(Self {
            emitters,
            motion,
            table,
            cpu,
        })
    }

    /// The buffers the continuous WGSL reads, for
    /// [`Particles::add_program_with`]: binding 2 (`sb_emitters` with the
    /// helpers) and binding 5 (`sb_motion`).
    pub fn options(&self) -> ProgramOptions {
        ProgramOptions {
            bindings: vec![
                ProgramBinding {
                    binding: 2,
                    wgsl: wgsl::binding_wgsl(),
                    buffer: self.emitters.clone(),
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                },
                ProgramBinding {
                    binding: 5,
                    wgsl: wgsl::MOTION_BINDING.to_owned(),
                    buffer: self.motion.clone(),
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                },
            ],
        }
    }

    /// A program of the standard recipe named `name`, `slots` slots per
    /// emitter: the most any of its emitters may take.
    pub fn add_program(
        &self,
        particles: &mut Particles,
        name: &str,
        slots: u32,
    ) -> Result<ProgramId> {
        let mut layout = Layout::default();
        layout.try_add(name, slots)?;
        particles.add_program_with(&layout, &[recipe(name)], self.options())
    }

    /// Takes the slots `desc` needs and places the emitter. Fails when the
    /// slots or emitter capacity run out, or `desc` is invalid (over eight
    /// keys, a keyed rate in looping mode, a bad range, more slots than
    /// `program` has per instance). Nothing is taken on failure.
    pub fn add(
        &mut self,
        particles: &mut Particles,
        program: ProgramId,
        desc: EmitterDesc,
        position: Vec3,
        orientation: Quat,
    ) -> Result<EmitterId> {
        let program_slots = particles
            .program_slots(program)
            .ok_or_else(|| anyhow::anyhow!("Unknown program {}", program.0))?;
        self.table.add(
            particles,
            program,
            program_slots,
            desc,
            position,
            orientation,
        )
    }

    /// The CPU path's version of the standard recipe (`sb_continuous_update`),
    /// for a game recipe's CPU version to call before it changes what it
    /// wrote ([`Particles::set_cpu_recipe`]). `None` on the GPU path.
    pub fn cpu_standard_recipe(&self) -> Option<CpuRecipe> {
        self.cpu.as_ref().map(cpu::standard_recipe)
    }

    /// How `id` shares the CPU path's live-slot budget (see [`CpuBudget`]);
    /// without one it has its program's. Ignored on the GPU path. False when
    /// `id` is not a live emitter.
    pub fn set_cpu_budget(&mut self, id: EmitterId, budget: CpuBudget) -> bool {
        self.table.set_cpu_budget(id, budget)
    }

    /// Gives the emitter's slots back at once; its particles vanish. False
    /// when `id` was not a live emitter.
    pub fn remove(&mut self, particles: &mut Particles, id: EmitterId) -> bool {
        self.table.remove(particles, id)
    }

    /// The description `id` was added with (with its current rate).
    pub fn desc(&self, id: EmitterId) -> Option<&EmitterDesc> {
        self.table.get(id).map(|e| &e.desc)
    }

    /// The state slots `id` owns.
    pub fn slots(&self, id: EmitterId) -> Option<std::ops::Range<u32>> {
        self.table.get(id).map(|e| e.range.clone())
    }

    /// The emitter's index in `sb_emitters` (what its instance's `slots.z`
    /// holds).
    pub fn index(&self, id: EmitterId) -> Option<u32> {
        self.table.get(id).map(|_| id.0 & 0xffff)
    }

    /// Most emitters at once.
    pub fn capacity(&self) -> u32 {
        self.table.capacity()
    }

    /// Live emitters.
    pub fn len(&self) -> usize {
        self.table.len()
    }

    pub fn is_empty(&self) -> bool {
        self.table.len() == 0
    }

    /// The game's clock as of the last [`Self::advance`].
    pub fn time(&self) -> f32 {
        self.table.clock()
    }

    /// Moves the emitter. Looping particles move with it; simulated ones
    /// already in the air stay where they are.
    pub fn set_placement(&mut self, id: EmitterId, position: Vec3, orientation: Quat) {
        self.table.set_placement(id, position, orientation);
    }

    /// Simulated: replaces the rate from the next [`Self::advance`]. A game
    /// scripting the rate itself sets `Rate::Constant` every frame. An error
    /// for a looping emitter (its rate is part of its cycle) or a bad rate.
    pub fn set_rate(&mut self, id: EmitterId, rate: Rate) -> Result<()> {
        self.table.set_rate(id, rate)
    }

    /// Off: no new particles; live ones finish their lives. On: spawns
    /// resume from the game's clock as of the last [`Self::advance`]. An
    /// emitter that is already on stays as it is.
    ///
    /// Looping emitters are functions of time, so the switch is a window
    /// of spawn times, `[on, off)`: turning one back on starts a new window
    /// and clears what the earlier one still had in the air.
    pub fn set_enabled(&mut self, id: EmitterId, on: bool) {
        self.table.set_enabled(id, on);
    }

    /// Spawns only from `from` to `to` on the game's clock (None: no limit).
    /// For a timetable of the game's own, and the same after any seek.
    pub fn set_window(&mut self, id: EmitterId, from: Option<f32>, to: Option<f32>) {
        self.table.set_window(id, from, to);
    }

    /// `time`: the game's clock, seconds (looping emitters are a function
    /// of it, so a jump is a seek). `dt`: seconds simulated this frame
    /// (0 while paused); spawn counts accumulate from it. Call it once per
    /// frame before [`Self::upload`]; calls in between add up.
    pub fn advance(&mut self, time: f32, dt: f32) {
        self.table.advance(time, dt);
    }

    /// Empties every simulated emitter and restarts its random streams;
    /// looping ones are unaffected. The same `advance` calls after a reset
    /// give the same particles as after a fresh start.
    pub fn reset(&mut self) {
        self.table.reset();
    }

    /// Writes this frame's emitters and instances: one buffer write for the
    /// emitters, and one queued dispatch per program (see
    /// [`Particles::queue_instances`]). Simulated emitters move on to the
    /// next frame only when it succeeds.
    pub fn upload(&mut self, particles: &mut Particles, queue: &wgpu::Queue) -> Result<()> {
        let frame = self.table.frame();
        if frame.emitters.is_empty() {
            return Ok(());
        }
        match &self.cpu {
            Some(data) => data.borrow_mut().set_emitters(&frame.emitters),
            None => queue.write_buffer(&self.emitters, 0, bytemuck::cast_slice(&frame.emitters)),
        }
        for ((program, instances), budgets) in frame.batches.iter().zip(&frame.budgets) {
            let default = particles.program_cpu_budget(*program);
            let asks: Vec<Ask> = budgets
                .iter()
                .map(|b| b.unwrap_or(default).into())
                .collect();
            particles.queue_budgeted(queue, *program, instances, Some(&asks))?;
        }
        self.table.commit(&frame);
        Ok(())
    }

    /// `sb_emitters`, for tests and captures. Not written on the CPU path.
    pub fn emitter_buffer(&self) -> &wgpu::Buffer {
        &self.emitters
    }

    /// `sb_motion`, for tests and captures.
    pub fn motion_buffer(&self) -> &wgpu::Buffer {
        &self.motion
    }
}

/// Starboard's standard continuous recipe named `name`, for
/// [`Particles::add_program_with`] (with [`Emitters::options`]): spawns,
/// moves and ages each emitter's slots as [`EmitterDesc`] says. The
/// program's layout is one range of the same name; its slot count is the
/// largest budget any of its emitters may ask ([`Emitters::add_program`]
/// does all of it).
pub fn recipe(name: &str) -> Recipe {
    wgsl::standard_recipe(name)
}

/// A ready draw for the standard recipe's slots: a camera-facing square of
/// the particle's size and colour. `lit`: shaded by `sb_light` with the
/// normal towards the eye; otherwise the colour is the light it gives.
/// Always fogged by `sb_fog` with the slot's kind. `slots` is the program's
/// slots per emitter (the draw instances all of them; those past an
/// emitter's own count are skipped). Returns the draw and its four-corner
/// mesh.
///
/// The draw is named `name`: two draws of one program need two names.
pub fn billboard(
    device: &wgpu::Device,
    name: &str,
    blend: Blend,
    stage: starboard_render::Stage,
    lit: bool,
    slots: u32,
) -> (DrawRecipe, Mesh) {
    static ATTRIBUTES: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x2];
    let layout = wgpu::VertexBufferLayout {
        array_stride: 8,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRIBUTES,
    };
    let draw = DrawRecipe::new(
        name,
        vec![layout],
        &wgsl::billboard_wgsl(name, blend, lit),
        blend,
        stage,
        0..slots,
    );
    let corners: [[f32; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let init = |label, usage, bytes: &[u8]| {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.len() as u64,
            usage,
            mapped_at_creation: true,
        });
        buffer
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytes);
        buffer.unmap();
        buffer
    };
    let mesh = Mesh {
        vertices: init(
            "billboard corners",
            wgpu::BufferUsages::VERTEX,
            bytemuck::cast_slice(&corners),
        ),
        indices: Some((
            init(
                "billboard indices",
                wgpu::BufferUsages::INDEX,
                bytemuck::cast_slice(&indices),
            ),
            wgpu::IndexFormat::Uint16,
        )),
        count: 6,
    };
    (wgsl::flat(draw), mesh)
}
