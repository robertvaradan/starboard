//! `SbEmitter` as the GPU reads it, built from an [`EmitterDesc`].
use super::count::Spawn;
use super::desc::{EmitterDesc, GroundHit, Mode, Shape};
use bytemuck::{Pod, Zeroable};

/// Bytes per emitter (`SbEmitter`).
pub const EMITTER_BYTES: u64 = 464;
/// `SB_EMIT_GROUND`: keep particles above `sb_ground`.
pub const EMIT_GROUND: u32 = 1;
/// `SB_EMIT_RESET`: this frame, every slot of the emitter starts empty.
pub const EMIT_RESET: u32 = 2;
/// `SB_EMIT_ACCEL`: the emitter has a constant acceleration.
pub const EMIT_ACCEL: u32 = 4;
/// `SB_EMIT_SNAP`: spawn points follow `sb_ground`.
pub const EMIT_SNAP: u32 = 8;
/// `mode.w`: what a particle does at the ground (`GroundHit`).
pub const HIT_KEEP: u32 = 0;
/// See [`HIT_KEEP`].
pub const HIT_SETTLE: u32 = 1;
/// See [`HIT_KEEP`].
pub const HIT_KILL: u32 = 2;
/// The spawn window's open ends: starts before this and ends after this
/// are not limited.
pub const WINDOW_OPEN: f32 = 3.0e38;

/// `SbEmitter`, field for field (see the WGSL in [`super::wgsl`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuEmitter {
    /// Kind (0 point, 1 disc, 2 box, 3 line), then the extents: disc
    /// radius; box half extents; line half length.
    pub shape: [f32; 4],
    /// Emitter-space velocity xyz, cone half-angle.
    pub velocity: [f32; 4],
    /// Unit direction of the velocity (0 when still), speed.
    pub axis: [f32; 4],
    /// 1 / longest lifetime, 1 / shortest lifetime (aging rates, 1/s), drag,
    /// ground clearance.
    pub life: [f32; 4],
    /// Looping cycle period (s), cos(half-angle), spawn window start and end
    /// (the game's clock).
    pub timing: [f32; 4],
    /// 1 / period, 1 / slots in use, 1 / particles due this frame (0 for
    /// none), 0: the GPU multiplies where the maths would divide.
    pub recip: [f32; 4],
    /// Seed, slots in use, ring head, particles due this frame.
    pub spawn: [u32; 4],
    /// Mode (0 looping, 1 simulated), fog kind, particles spawned so far,
    /// what a particle does at the ground (`HIT_*`).
    pub mode: [u32; 4],
    /// Up to eight sizes over life and their life fractions (rising).
    pub size: [f32; 8],
    pub size_at: [f32; 8],
    /// 1 / the distance between neighbouring size keys' fractions.
    pub size_inv: [f32; 8],
    /// Up to eight linear rgba over life (colour and alpha are one track),
    /// their fractions and the same inverse spans.
    pub color: [[f32; 4]; 8],
    pub color_at: [f32; 8],
    pub color_inv: [f32; 8],
    /// Size keys, colour keys, flags (`EMIT_*`), 0.
    pub counts: [u32; 4],
    /// Acceleration xyz (world space, m/s²), 0.
    pub accel: [f32; 4],
    /// Ground friction (1/s), 1 / fade seconds (0: no fade), spawn offset
    /// above the ground (`EMIT_SNAP`), 0.
    pub hit: [f32; 4],
}
const _: () = assert!(size_of::<GpuEmitter>() as u64 == EMITTER_BYTES);

impl GpuEmitter {
    /// The emitter's constant part for `desc` (assumed valid) using `slots`
    /// state slots. The frame's spawn (simulated) and the window are set
    /// with [`Self::with_frame`] and [`Self::window`].
    pub fn new(desc: &EmitterDesc, slots: u32) -> Self {
        let (kind, a, b, c) = match desc.shape {
            Shape::Point => (0.0, 0.0, 0.0, 0.0),
            Shape::Disc { radius } => (1.0, radius, 0.0, 0.0),
            Shape::Box { half_extents } => (2.0, half_extents.x, half_extents.y, half_extents.z),
            Shape::Line { length } => (3.0, length * 0.5, 0.0, 0.0),
        };
        let speed = desc.velocity.length();
        let axis = if speed > 0.0 {
            let unit = desc.velocity / speed;
            [unit.x, unit.y, unit.z, speed]
        } else {
            [0.0; 4]
        };
        let mut size = [0.0; 8];
        let mut size_at = [0.0; 8];
        for (k, (at, value)) in desc.size.0.iter().enumerate() {
            size[k] = *value;
            size_at[k] = *at;
        }
        let mut color = [[0.0; 4]; 8];
        let mut color_at = [0.0; 8];
        for (k, (at, value)) in desc.color.0.iter().enumerate() {
            color[k] = value.to_array();
            color_at[k] = *at;
        }
        let spans = |at: &[f32; 8], n: usize| {
            let mut inv = [0.0; 8];
            for k in 1..n {
                inv[k - 1] = 1.0 / (at[k] - at[k - 1]);
            }
            inv
        };
        let period = match desc.mode {
            Mode::Looping => desc.loop_period(),
            Mode::Simulated => 0.0,
        };
        Self {
            shape: [kind, a, b, c],
            velocity: [
                desc.velocity.x,
                desc.velocity.y,
                desc.velocity.z,
                desc.spread,
            ],
            axis,
            life: [
                1.0 / desc.lifetime[1],
                1.0 / desc.lifetime[0],
                desc.drag,
                desc.ground.unwrap_or(0.0),
            ],
            timing: [period, desc.spread.cos(), -WINDOW_OPEN, WINDOW_OPEN],
            recip: [
                if period > 0.0 { 1.0 / period } else { 0.0 },
                1.0 / slots as f32,
                0.0,
                0.0,
            ],
            spawn: [desc.seed, slots, 0, 0],
            mode: [
                match desc.mode {
                    Mode::Looping => 0,
                    Mode::Simulated => 1,
                },
                desc.kind,
                0,
                match desc.ground_hit {
                    GroundHit::Keep => HIT_KEEP,
                    GroundHit::Settle { .. } => HIT_SETTLE,
                    GroundHit::Kill => HIT_KILL,
                },
            ],
            size,
            size_at,
            size_inv: spans(&size_at, desc.size.0.len()),
            color,
            color_at,
            color_inv: spans(&color_at, desc.color.0.len()),
            counts: [
                desc.size.0.len() as u32,
                desc.color.0.len() as u32,
                (if desc.ground.is_some() {
                    EMIT_GROUND
                } else {
                    0
                }) | (if desc.snap_to_ground.is_some() {
                    EMIT_SNAP
                } else {
                    0
                }) | (if desc.acceleration != glam::Vec3::ZERO {
                    EMIT_ACCEL
                } else {
                    0
                }),
                0,
            ],
            accel: [
                desc.acceleration.x,
                desc.acceleration.y,
                desc.acceleration.z,
                0.0,
            ],
            hit: match desc.ground_hit {
                GroundHit::Settle { friction, fade } => [
                    friction,
                    fade.map_or(0.0, |f| 1.0 / f),
                    desc.snap_to_ground.unwrap_or(0.0),
                    0.0,
                ],
                _ => [0.0, 0.0, desc.snap_to_ground.unwrap_or(0.0), 0.0],
            },
        }
    }

    /// This frame's spawn (simulated emitters) and flags.
    pub fn with_frame(mut self, spawn: Spawn, reset: bool) -> Self {
        self.spawn[2] = spawn.head;
        self.spawn[3] = spawn.due;
        self.recip[2] = if spawn.due > 0 {
            1.0 / spawn.due as f32
        } else {
            0.0
        };
        self.mode[2] = spawn.spawned;
        if reset {
            self.counts[2] |= EMIT_RESET;
        }
        self
    }

    /// Spawns only from `from` to `to` (the game's clock); `None` is open.
    pub fn window(mut self, from: Option<f32>, to: Option<f32>) -> Self {
        self.timing[2] = from.unwrap_or(-WINDOW_OPEN);
        self.timing[3] = to.unwrap_or(WINDOW_OPEN);
        self
    }
}
