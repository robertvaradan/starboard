//! `SbEmitter` as the GPU reads it, built from an [`EmitterDesc`].
use super::count::Spawn;
use super::desc::{EmitterDesc, Mode, Shape};
use bytemuck::{Pod, Zeroable};

/// Bytes per emitter (`SbEmitter`).
pub const EMITTER_BYTES: u64 = 240;
/// `SB_EMIT_GROUND`: keep particles above `sb_ground`.
pub const EMIT_GROUND: u32 = 1;
/// `SB_EMIT_RESET`: this frame, every slot of the emitter starts empty.
pub const EMIT_RESET: u32 = 2;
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
    /// Lifetime min, max, drag, ground clearance.
    pub life: [f32; 4],
    /// Looping cycle period (s), cos(half-angle), spawn window start and end
    /// (the game's clock).
    pub timing: [f32; 4],
    /// Seed, slots in use, ring head, particles due this frame.
    pub spawn: [u32; 4],
    /// Mode (0 looping, 1 simulated), fog kind, particles spawned so far, 0.
    pub mode: [u32; 4],
    pub size: [f32; 4],
    pub size_at: [f32; 4],
    pub color: [[f32; 4]; 4],
    pub color_at: [f32; 4],
    /// Size keys, colour keys, flags (`EMIT_*`), 0.
    pub counts: [u32; 4],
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
        let mut size = [0.0; 4];
        let mut size_at = [0.0; 4];
        for (k, (at, value)) in desc.size.0.iter().enumerate() {
            size[k] = *value;
            size_at[k] = *at;
        }
        let mut color = [[0.0; 4]; 4];
        let mut color_at = [0.0; 4];
        for (k, (at, value)) in desc.color.0.iter().enumerate() {
            color[k] = value.to_array();
            color_at[k] = *at;
        }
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
                desc.lifetime[0],
                desc.lifetime[1],
                desc.drag,
                desc.ground.unwrap_or(0.0),
            ],
            timing: [
                match desc.mode {
                    Mode::Looping => desc.loop_period(),
                    Mode::Simulated => 0.0,
                },
                desc.spread.cos(),
                -WINDOW_OPEN,
                WINDOW_OPEN,
            ],
            spawn: [desc.seed, slots, 0, 0],
            mode: [
                match desc.mode {
                    Mode::Looping => 0,
                    Mode::Simulated => 1,
                },
                desc.kind,
                0,
                0,
            ],
            size,
            size_at,
            color,
            color_at,
            counts: [
                desc.size.0.len() as u32,
                desc.color.0.len() as u32,
                if desc.ground.is_some() {
                    EMIT_GROUND
                } else {
                    0
                },
                0,
            ],
        }
    }

    /// This frame's spawn (simulated emitters) and flags.
    pub fn with_frame(mut self, spawn: Spawn, reset: bool) -> Self {
        self.spawn[2] = spawn.head;
        self.spawn[3] = spawn.due;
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
