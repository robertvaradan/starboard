//! A CPU mirror of the continuous WGSL ([`super::wgsl`]), expression for
//! expression and in the same order.
//!
//! For tests: a game proving a recipe built on these helpers, and this
//! crate proving its WGSL. The hashing, the random numbers, the spawn
//! times, ages, ring slots and counts are integer or exact `f32` work and
//! agree with any GPU bit for bit. Positions use only `+ - * /` on `f32`;
//! they agree bit for bit as long as the GPU's compiler does not fuse a
//! multiply into the next add (the tests pick placements whose products are
//! exact, so fusing cannot show). `sqrt` (cone spreads) is a correctly
//! rounded operation on every GPU the tests ran on, but WebGPU only
//! promises a few ULP.
use super::gpu_emitter::{
    EMIT_ACCEL, EMIT_GROUND, EMIT_RESET, EMIT_SNAP, GpuEmitter, HIT_KEEP, HIT_KILL,
};
use glam::{Mat4, Vec2, Vec3, Vec4};

pub use crate::base::reference::NO_GROUND;

/// Stream numbers (see `SB_STREAM_*` in WGSL).
pub const STREAM_POINT: u32 = 0;
pub const STREAM_CONE: u32 = 16;
pub const STREAM_LIFE: u32 = 32;
pub const STREAM_TIME: u32 = 33;

/// The game's hooks, as closures: `sb_wind(p, t)` and `sb_ground(xz)`.
pub struct World<'a> {
    pub wind: &'a dyn Fn(Vec3, f32) -> Vec3,
    pub ground: &'a dyn Fn(Vec2) -> f32,
}
impl World<'_> {
    /// The defaults: still air, no ground.
    pub fn calm() -> World<'static> {
        World {
            wind: &|_, _| Vec3::ZERO,
            ground: &|_| NO_GROUND,
        }
    }
}

// ----- Random streams -----

pub fn pcg(v: u32) -> u32 {
    let state = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277803737);
    (word >> 22) ^ word
}

/// `sb_rng_key`.
pub fn key(a: u32, b: u32, c: u32) -> u32 {
    pcg(a ^ pcg(b ^ pcg(c)))
}

/// `sb_rng`: the k-th number of a stream, 24 bits in `[0, 1)`.
pub fn rng(key: u32, k: u32) -> f32 {
    (pcg(key.wrapping_add(k.wrapping_mul(2654435769))) >> 8) as f32 * (1.0 / 16777216.0)
}

/// `sb_rng12`: 12 bits in `[0, 1)`.
pub fn rng12(key: u32, k: u32) -> f32 {
    (pcg(key.wrapping_add(k.wrapping_mul(2654435769))) >> 20) as f32 * (1.0 / 4096.0)
}

/// `sb_rng_sym`: 12 bits in `[-1, 1)`.
pub fn rng_sym(key: u32, k: u32) -> f32 {
    rng12(key, k) * 2.0 - 1.0
}

/// `sb_unit_disc`: (x, y, x² + y²).
pub fn unit_disc(key: u32, first: u32) -> Vec3 {
    for n in 0..8 {
        let x = rng_sym(key, first + 2 * n);
        let y = rng_sym(key, first + 2 * n + 1);
        let s = x * x + y * y;
        if s <= 1.0 {
            return Vec3::new(x, y, s);
        }
    }
    let x = rng_sym(key, first) * 0.5;
    let y = rng_sym(key, first + 1) * 0.5;
    Vec3::new(x, y, x * x + y * y)
}

// ----- Spawning -----

/// `sb_loop_key`.
pub fn loop_key(e: &GpuEmitter, local: u32, cycle: f32) -> u32 {
    key(e.spawn[0], local, (cycle as i32) as u32)
}

/// `sb_sim_key`.
pub fn sim_key(e: &GpuEmitter, serial: u32) -> u32 {
    key(e.spawn[0] ^ 2770629043, serial, 2654435769)
}

/// `sb_spawn_point`.
pub fn spawn_point(e: &GpuEmitter, key: u32) -> Vec3 {
    let s = e.shape;
    match s[0] as u32 {
        1 => {
            let d = unit_disc(key, STREAM_POINT);
            Vec3::new(d.x * s[1], 0.0, d.y * s[1])
        }
        2 => Vec3::new(
            rng_sym(key, 0) * s[1],
            rng_sym(key, 1) * s[2],
            rng_sym(key, 2) * s[3],
        ),
        3 => Vec3::new(rng_sym(key, 0) * s[1], 0.0, 0.0),
        _ => Vec3::ZERO,
    }
}

/// `sb_spawn_velocity`.
pub fn spawn_velocity(e: &GpuEmitter, key: u32) -> Vec3 {
    let cos = e.timing[1];
    if cos >= 1.0 || e.axis[3] == 0.0 {
        return Vec3::new(e.velocity[0], e.velocity[1], e.velocity[2]);
    }
    let n = Vec3::new(e.axis[0], e.axis[1], e.axis[2]);
    let d = unit_disc(key, STREAM_CONE);
    let z = 1.0 - d.z * (1.0 - cos);
    let k = ((1.0 - cos) * (1.0 + z)).sqrt();
    let sg = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sg + n.z);
    let b = n.x * n.y * a;
    let t = Vec3::new(1.0 + sg * n.x * n.x * a, sg * b, -sg * n.x);
    let u = Vec3::new(b, sg + n.y * n.y * a, -n.y);
    (t * (d.x * k) + u * (d.y * k) + n * z) * e.axis[3]
}

/// `sb_particle_rate`: 1 / the particle's lifetime.
pub fn particle_rate(e: &GpuEmitter, key: u32) -> f32 {
    e.life[0] + (e.life[1] - e.life[0]) * rng(key, STREAM_LIFE)
}

// ----- Looping -----

/// `sb_spawn_time`.
pub fn spawn_time(e: &GpuEmitter, local: u32, cycle: f32) -> f32 {
    let key = loop_key(e, local, cycle);
    (cycle + (local as f32 + rng(key, STREAM_TIME)) * e.recip[1]) * e.timing[0]
}

/// `sb_loop_age`: (age, aging rate = 1 / life, cycle); age -1 between lives.
pub fn loop_age(e: &GpuEmitter, local: u32, t: f32) -> [f32; 3] {
    let mut cycle = (t * e.recip[0] - local as f32 * e.recip[1]).floor();
    let mut start = spawn_time(e, local, cycle);
    if t < start {
        cycle -= 1.0;
        start = spawn_time(e, local, cycle);
    }
    let rate = particle_rate(e, loop_key(e, local, cycle)).max(e.recip[0]);
    let age = t - start;
    let live = age >= 0.0 && age * rate < 1.0 && start >= e.timing[2] && start < e.timing[3];
    [if live { age } else { -1.0 }, rate, cycle]
}

// ----- Keys over life -----

/// `sb_size_over_life`.
pub fn size_over_life(e: &GpuEmitter, life: f32) -> f32 {
    let n = e.counts[0] as usize;
    if life <= e.size_at[0] || n < 2 {
        return e.size[0];
    }
    for k in 1..n {
        let at = e.size_at[k];
        if life <= at {
            let f = (life - e.size_at[k - 1]) * e.size_inv[k - 1];
            return e.size[k - 1] + (e.size[k] - e.size[k - 1]) * f;
        }
    }
    e.size[n - 1]
}

/// `sb_color_over_life`.
pub fn color_over_life(e: &GpuEmitter, life: f32) -> Vec4 {
    let c: Vec<Vec4> = e.color.iter().map(|c| Vec4::from_array(*c)).collect();
    let n = e.counts[1] as usize;
    if life <= e.color_at[0] || n < 2 {
        return c[0];
    }
    for k in 1..n {
        let at = e.color_at[k];
        if life <= at {
            let f = (life - e.color_at[k - 1]) * e.color_inv[k - 1];
            return c[k - 1] + (c[k] - c[k - 1]) * f;
        }
    }
    c[n - 1]
}

// ----- Moving through the air -----

/// `sb_drag_move`.
pub fn drag_move(p: Vec3, v: Vec3, w: Vec3, drag: f32, t: f32) -> Vec3 {
    p + w * t + (v - w) * (t / (1.0 + drag * 0.5 * t))
}

/// `sb_drag_velocity`.
pub fn drag_velocity(v: Vec3, w: Vec3, drag: f32, t: f32) -> Vec3 {
    let f = 1.0 + drag * 0.5 * t;
    w + (v - w) / (f * f)
}

/// `sb_clear_ground`.
pub fn clear_ground(p: Vec3, e: &GpuEmitter, world: &World) -> Vec3 {
    if e.counts[2] & EMIT_GROUND == 0 {
        return p;
    }
    let g = (world.ground)(Vec2::new(p.x, p.z));
    if g <= NO_GROUND {
        return p;
    }
    Vec3::new(p.x, p.y.max(g + e.life[3]), p.z)
}

/// `sb_accel_move`.
pub fn accel_move(g: Vec3, a: Vec3, t: f32) -> Vec3 {
    g * t + a * 0.5 * t * t
}

/// `sb_snap_to_ground`.
pub fn snap_to_ground(p: Vec3, e: &GpuEmitter, world: &World) -> Vec3 {
    if e.counts[2] & EMIT_SNAP == 0 {
        return p;
    }
    let g = (world.ground)(Vec2::new(p.x, p.z));
    if g <= NO_GROUND {
        return p;
    }
    Vec3::new(p.x, g + e.hit[2], p.z)
}

/// `sb_ground_floor`: `NO_GROUND` when there is none.
pub fn ground_floor(p: Vec3, e: &GpuEmitter, world: &World) -> f32 {
    if e.counts[2] & EMIT_GROUND == 0 {
        return NO_GROUND;
    }
    let g = (world.ground)(Vec2::new(p.x, p.z));
    if g <= NO_GROUND {
        return NO_GROUND;
    }
    g + e.life[3]
}

/// A matrix times a point or direction, summed in a fixed order
/// (`((c0 x + c1 y) + c2 z) + c3 w`).
pub fn transform(m: &Mat4, v: Vec3, w: f32) -> Vec3 {
    let c = [m.x_axis, m.y_axis, m.z_axis, m.w_axis];
    let row = |r: usize| ((c[0][r] * v.x + c[1][r] * v.y) + c[2][r] * v.z) + c[3][r] * w;
    Vec3::new(row(0), row(1), row(2))
}

// ----- States -----

/// One particle slot as the GPU holds it: `SbParticle`'s 24 floats.
pub type State = [f32; 24];

/// `sb_hide`.
pub const HIDDEN: State = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0,
];

/// `sb_continuous_write`.
pub fn write(e: &GpuEmitter, emitter_index: u32, p: Vec3, age: f32, rate: f32) -> State {
    write_faded(e, emitter_index, p, age, rate, 1.0)
}

/// `sb_continuous_write_faded`.
pub fn write_faded(
    e: &GpuEmitter,
    emitter_index: u32,
    p: Vec3,
    age: f32,
    rate: f32,
    fade: f32,
) -> State {
    let f = age * rate;
    let s = size_over_life(e, f);
    let mut c = color_over_life(e, f);
    if fade < 1.0 {
        c *= fade;
    }
    [
        s,
        0.0,
        0.0,
        0.0,
        0.0,
        s,
        0.0,
        0.0,
        0.0,
        0.0,
        s,
        0.0,
        p.x,
        p.y,
        p.z,
        1.0,
        c.x,
        c.y,
        c.z,
        c.w,
        age,
        rate,
        f32::from_bits(e.mode[1]),
        emitter_index as f32,
    ]
}

/// What an instance gives a slot's update.
pub struct Frame<'a> {
    /// The emitter's placement (`SbInstance.transform`).
    pub transform: Mat4,
    /// The game's clock (`time.x`) and this frame's step (`time.w`).
    pub time: f32,
    pub dt: f32,
    /// Slots in use (`slots.y`).
    pub slots: u32,
    pub emitter_index: u32,
    pub world: &'a World<'a>,
}

/// `sb_loop_update` for one slot: the state a looping emitter writes.
pub fn loop_state(e: &GpuEmitter, frame: &Frame, local: u32) -> State {
    let t = frame.time;
    let a = loop_age(e, local, t);
    if a[0] < 0.0 {
        return HIDDEN;
    }
    let key = loop_key(e, local, a[2]);
    let p0 = snap_to_ground(
        transform(&frame.transform, spawn_point(e, key), 1.0),
        e,
        frame.world,
    );
    let v0 = transform(&frame.transform, spawn_velocity(e, key), 0.0);
    let mut w = Vec3::ZERO;
    if e.life[2] > 0.0 {
        w = (frame.world.wind)(p0, t - a[0]);
    }
    let mut moved = drag_move(p0, v0, w, e.life[2], a[0]);
    if e.counts[2] & EMIT_ACCEL != 0 {
        moved += accel_move(Vec3::ZERO, Vec3::from_slice(&e.accel[..3]), a[0]);
    }
    if e.mode[3] == HIT_KILL && moved.y <= ground_floor(moved, e, frame.world) {
        return HIDDEN;
    }
    let p = clear_ground(moved, e, frame.world);
    write(e, frame.emitter_index, p, a[0], a[1])
}

/// A simulated emitter's slots between frames: the states and the motion
/// buffer (`sb_motion`), by local slot: the drag velocity and serial bits,
/// then the accelerated velocity and the age at landing (-1: none).
#[derive(Clone, Debug, PartialEq)]
pub struct SimSlots {
    pub states: Vec<State>,
    pub motion: Vec<[f32; 8]>,
}
impl SimSlots {
    /// `slots` empty slots (zeroed, as a fresh buffer).
    pub fn new(slots: u32) -> Self {
        Self {
            states: vec![[0.0; 24]; slots as usize],
            motion: vec![[0.0; 8]; slots as usize],
        }
    }

    /// One frame of `sb_sim_update` over every slot: `e` carries the frame's
    /// spawn (head, due, spawned) and the reset flag.
    pub fn step(&mut self, e: &GpuEmitter, frame: &Frame) {
        for local in 0..self.states.len() as u32 {
            self.update(e, frame, local);
        }
    }

    fn update(&mut self, e: &GpuEmitter, frame: &Frame, local: u32) {
        let slot = local as usize;
        let n = frame.slots;
        let (dt, t) = (frame.dt, frame.time);
        let (mut age, mut rate) = (0.0f32, 0.0f32);
        let (mut p, mut v, mut g) = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
        let mut landed = -1.0f32;
        let mut serial = 0u32;
        if e.counts[2] & EMIT_RESET == 0 {
            let s = &self.states[slot];
            age = s[20];
            rate = s[21];
            p = Vec3::new(s[12], s[13], s[14]);
            let m = self.motion[slot];
            v = Vec3::new(m[0], m[1], m[2]);
            serial = m[3].to_bits();
            g = Vec3::new(m[4], m[5], m[6]);
            landed = m[7];
        }
        let mut step = dt;
        let due = e.spawn[3];
        let distance = (local + n - e.spawn[2]) % n;
        if distance < due {
            let j = distance + n * ((due - 1 - distance) / n);
            serial = e.mode[2].wrapping_add(j);
            let key = sim_key(e, serial);
            rate = particle_rate(e, key);
            step = dt * (1.0 - (j as f32 + rng(key, STREAM_TIME)) * e.recip[2]);
            p = snap_to_ground(
                transform(&frame.transform, spawn_point(e, key), 1.0),
                e,
                frame.world,
            );
            v = transform(&frame.transform, spawn_velocity(e, key), 0.0);
            g = Vec3::ZERO;
            landed = -1.0;
            age = 0.0;
        }
        if rate <= 0.0 {
            self.states[slot] = HIDDEN;
            return;
        }
        if step > 0.0 {
            let mut w = Vec3::ZERO;
            if e.life[2] > 0.0 {
                w = (frame.world.wind)(p, t - step);
            }
            let mut moved = drag_move(p, v, w, e.life[2], step);
            v = drag_velocity(v, w, e.life[2], step);
            let a = Vec3::from_slice(&e.accel[..3]);
            if e.counts[2] & EMIT_ACCEL != 0 {
                moved += accel_move(g, a, step);
                g += a * step;
            }
            age += step;
            p = moved;
            if e.mode[3] == HIT_KEEP {
                p = clear_ground(moved, e, frame.world);
            } else {
                let floor = ground_floor(moved, e, frame.world);
                if moved.y <= floor {
                    if e.mode[3] == HIT_KILL {
                        self.states[slot] = HIDDEN;
                        return;
                    }
                    p.y = floor;
                    if v.y + g.y < 0.0 {
                        v.y = 0.0;
                        g.y = 0.0;
                    }
                    let k = (1.0 - e.hit[0] * step).max(0.0);
                    v = Vec3::new(v.x * k, v.y, v.z * k);
                    g = Vec3::new(g.x * k, g.y, g.z * k);
                    if landed < 0.0 {
                        landed = age;
                    }
                }
            }
        }
        if age * rate >= 1.0 {
            self.states[slot] = HIDDEN;
            return;
        }
        let mut fade = 1.0;
        if landed >= 0.0 && e.hit[1] > 0.0 {
            fade = 1.0 - (age - landed) * e.hit[1];
            if fade <= 0.0 {
                self.states[slot] = HIDDEN;
                return;
            }
        }
        self.states[slot] = write_faded(e, frame.emitter_index, p, age, rate, fade);
        self.motion[slot] = [v.x, v.y, v.z, f32::from_bits(serial), g.x, g.y, g.z, landed];
    }
}
