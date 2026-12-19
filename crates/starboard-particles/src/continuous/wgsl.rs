//! The WGSL of the continuous layer: random streams, shapes, looping ages,
//! over-life keys, the drag law, and the standard recipe built on them.
//!
//! The text is fixed (a test hashes it): [`super::reference`] mirrors it
//! expression for expression and the GPU tests compare the two bit for bit,
//! so do not reorder or "simplify" it. All maths is `+ - * /` on `f32`,
//! `min`, `max`, `floor`, `select` and one `sqrt`, plus integer hashing:
//! nothing whose result differs between implementations of `exp` or `sin`.
use crate::base::{Blend, DrawRecipe, Recipe};

/// The emitter binding and everything that reads it, added to a program's
/// group 1 as binding 2's declaration (see
/// [`super::Emitters::options`]).
pub const EMITTER_BINDING: &str = "\
struct SbEmitter {
    shape: vec4<f32>,
    velocity: vec4<f32>,
    axis: vec4<f32>,
    life: vec4<f32>,
    timing: vec4<f32>,
    recip: vec4<f32>,
    spawn: vec4<u32>,
    mode: vec4<u32>,
    size: array<f32, 8>,
    size_at: array<f32, 8>,
    size_inv: array<f32, 8>,
    color: array<vec4<f32>, 8>,
    color_at: array<f32, 8>,
    color_inv: array<f32, 8>,
    counts: vec4<u32>,
    accel: vec4<f32>,
    hit: vec4<f32>,
};
const SB_EMIT_GROUND: u32 = 1u;
const SB_EMIT_RESET: u32 = 2u;
const SB_EMIT_ACCEL: u32 = 4u;
const SB_EMIT_SNAP: u32 = 8u;
const SB_HIT_KEEP: u32 = 0u;
const SB_HIT_SETTLE: u32 = 1u;
const SB_HIT_KILL: u32 = 2u;
const SB_STREAM_POINT: u32 = 0u;
const SB_STREAM_CONE: u32 = 16u;
const SB_STREAM_LIFE: u32 = 32u;
const SB_STREAM_TIME: u32 = 33u;
const SB_STREAM_FREE: u32 = 64u;
@group(1) @binding(2) var<storage, read> sb_emitters: array<SbEmitter>;
";

/// Binding 5: two `vec4` per state slot for each simulated particle: the
/// drag velocity and the serial (as bits in `w`), then the accelerated
/// velocity and the age at landing (-1: not landed).
pub const MOTION_BINDING: &str = "\
@group(1) @binding(5) var<storage, read_write> sb_motion: array<vec4<f32>>;
";

/// Random streams, shapes, ages, keys.
pub const HELPERS: &str = "\
// ----- Random streams: integer hashing, the same bits everywhere -----
fn sb_rng_pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
// A stream's key from three numbers (emitter seed, slot or serial, cycle).
fn sb_rng_key(a: u32, b: u32, c: u32) -> u32 { return sb_rng_pcg(a ^ sb_rng_pcg(b ^ sb_rng_pcg(c))); }
// The k-th number of a stream: uniform in [0, 1) with 24 bits, and with 12 bits
// (positions and directions, so that their products are exact).
fn sb_rng(key: u32, k: u32) -> f32 { return f32(sb_rng_pcg(key + k * 2654435769u) >> 8u) * (1.0 / 16777216.0); }
fn sb_rng12(key: u32, k: u32) -> f32 { return f32(sb_rng_pcg(key + k * 2654435769u) >> 20u) * (1.0 / 4096.0); }
fn sb_rng_sym(key: u32, k: u32) -> f32 { return sb_rng12(key, k) * 2.0 - 1.0; }
// A point uniform in the unit disc by rejection (x, y, x*x + y*y), from numbers first .. first + 16.
fn sb_unit_disc(key: u32, first: u32) -> vec3<f32> {
    for (var n = 0u; n < 8u; n++) {
        let x = sb_rng_sym(key, first + 2u * n);
        let y = sb_rng_sym(key, first + 2u * n + 1u);
        let s = x * x + y * y;
        if s <= 1.0 { return vec3<f32>(x, y, s); }
    }
    let x = sb_rng_sym(key, first) * 0.5;
    let y = sb_rng_sym(key, first + 1u) * 0.5;
    return vec3<f32>(x, y, x * x + y * y);
}

// ----- Spawning -----
fn sb_emitter_of(i: SbInstance) -> SbEmitter { return sb_emitters[i.slots.z]; }
fn sb_loop_key(e: SbEmitter, local: u32, cycle: f32) -> u32 {
    return sb_rng_key(e.spawn.x, local, bitcast<u32>(i32(cycle)));
}
fn sb_sim_key(e: SbEmitter, serial: u32) -> u32 {
    return sb_rng_key(e.spawn.x ^ 2770629043u, serial, 2654435769u);
}
// A spawn point in emitter space from a particle's key (uniform over the shape).
fn sb_spawn_point(e: SbEmitter, key: u32) -> vec3<f32> {
    let kind = u32(e.shape.x);
    if kind == 1u {
        let d = sb_unit_disc(key, SB_STREAM_POINT);
        return vec3<f32>(d.x * e.shape.y, 0.0, d.y * e.shape.y);
    }
    if kind == 2u {
        return vec3<f32>(sb_rng_sym(key, 0u) * e.shape.y, sb_rng_sym(key, 1u) * e.shape.z, sb_rng_sym(key, 2u) * e.shape.w);
    }
    if kind == 3u { return vec3<f32>(sb_rng_sym(key, 0u) * e.shape.y, 0.0, 0.0); }
    return vec3<f32>(0.0);
}
// A start velocity in emitter space: the emitter's velocity turned uniformly within the cone.
fn sb_spawn_velocity(e: SbEmitter, key: u32) -> vec3<f32> {
    if e.timing.y >= 1.0 || e.axis.w == 0.0 { return e.velocity.xyz; }
    let n = e.axis.xyz;
    let d = sb_unit_disc(key, SB_STREAM_CONE);
    let z = 1.0 - d.z * (1.0 - e.timing.y);
    let k = sqrt((1.0 - e.timing.y) * (1.0 + z));
    let sg = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sg + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + sg * n.x * n.x * a, sg * b, -sg * n.x);
    let u = vec3<f32>(b, sg + n.y * n.y * a, -n.y);
    return (t * (d.x * k) + u * (d.y * k) + n * z) * e.axis.w;
}
// A particle's aging rate, 1 / its lifetime in seconds: drawn between the slowest and the fastest
// (divisions are not exact on every GPU, so lives are kept as rates and the maths multiplies).
fn sb_particle_rate(e: SbEmitter, key: u32) -> f32 {
    return e.life.x + (e.life.y - e.life.x) * sb_rng(key, SB_STREAM_LIFE);
}

// ----- Looping: a slot's state is a function of the time alone -----
// When the slot's particle of `cycle` is born. Slot k of n is born once per cycle, within the
// k-th n-th of it, at a random moment.
fn sb_spawn_time(e: SbEmitter, local: u32, cycle: f32) -> f32 {
    let key = sb_loop_key(e, local, cycle);
    return (cycle + (f32(local) + sb_rng(key, SB_STREAM_TIME)) * e.recip.y) * e.timing.x;
}
// This slot's (age, aging rate = 1 / life, cycle) at time t. Age is -1 between lives (and outside
// the emitter's spawn window).
fn sb_loop_age(e: SbEmitter, local: u32, t: f32) -> vec3<f32> {
    var cycle = floor(t * e.recip.x - f32(local) * e.recip.y);
    var start = sb_spawn_time(e, local, cycle);
    if t < start {
        cycle -= 1.0;
        start = sb_spawn_time(e, local, cycle);
    }
    let rate = max(sb_particle_rate(e, sb_loop_key(e, local, cycle)), e.recip.x);
    let age = t - start;
    let live = age >= 0.0 && age * rate < 1.0 && start >= e.timing.z && start < e.timing.w;
    return vec3<f32>(select(-1.0, age, live), rate, cycle);
}

// ----- Keys over a life fraction in 0..1, linear between keys -----
fn sb_size_over_life(e: SbEmitter, life: f32) -> f32 {
    let n = e.counts.x;
    if life <= e.size_at[0] || n < 2u { return e.size[0]; }
    for (var k = 1u; k < n; k++) {
        let at = e.size_at[k];
        if life <= at {
            let f = (life - e.size_at[k - 1u]) * e.size_inv[k - 1u];
            return e.size[k - 1u] + (e.size[k] - e.size[k - 1u]) * f;
        }
    }
    return e.size[n - 1u];
}
fn sb_color_over_life(e: SbEmitter, life: f32) -> vec4<f32> {
    var c = e.color;
    let n = e.counts.y;
    if life <= e.color_at[0] || n < 2u { return c[0]; }
    for (var k = 1u; k < n; k++) {
        let at = e.color_at[k];
        if life <= at {
            let f = (life - e.color_at[k - 1u]) * e.color_inv[k - 1u];
            return c[k - 1u] + (c[k] - c[k - 1u]) * f;
        }
    }
    return c[n - 1u];
}

// ----- Moving through the air -----
// A point at `p` with velocity `v` in air moving at `w`: its velocity relaxes towards `w` as
// 1 / (1 + drag t / 2)^2 (initial rate `drag` per second). Only + - * /, so every implementation
// gives the same bits, and any step size is stable.
fn sb_drag_move(p: vec3<f32>, v: vec3<f32>, w: vec3<f32>, drag: f32, t: f32) -> vec3<f32> {
    return p + w * t + (v - w) * (t / (1.0 + drag * 0.5 * t));
}
fn sb_drag_velocity(v: vec3<f32>, w: vec3<f32>, drag: f32, t: f32) -> vec3<f32> {
    let f = 1.0 + drag * 0.5 * t;
    return w + (v - w) / (f * f);
}
// Lifts `p` to the emitter's clearance above `sb_ground` when it follows the ground.
fn sb_clear_ground(p: vec3<f32>, e: SbEmitter) -> vec3<f32> {
    if (e.counts.z & SB_EMIT_GROUND) == 0u { return p; }
    let g = sb_ground(p.xz);
    if g <= SB_NO_GROUND { return p; }
    return vec3<f32>(p.x, max(p.y, g + e.life.w), p.z);
}

// Where `a` pushes a particle that has already gathered the velocity `g` from it, after `t`.
fn sb_accel_move(g: vec3<f32>, a: vec3<f32>, t: f32) -> vec3<f32> {
    return g * t + a * 0.5 * t * t;
}
// A spawn point moved to the ground's height at its x and z plus the emitter's offset (when it snaps).
fn sb_snap_to_ground(p: vec3<f32>, e: SbEmitter) -> vec3<f32> {
    if (e.counts.z & SB_EMIT_SNAP) == 0u { return p; }
    let g = sb_ground(p.xz);
    if g <= SB_NO_GROUND { return p; }
    return vec3<f32>(p.x, g + e.hit.z, p.z);
}
// The height the emitter keeps particles above at `p` (SB_NO_GROUND: none).
fn sb_ground_floor(p: vec3<f32>, e: SbEmitter) -> f32 {
    if (e.counts.z & SB_EMIT_GROUND) == 0u { return SB_NO_GROUND; }
    let g = sb_ground(p.xz);
    if g <= SB_NO_GROUND { return SB_NO_GROUND; }
    return g + e.life.w;
}

// ----- The standard recipe -----
// transform: placement and size (world space), colour over life, params: age, aging rate (1 / life),
// fog kind (bits), emitter index.
// `fade` (below 1) scales the colour: a landed particle fading out.
fn sb_continuous_write_faded(i: SbInstance, e: SbEmitter, slot: u32, p: vec3<f32>, age: f32, rate: f32, fade: f32) {
    let f = age * rate;
    let s = sb_size_over_life(e, f);
    var c = sb_color_over_life(e, f);
    if fade < 1.0 { c = c * fade; }
    sb_write(slot, mat4x4<f32>(vec4<f32>(s, 0.0, 0.0, 0.0), vec4<f32>(0.0, s, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, s, 0.0), vec4<f32>(p, 1.0)), c,
        vec4<f32>(age, rate, bitcast<f32>(e.mode.y), f32(i.slots.z)));
}
fn sb_continuous_write(i: SbInstance, e: SbEmitter, slot: u32, p: vec3<f32>, age: f32, rate: f32) {
    sb_continuous_write_faded(i, e, slot, p, age, rate, 1.0);
}
fn sb_loop_update(i: SbInstance, e: SbEmitter, local: u32, slot: u32) {
    let t = i.time.x;
    let a = sb_loop_age(e, local, t);
    if a.x < 0.0 { sb_hide(slot); return; }
    let key = sb_loop_key(e, local, a.z);
    let p0 = sb_snap_to_ground((i.transform * vec4<f32>(sb_spawn_point(e, key), 1.0)).xyz, e);
    let v0 = (i.transform * vec4<f32>(sb_spawn_velocity(e, key), 0.0)).xyz;
    var w = vec3<f32>(0.0);
    if e.life.z > 0.0 { w = sb_wind(p0, t - a.x); }
    var moved = sb_drag_move(p0, v0, w, e.life.z, a.x);
    if (e.counts.z & SB_EMIT_ACCEL) != 0u { moved = moved + sb_accel_move(vec3<f32>(0.0), e.accel.xyz, a.x); }
    // No memory of a landing: Keep and Settle rest on the ground, Kill ends the particle there.
    if e.mode.w == SB_HIT_KILL && moved.y <= sb_ground_floor(moved, e) { sb_hide(slot); return; }
    sb_continuous_write(i, e, slot, sb_clear_ground(moved, e), a.x, a.y);
}
fn sb_sim_update(i: SbInstance, e: SbEmitter, local: u32, slot: u32) {
    let n = i.slots.y;
    let dt = i.time.w;
    let t = i.time.x;
    var age = 0.0;
    var rate = 0.0;
    var p = vec3<f32>(0.0);
    var v = vec3<f32>(0.0);
    var g = vec3<f32>(0.0);
    var landed = -1.0;
    var serial = 0u;
    if (e.counts.z & SB_EMIT_RESET) == 0u {
        let s = sb_particles[slot];
        age = s.params.x;
        rate = s.params.y;
        p = s.transform[3].xyz;
        let m = sb_motion[2u * slot];
        let m2 = sb_motion[2u * slot + 1u];
        v = m.xyz;
        serial = bitcast<u32>(m.w);
        g = m2.xyz;
        landed = m2.w;
    }
    var step = dt;
    let due = e.spawn.w;
    let distance = (local + n - e.spawn.z) % n;
    if distance < due {
        let j = distance + n * ((due - 1u - distance) / n);
        serial = e.mode.z + j;
        let key = sb_sim_key(e, serial);
        rate = sb_particle_rate(e, key);
        step = dt * (1.0 - (f32(j) + sb_rng(key, SB_STREAM_TIME)) * e.recip.z);
        p = sb_snap_to_ground((i.transform * vec4<f32>(sb_spawn_point(e, key), 1.0)).xyz, e);
        v = (i.transform * vec4<f32>(sb_spawn_velocity(e, key), 0.0)).xyz;
        g = vec3<f32>(0.0);
        landed = -1.0;
        age = 0.0;
    }
    if rate <= 0.0 { sb_hide(slot); return; }
    if step > 0.0 {
        var w = vec3<f32>(0.0);
        if e.life.z > 0.0 { w = sb_wind(p, t - step); }
        var moved = sb_drag_move(p, v, w, e.life.z, step);
        v = sb_drag_velocity(v, w, e.life.z, step);
        if (e.counts.z & SB_EMIT_ACCEL) != 0u {
            moved = moved + sb_accel_move(g, e.accel.xyz, step);
            g = g + e.accel.xyz * step;
        }
        age += step;
        p = moved;
        if e.mode.w == SB_HIT_KEEP {
            p = sb_clear_ground(moved, e);
        } else {
            let floor = sb_ground_floor(moved, e);
            if moved.y <= floor {
                if e.mode.w == SB_HIT_KILL { sb_hide(slot); return; }
                // Settle: rest on the ground, lose the vertical velocity, skid.
                p.y = floor;
                if v.y + g.y < 0.0 {
                    v.y = 0.0;
                    g.y = 0.0;
                }
                let k = max(1.0 - e.hit.x * step, 0.0);
                v = vec3<f32>(v.x * k, v.y, v.z * k);
                g = vec3<f32>(g.x * k, g.y, g.z * k);
                if landed < 0.0 { landed = age; }
            }
        }
    }
    if age * rate >= 1.0 { sb_hide(slot); return; }
    var fade = 1.0;
    if landed >= 0.0 && e.hit.y > 0.0 {
        fade = 1.0 - (age - landed) * e.hit.y;
        if fade <= 0.0 { sb_hide(slot); return; }
    }
    sb_continuous_write_faded(i, e, slot, p, age, rate, fade);
    sb_motion[2u * slot] = vec4<f32>(v, bitcast<f32>(serial));
    sb_motion[2u * slot + 1u] = vec4<f32>(g, landed);
}
fn sb_continuous_update(i: SbInstance, local: u32, slot: u32) {
    let e = sb_emitters[i.slots.z];
    if e.mode.x == 0u { sb_loop_update(i, e, local, slot); } else { sb_sim_update(i, e, local, slot); }
}
";

/// The group-1 WGSL of the emitters' binding 2: struct, declaration and
/// helpers.
pub fn binding_wgsl() -> String {
    [EMITTER_BINDING, HELPERS].concat()
}

/// The standard recipe named `name`.
pub fn standard_recipe(name: &str) -> Recipe {
    Recipe {
        name: name.to_owned(),
        wgsl: format!(
            "fn {name}_update(i: SbInstance, local: u32, slot: u32) {{ sb_continuous_update(i, local, slot); }}\n"
        ),
    }
}

/// The billboard draw's WGSL for `name`: a camera-facing square of the
/// slot's size and colour.
pub fn billboard_wgsl(name: &str, blend: Blend, lit: bool) -> String {
    let shade = if lit {
        "    rgb = sb_light(rgb, sb_view_forward(), v.world, v.kind);\n"
    } else {
        ""
    };
    let (output, result) = match blend {
        Blend::Smoke => (
            "SbBillboardSmoke",
            "    var o: SbBillboardSmoke;\n    o.accumulation = vec4<f32>(rgb * v.color.a, v.color.a);\n    o.reveal = vec4<f32>(v.color.a);\n    return o;\n",
        ),
        Blend::Opaque => (
            "@location(0) vec4<f32>",
            "    return vec4<f32>(rgb, 1.0);\n",
        ),
        Blend::Additive | Blend::Alpha => (
            "@location(0) vec4<f32>",
            "    return vec4<f32>(rgb, v.color.a);\n",
        ),
    };
    format!(
        "\
struct SbBillboardVertex {{ @location(0) corner: vec2<f32> }};
struct SbBillboardOut {{
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) color: vec4<f32>,
    @location(1) world: vec3<f32>,
    @location(2) @interpolate(flat) kind: u32,
}};
struct SbBillboardSmoke {{ @location(0) accumulation: vec4<f32>, @location(1) reveal: vec4<f32> }};
@vertex fn vs_{name}(v: SbBillboardVertex, @builtin(instance_index) i: u32) -> SbBillboardOut {{
    var o: SbBillboardOut;
    let s = sb_draw_state(i);
    if !sb_draw_valid(i) || s.color.a <= 0.0 {{
        o.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return o;
    }}
    let extent = s.transform[0][0] * 0.5;
    let world = s.transform[3].xyz + (sb_view_right() * v.corner.x + sb_view_up() * v.corner.y) * extent;
    o.clip = sb_frame.view_projection * vec4<f32>(world, 1.0);
    o.color = s.color;
    o.world = world;
    o.kind = bitcast<u32>(s.params.z);
    return o;
}}
@fragment fn fs_{name}(v: SbBillboardOut) -> {output} {{
    var rgb = v.color.rgb;
{shade}    rgb = sb_fog(rgb, v.world, v.kind);
{result}}}
"
    )
}

/// Marks a recipe as drawn flat (no face culling).
pub fn flat(mut draw: DrawRecipe) -> DrawRecipe {
    draw.cull = None;
    draw
}
