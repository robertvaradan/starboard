# Continuous emitters

`starboard_particles::continuous` (feature `continuous`) runs emitters that
never end: a wisp rising from a crack, dust drifting across an area in the
wind, a vent that puffs on a timetable. It sits on the base layer
(`starboard_particles::base`): every emitter takes a fixed range of state
slots from the base's `SlotAllocator`, and a program of the standard recipe
(or a game recipe built on the same WGSL helpers) draws them.

The layer holds nothing a single game owns: no wind, no ground, no content.
Games give the air and the ground through the base's `sb_wind` and
`sb_ground` hooks, and the colours, sizes and rates through `EmitterDesc`.

## Two modes

| | Looping | Simulated |
|---|---|---|
| State between frames | none | a ring of slots plus a velocity buffer |
| Rate | constant, `> 0` | constant, keyed (`Rate::Keys`, optionally periodic) or set per frame |
| Seeking | any time, any order, backwards too | no; `reset()` empties it |
| Wind | sampled once, at the spawn point | sampled every step |
| Ground | clamped on every evaluation | clamped on every step |
| Moving the emitter | every particle moves with it | particles keep their place |
| Slots | `min(budget, ceil(rate x longest lifetime))` | the whole budget |

**Looping.** With `N` slots and a cycle period of `N / rate` seconds, slot
`k` is born once per cycle at a random moment inside the `k`-th `1/N`
window. Its state is a pure function of `(desc, seed, absolute time)`.

**Simulated.** The CPU counts the particles due each frame (an f64 carry,
so no spawn is lost or doubled), the GPU spawns them over the oldest slots
of the ring and steps every live one. A frame that spawns more than the
ring holds overwrites its own oldest ones (the layer clamps to
`MAX_DUE`). What is due collects across `advance` calls until the next
`upload`, so skipping an upload delays spawns rather than losing them; time
outside an emitter's spawn window spawns nothing.

## Using it

```rust,ignore
let mut emitters = Emitters::new(&device, &particles, 64)?;
let program = emitters.add_program(&mut particles, "wisp", 128)?;
let (draw, mesh) = billboard(&device, "wisp", Blend::Smoke, Stage::Transparent, true, 128);
particles.add_draw(program, draw, mesh)?;
let id = emitters.add(&mut particles, program, desc, position, orientation)?;

// every frame, before the view renders
emitters.advance(game_time, dt);
emitters.upload(&mut particles, &queue)?;
```

`add` fails (and takes nothing) when the description is invalid, the
program has too few slots, the allocator has no run long enough, or all
emitters are in use. `remove` gives the slots back; they are cleared when
the next emitter reuses them.

A vent on a timetable is a simulated emitter with `Rate::Keys` (periodic or
not) or `set_enabled`/`set_window`; one-shot bursts on the same timetable
come from [`Schedule`], which only says which entries are due between two
times (`due`) or alive at a time (`alive`, after a seek) and leaves the
spawning to the game.

## Wind and ground

The base hooks receive a game-owned resource. With `ParticleSlots` the game
declares it (`entries`, `wgsl`, `modules`) and binds it with
`Particles::set_slots`:

```rust,ignore
let hooks = ParticleHooks {
    wind: Some("fn sb_wind(p: vec3<f32>, t: f32) -> vec3<f32> { return my_wind(p, t); }".into()),
    ground: Some("fn sb_ground(xz: vec2<f32>) -> f32 { return my_height(xz); }".into()),
};
```

The standard recipe calls `sb_wind` and (when the description has
`ground: Some(clearance)`) `sb_ground`. Without hooks the air is calm and
the ground is far below.

## Size, colour and alpha over life

`size` and `color` take up to **eight** keys each (life fraction in `0..=1`,
rising strictly, finite values), linear between keys and held at the ends.
Colour and alpha are one track: the `w` of each colour key is the alpha, and
it is used by the additive, alpha and smoke draws. A description with up to
four keys gives the same states as before the limit rose: the keys are
read by the same loop in the same order and unused keys are never touched.

## Gravity

`EmitterDesc::acceleration` is a constant acceleration in m/s², in world
space whatever the emitter's orientation (default zero). A particle born at
`p0` with velocity `v0` into wind `w` is, `t` seconds later,

    p = p0 + w t + (v0 - w) t / (1 + drag t / 2) + a t² / 2

so the drag still relaxes the *launch* velocity towards the wind, and the
acceleration comes on top, **undamped**: a falling particle keeps
accelerating, there is no terminal velocity (a snowflake that should fall at
a steady speed wants a launch velocity downwards and no acceleration). The
law is a pure function of the age, so looping emitters evaluate it in closed
form, seeks included. Simulated emitters keep the velocity gathered from the
acceleration (`g`) next to the drag velocity and integrate each step
exactly (`p += g dt + a dt² / 2`, `g += a dt`), so they follow the same
law up to rounding until they reach the ground. No division, `exp`, `sin`
or `cos` is added on the GPU. A zero acceleration is a flag that skips the
new terms: the states are the ones of an emitter without the field.

## The ground

With `ground: Some(clearance)` particles stay at least `clearance` above
`sb_ground` at their own place. `EmitterDesc::ground_hit` says what else
happens on reaching it (default `Settle { friction: 3, fade: None }`;
`Keep` is the first release's behaviour):

| | Simulated (exact, per step) | Looping (stateless) |
|---|---|---|
| `Keep` | position held above the ground; velocity untouched, so the fall goes on | position held above the ground |
| `Settle { friction, fade }` | rests on the ground; a downward velocity (drag velocity plus gathered) is zeroed; while pressing on the ground the horizontal velocity keeps `max(0, 1 - friction dt)` of itself each step; with `fade` the colour (rgb and alpha) falls linearly to nothing over `fade` seconds from the landing and the particle then ends | the same as `Keep`: no memory of a landing, so no skid and no fade |
| `Kill` | the particle ends at its first step at or under the ground | hidden whenever its path is at or under the ground, so it ends at its first landing, and would show again if the ground fell away under it |

A particle that falls back (a geyser) lands once, stays on the ground
without jitter or tunnelling (the same step presses it down and the ground
puts it back), and with friction comes to a stop. A looping particle on a
slope slides along the surface with the path's horizontal motion: it cannot
be told how long it has been there. The fade scales the whole colour, so
additive, alpha and smoke draws vanish and an opaque draw only darkens.

## Spawning on the ground

`snap_to_ground: Some(offset)` moves each particle's spawn point, after the
emitter's placement, to the height of `sb_ground` at the point's own x and z
plus `offset` metres; the height the shape gave it is replaced, so a disc, box
or line becomes an area laid over the terrain. The wind is sampled at the
snapped point. The launch velocity is not turned to follow the slope. Where the
ground hook says there is none (`SB_NO_GROUND`) the point stays as the shape
gave it. `None` (the default) changes nothing: the states are byte-identical
to those without the option. With `ground: Some(clearance)` an `offset` below
the clearance starts a particle under the line it is held above (`Settle`
and `Keep` lift it at once; `Kill` would end it as it is born, so the
description is rejected unless `offset > clearance`).

## Writing your own recipe

The helpers (random streams, shapes, cones, life curves, drag, ground
clamp) are public WGSL (`wgsl::HELPERS`, listed in the module docs). A game
recipe calls `sb_loop_age` or `sb_sim_*`/`sb_spawn_*` and writes its own
`sb_particle`. Numbers `0..SB_STREAM_FREE` are the standard recipe's random
streams; take 64 and up.

## Determinism

Random streams are PCG-style integer hashes (`sb_rng_pcg`), mirrored in
Rust (`reference`), so they are the same bits on every machine.

- **Looping state** is a pure function of `(desc, seed, absolute time)`:
  the same time gives the same bytes, in any order of slots or frames, after
  any seek.
- **Simulated state** is a pure function of the sequence of
  `advance(time, dt)` calls and of `set_rate`/`set_window`/`set_enabled`
  changes made between them; after `reset()` the same sequence gives the
  same particles again.
- **GPU equals CPU mirror bit for bit** where the arithmetic is exact:
  positions, ages and parameters when velocities, key differences and
  placements are powers of two (the headless tests check exactly this on a
  real adapter). The layer avoids division and `exp`/`sin`/`cos` on the
  GPU: lifetimes are kept as aging rates (`1/life`), spans as stored
  inverses, the cycle period and slot count as stored reciprocals.
- **Otherwise** (any real description) the GPU may round a multiply-add
  differently from the mirror (GPUs fuse them) and divides are not exactly
  IEEE on some; differences stay at the ulp level (the tests allow 8 ulps
  or `1e-5` absolute, and the drag path divides). On one GPU and driver the
  same input is always the same output.
- A particle's lifetime is drawn so that its **aging rate** is uniform
  between `1/max` and `1/min`; lifetimes lean short (mean
  `ln(max/min) / (1/min - 1/max)`). Slot counts use the longest lifetime,
  so a looping emitter never runs short of slots.
- Drag: velocity relaxes to the wind as `1 / (1 + drag t / 2)^2`, a
  division-light law that starts at the rate of `exp(-drag t)` and is
  stable for any step.

## Limits to know

- Acceleration is not damped by drag (no terminal velocity).
- Positions and directions come from 12-bit randoms, so points sit on a
  4096-step lattice (invisible at particle sizes, kept so products stay
  exact).
- A failed `upload` partway through can leave the earlier programs'
  batches queued for that frame.
- Everything stays within default WebGPU limits, runs on one thread and
  waits on no GPU read in a frame; it builds for `wasm32`.
