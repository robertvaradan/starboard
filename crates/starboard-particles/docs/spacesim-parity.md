# Parity with the first game's explosions

The first game (spacesim, crate `burst-vfx`, pinned at commit `c115a79`) ran
its explosions on a purpose-built pipeline. This crate's base and one-shot
layers are meant to reproduce that pipeline generically, so the game's own
recipes (the WGSL it keeps) can prove their particle **state buffers are
bit-identical** to what that pipeline wrote. This document says what the base
guarantees, what a recipe must do to keep the guarantee, and what is not
guaranteed.

The line: generic simulation, buffer layout, update and render maths live
here. The explosion recipes, assets, tuning and the reference data stay in the
game. Nothing of the game's data or assets is in this repository.

## What the base reproduces exactly

These are structural and arithmetic facts, independent of the GPU.

| Spacesim | Here |
| --- | --- |
| One compute pass per frame; `animate` first, `simulate_aftermath` second; no pass when no burst is live | `Particles::encode_compute`: one compute pass, dispatches in queue order; nothing recorded when nothing is queued. One-shot queues programs in `ProgramId` order, so the game adds `animate` before `simulate_aftermath` |
| Workgroup size 64, guard `id.x >= count * slots` | `WORKGROUP_SIZE = 64`; the generated entry point's guard is `n >= count * SB_SLOTS_PER_INSTANCE`, past 65 535 workgroups the dispatch grows into `y` (`n = id.x + id.y * 65535 * 64`) |
| State slot of part `k` of burst `b` is `b * slots + k` (`601` per aftermath burst, `58` per reference burst, over the non-Reference bursts / all bursts in pool order) | Instance `j` of a program (the `j`th live burst running it, in pool order) owns `region.start + j * slots`; the region is the program's, reserved at its first upload. The states are the same, at an offset (the game's separate buffers become slices of one) |
| Instance upload: `transform = Mat4::from_scale_rotation_translation(splat(scale), orientation, position)`, `time = [age, effect, ground flag, 0]`, `motion = [velocity, ground.unwrap_or(0)]` | `Burst::instance` (one-shot): the same, with `time.y = Kind::id() as f32`, `time.w = 0` and the game's `params` after them |
| `hide`: identity transform, zero colour and params | `sb_hide(slot)` |
| `drift`, `drift_velocity`, `landing` (ten Newton steps with `select`, `log` evaluated even when not rising), `flight` | `sb_drift`, `sb_drift_velocity`, `sb_landing`, `sb_flight`: the same expressions in the same order, `SB_GRAVITY = 9.8`. `sb_flight` is free flight when the plane is `SB_NO_GROUND` (`-3.0e38`); the recipe passes `select(SB_NO_GROUND, i.motion.w, i.time.z > 0.0)`. `base::reference` mirrors them on the CPU |
| Camera axes for billboards: `inverse = view_proj.inverse()`, `right = normalize(inverse.x_axis.xyz)`, `up = normalize(inverse.y_axis.xyz)`, `forward = right.cross(up)`, computed with glam on the CPU | `sb_view_right()`, `sb_view_up()`, `sb_view_forward()` read the base's own uniform, written in `prepare` from the same CPU maths (`base::view_axes`) |
| Smoke: accumulation and reveal targets (HDR and `R16Float`), accumulation cleared transparent, reveal white, MSAA variants resolved in the pass; resolve `background * T + (accum.rgb / max(accum.a, 1e-7)) * (1 - T)` | `WeightedBlend` and `SmokeResolve`: the same targets, clears and resolve, applied by blending onto the scene in place |
| Blend modes: opaque (cull back, depth write); additive (`SrcAlpha`/`One`, alpha over, no depth write); debris shadow with alpha blending | `Blend::{Opaque, Additive, Alpha, Smoke}` with those states; culling per draw (`DrawRecipe::cull`) |

### The pool (one-shot)

`Bursts<K>` follows `burst-vfx`'s `Bursts` operation by operation:

- `spawn` validates (position, orientation finite and normalised, scale above
  zero, age at least zero, velocity and ground finite; also the game's `params`
  and the rank), refuses a burst whose age is not below its duration, and when
  the pool is full:
  - finds the weakest by `min_by` over `Kind::rank` with `partial_cmp`, which
    returns the **first** of equal minima;
  - drops the new burst when its rank is `<=` the weakest's (the call still
    returns `Ok`; the return value says `Dropped`);
  - otherwise `swap_remove`s the weakest and pushes the new burst at the end.
- `advance` requires a finite, non-negative step, adds it to every age, and
  `retain`s the bursts still younger than their duration, keeping order.
- `clear` empties the pool.
- `reframe(pivot, rotation)`: `position = rotation * (position - pivot)`,
  `orientation = rotation * orientation` (not renormalised), `velocity =
  rotation * velocity`, `ground = None`.
- The game supplies the ranking through `Kind::rank`; for the first game's
  `significance` that is `(class, scale, 1 - age / duration)`, with `class`
  `Gust 0, Impact 1, Reference 2, Detonation 3, ShipDestruction 4`.

All of this is checked by the crate's tests with the same cases as the game's
own (full pool, ties, kind dominating scale, finished bursts leaving).

## What a recipe must do to stay bit-identical

The base guarantees the *inputs* to a recipe (instances, slot indices, camera
axes, the order of dispatches) and the *library maths*. The recipe's own WGSL is
the game's. To get identical state bytes:

- Keep the recipe's expressions as they are, including the order of operations.
  Do not route them through other helpers.
- Keep its own copies of its hash, noise and quaternion helpers rather than the
  core's `sb_hash`, `sb_noise*` or `sb_quat_*`: those are starboard's to improve
  and may change.
- Read the camera from `sb_view_right()` and friends (the base's CPU-computed
  axes), not from the core's `inverse_view_projection`: `normalize` in WGSL is
  not bit-equal to glam's.
- Give the instance the same fields: `time.w` is 0 in one-shot instances, as in
  the game's instance buffer.
- Take the game's data (reference tables, seeds) through `Recipe` and
  `SbInstance.params`, extra storage buffers (`ProgramBinding`) or
  `ParticleSlots`; nothing is embedded here.

## What is not guaranteed

- **Transcendentals.** `exp`, `log`, `sqrt` (and `pow`, `sin`, `cos`) on the GPU
  are not bit-equal to the CPU's libm, and differ between vendors. A recipe's
  bytes are bit-identical to the game's *on the same GPU and driver*; against a
  CPU reference they agree within the usual few ulps. Addition, multiplication,
  division, `min`, `max` and `select` are exact unless the driver fuses a
  multiply and an add into an `fma`, which it may do anywhere. Tests that must be
  exact should use values where it cannot matter (dyadic rationals), as this
  crate's own do.
- **Workgroup size** does not change any result.
- **Slot offsets.** The states are the same values at different indices in a
  larger buffer. Compare slices, not whole buffers.
- **Not verified against the game's real buffers here.** This crate's tests
  prove its own indexing, dispatch order, trajectories (within tolerance
  against the CPU mirror, exactly across seeks) and pool. They do not run the
  game's recipes: that proof is the game's, using this crate. Any difference
  found there that is not one of the points above is a bug in the base.
- **Draws.** Instance ranges of a draw use the first-instance trick so
  `@builtin(instance_index)` is the absolute instance times the draw's slots
  plus the local slot. A game's draw shader written for its own layout needs the
  `sb_draw_*` helpers (see `base`), not raw `instance_index` arithmetic.
