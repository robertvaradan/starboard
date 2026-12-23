# The CPU path (WebGL2)

Where a device has no compute shaders (WebGL2), particles simulate on the CPU
and are drawn from data textures. Everything else is the same API and the same
game code, plus a CPU version of any compute recipe the game wrote itself.

## When it is used

- On a device without compute or storage buffers, by itself.
- When a host asks for it: `CpuConfig { force: true, .. }` given to
  `Particles::for_view_with_cpu` (or `with_prelude_and_cpu`). This is how to
  see and test on a desktop what a WebGL2 player gets.

`Particles::is_cpu` says which path is in use. On the GPU path nothing changes:
the same pipelines, shaders and bytes as without this feature, and every call
below is accepted and ignored.

## What a game provides

**Emitters** that run the standard recipe (`Emitters::add_program`, or
`continuous::recipe` in a program bound with `Emitters::options`) need nothing:
their CPU version is built in.

**Its own compute recipes** (one-shot bursts, custom continuous ones) are WGSL
the CPU cannot run. Give each layout range a Rust twin:

```rust,ignore
let program = particles.add_program(&layout, &[recipe])?;
// The CPU twin of `fn spark_update(i: SbInstance, local: u32, slot: u32)`.
let table = SparkTable::new(); // the recipe's own constants, owned by it
particles.set_cpu_recipe(program, "spark", move |s: &mut CpuSlots, i: &SbInstance, local, slot| {
    let spark = table.entry(local);
    let origin = Vec3::from_slice(&i.transform[3][..3]);
    let ground = if i.time[2] > 0.0 { i.motion[3] } else { reference::NO_GROUND };
    let f = reference::flight(origin, spark.velocity, spark.drag, 0.4, ground, i.time[0]);
    if i.time[0] > spark.life {
        s.hide(slot);
        return;
    }
    let right = s.view_right() * spark.size;
    let up = s.view_up() * spark.size;
    let place = Mat4::from_cols(right.extend(0.0), up.extend(0.0), Vec4::Z, f.p.extend(1.0));
    s.write(slot, place, spark.color, Vec4::ZERO);
})?;
```

`CpuSlots` has `write` and `hide` (`sb_write`, `sb_hide`), `state` and
`set_state` (to read or keep a slot), the camera (`view_right`, `view_up`,
`view_forward`, `eye`), and the hooks (`wind`, `ground`).
`base::reference` has `drift`, `drift_velocity`, `landing`, `flight`;
`base::view_axes` the camera basis. The camera is that of the `Particles` the
recipe runs for, so two views each get their own.

A program with a range lacking a CPU recipe is **skipped** on the CPU path:
nothing of it runs or draws, a warning is logged once, and
`Particles::skipped_programs` lists it.

A continuous recipe of your own can start from the standard one:
`Emitters::cpu_standard_recipe()` returns it; call it, then change what it
wrote.

**Wind and ground.** `ParticleHooks` replaces `sb_wind` and `sb_ground` in
WGSL, and draws still use it on every path. The CPU simulation needs the same in
Rust:

```rust,ignore
struct World { wind: RefCell<Wind>, heights: RefCell<HeightGrid> }
impl CpuHooks for World {
    fn wind(&self, position: Vec3, time: f32) -> Vec3 { /* the recipe's clock, as sb_wind's t */ }
    fn ground(&self, xz: Vec2) -> f32 { /* height lookup */ }
}
let world = Rc::new(World::new());
window_particles.set_cpu_hooks(world.clone());
camera_particles.set_cpu_hooks(world.clone());
```

Without it there is no wind and no ground, the GPU's defaults. `Rc` because
WebGL2 is single-threaded; change what it reads through interior mutability, or
set another, at any time.

**Draws need no rewrite.** The draw's WGSL keeps `sb_draw_state`,
`sb_draw_instance`, `sb_draw_slot`, `sb_draw_local`, `sb_draw_valid`,
`sb_view_*`, `sb_frame`, `sb_soft`, the hooks and the game's group 2. Slot
numbers are the same as on the GPU path and stay with a particle for its life.
Two things differ:

- Code that indexes `sb_particles[slot]` or `sb_instances[index]` itself has no
  such arrays here: call `sb_load_particle(slot)` and `sb_load_instance(index)`,
  which exist on both paths.
- A draw cannot bind storage buffers (`add_draw_with` refuses them); use a
  uniform buffer or a texture in the game's group 2.

## Data textures

WebGL2 has no storage buffers, and a draw's WGSL reads states by index from
inside the game's own vertex shader, so vertex attributes could not replace them
without rewriting every draw. States and instances are `Rgba32Uint` textures
read with `textureLoad`, at group 1 bindings 0 and 1:

| Texture | Texels each | Per row | Size |
| --- | --- | --- | --- |
| states | 6 (the 96 bytes) | 256 slots | 1536 × ⌈`state_slots` / 256⌉ |
| instances | 9 (the 144 bytes) | 128 | 1152 × ⌈`max_instances` / 128⌉ |

WebGL2 guarantees 2048 texels a side: up to 524 288 slots. A draw's vertex
stage uses these two sampled textures on top of the game's own (the limit is 16
per stage, under WebGL2 and default WebGPU limits alike).

## Budget

`CpuConfig::max_live_slots` (default 16 384, changeable with
`set_cpu_max_live_slots`) caps the slots **simulated in one frame** by one
`Particles`. It does not cap the state buffer: size `Config::state_slots` as for
the GPU path, and no emitter or burst ever fails to be added because of the
CPU path.

When the queued instances ask for more:

1. Priorities (`CpuBudget::priority`, default 0) are served from the highest.
2. Within a priority, **bursts** come first, whole, by `Kind::rank`, highest
   first; a burst's instances in all its programs stay or go together. The first
   that does not fit is dropped with every burst below it.
3. **Emitters** (and instances queued by hand) then share what is left, each
   thinned by the same factor.

Set them with `Emitters::set_cpu_budget`, `Bursts::set_cpu_budget` and
`Particles::set_program_cpu_budget`. `CpuBudget::scale` thins one even with room
to spare. A thinned instance runs slots spread evenly over its range; a dropped
one is neither simulated, uploaded nor drawn (a simulated emitter that comes
back starts empty). `Particles::cpu_stats` reports slots asked and run, and
bytes uploaded.

## Cost per frame

States are uploaded in whole rows of 256 slots (24 KiB), only the rows the
running instances touch, plus 144 bytes per queued instance. Nothing is
uploaded, simulated or drawn for programs or bursts that are not queued. No GPU
wait, and no per-frame allocation once the scratch lists have grown.

### Measured

The CPU time of one frame's simulation and upload recording: the median of 60
frames, native release build on a desktop PC, no other heavy work running
(`cpu_timing` in `src/cpu_tests.rs`). **WebAssembly in a browser is slower and
was not measured.**

Emitters of up to 500 slots each, with wind and ground hooks:

| Live slots | Looping | Simulated | Uploaded per frame |
| --- | --- | --- | --- |
| 1 000 | 0.10 ms | 0.03 ms | 99 KB |
| 5 000 | 0.31 ms | 0.11 ms | 493 KB |
| 9 000 | 0.56 ms | 0.20 ms | 887 KB |
| 14 336 | 0.93 ms | 0.41 ms | 1.38 MB |
| 20 000 | 1.25 ms | 0.55 ms | 1.95 MB |

A pool of 128 bursts, each in two programs of 58 and 601 slots, with a recipe
that throws every slot and lands it:

| Live bursts | Cap | Slots run | Time | Uploaded per frame |
| --- | --- | --- | --- | --- |
| 3 | none | 1 977 | 0.68 ms | 222 KB |
| 24 | none | 15 816 | 5.4 ms | 1.56 MB |
| 128 | none | 84 352 | 26.6 ms | 8.15 MB |
| 128 | 16 384 | 15 816 | 5.0 ms | 1.59 MB |

The cost follows the slots run and what the recipe does for each, about 0.3
microseconds a slot here for bursts. A cap for a browser should be set from a
measurement there.

## Soft particles and smoke

- **Smoke** is the same weighted blended transparency. WebGL2 cannot blend its
  two targets differently in one pass, so each smoke draw runs twice, once per
  target. Use `SmokeResolve`; a host cannot drive this with
  `draw_smoke` itself on WebGL2.
- **Soft smoke** reads the core's copy of the scene depth (what was drawn
  before the transparent stage), not the stored depth it is testing against.
- **Soft draws on GL** read the core's `R32Float` copy of the scene depth.
  `sb_soft` is the same to call.
- **MSAA**: GL views are single-sample, so smoke, `store_depth` and the scene
  depth are too.
- **Without float targets** (`Capabilities::float_targets`, WebGL2 lacking
  `EXT_color_buffer_float`) there is no scene depth to read: soft draws are
  hard-edged and smoke is not drawn.

## Verified, and not

Natively (tests in this crate): the forced CPU path against the GPU path
(states of game recipes, one-shot pools and continuous emitters with seeks,
resets and reused slots; pictures of every blend mode), a device limited to
WebGL2's limits, the draw shaders through naga's GLSL ES 3.0 writer, and
drawing through wgpu's GL backend on desktop OpenGL, including a game's uniform
block of 656 bytes, `textureLoad` of an `R32Float` texture and
`textureSampleLevel` in the vertex stage.

**Not verified in a real WebGL2 browser.** Desktop OpenGL is more forgiving
than WebGL2 (independent blending, depth textures without samplers).

CPU values equal the GPU's where the arithmetic is exact and are within the
tolerances of the reference tests elsewhere (`exp`, `log`, `sqrt`, fused
multiply-adds).
