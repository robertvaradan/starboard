# Render layer plan

Starboard gets a render layer shared by the games built on it: `starboard-render` and `starboard-particles`. This plan was agreed between the two games' graphics leads and approved by the owner. The core of `starboard-render` is built: views, stages and features, group 0 with game slots, WGSL compose and hooks, the standard fog, the post chain, camera maths and culling. The `shadows` feature and `starboard-particles` are still stubs (signatures with `todo!()` bodies).

## Rule: extend, don't patch

Starboard holds only what more than one game uses. Anything game-only (materials, terrain, outlines, effects, grade, fog look, finish pass, skinning, model loading) stays in the game's code and plugs in through starboard's public API:
- its pipelines draw in stages
- its own passes are encoded at stages
- its WGSL replaces named hooks
- its post steps finish each view

A game never forks or patches starboard. Starboard changes only when something becomes shared.

Starboard draws nothing on its own. There is no default tonemap and no colour conversion unless a game adds a post step that does it. There is no fixed vertex format, vertex buffer or material model, and no fog, lighting or sky maths unless a view opts in.

## Crate rules

These apply to every starboard crate:
- Fits `wgpu::Limits::default()` and runs on one thread in the browser.
- Never waits on the GPU in a frame; readbacks are mapped and polled.
- Only licensed code and assets. Adapted code keeps its notice. Nothing is adapted so far: `post::composite` is written for starboard. (Should a later change take code from Godot's MIT-licensed shaders, its notice ships with it.)
- wgpu `=27.0.1` and egui `=0.33.3`, pinned exactly like the games.

## Crates and features

| Crate | Feature | Contents |
|---|---|---|
| `starboard` | — | Shell, fs, time, `gpu_timer`, `headless`, … (unchanged). Games use its `gpu_timer` and `headless` rather than their own. |
| `starboard-render` | core (always) | Views, stages, features, group 0, WGSL compose and hooks, post chain, camera maths, culling |
| | `shadows` | `DepthViews` |
| | `post` | Opt-in glow/filmic/grade composite |
| | `fog` | Opt-in standard distance fog |
| | `sky` | A default sky |
| `starboard-particles` | base | |
| | `oneshot` | Age-driven bursts |
| | `continuous` | Emitters over time |

## Core

**Views.** A game runs any number of views per frame, for example a main view plus a camera feed on an in-game screen. Each view has its own:
- camera
- targets
- features
- game slots in group 0
- post chain
- output: an egui native texture, or a sampleable texture

The game chooses every setting:
- **HDR format:** `Rgba16Float` in both games today.
- **Depth:** `Depth32Float`, using either reverse-Z with an infinite far plane, or standard depth with a far plane.
- **MSAA count:** chosen by the game; `supported_samples` is only a helper.
- **Size:** render scale, a line cap and a pixel cap, as `starboard::view_size::ViewSize` (its `target(shown)` gives the target size). The view's output texture is the shown size; the HDR target and depth are the capped size, and a post step upscales between them.
- **Output format.**
- **Output:** `Egui` and `EguiAs` register the output with egui; `Texture` and `TextureAs` leave it to the game (`Renderer::output_view`). `EguiAs` and `TextureAs` also make the output texture with a second view format, the same format with or without the sRGB curve, and give that view (`egui_view`, `output_view_as`): a shader or egui then reads the stored bytes without decoding them again.
- **`store_depth`:** off by default. When on, the scene depth is kept for later passes and post steps.

**Stages** (see `view.rs` for the full frame):
1. `Shadow` and `Compute`: the feature encodes its own passes.
2. Scene pass A: `Background`, `Opaque`, `Sky`, then `Transparent`.
3. Only when a feature asked for a scene copy (`PrepareCtx::request_scene_copy`) and/or the scene depth (`PrepareCtx::request_scene_depth`) this frame: A resolves into the colour copy (with one sample, the colour is copied into it), the depth attachment is copied whole into the depth copy, then pass B carries on from A (colour and depth loaded) and runs `Refract`, then `Transparent`. Both requests share the one split. The textures are made on the first request, kept across frames and remade with the targets, so a view nobody asks anything of pays for nothing.
4. `Resolved`: encode on the resolved HDR picture.
5. The post chain.

**Post alone.** `Renderer::render_with(input, frames, reuse_scene, egui)` is `render` where the views listed in `reuse_scene` run only step 5 on the HDR picture their last scene render left, in the same submit. Nothing else of that view runs: no `prepare`, no stage of any feature (`Resolved` included), no new camera or clear. The steps get this frame's `PostCtx::frame` and `time`. If the view cannot reuse a scene, it draws one as usual and is never an error: no scene was rendered yet, the targets were remade since (size, scale or settings changed), or the chain has an `in_place` step (it would draw over the held picture again every frame). `Renderer::scene_held(view)` says whether it can.

**Syncing.** A view's targets and output are 1x1 until its first render. `Renderer::sync(view, egui)` applies the pending size and settings at once (targets, output texture and its egui registration, the post chain), so `output`, `output_view` and `texture_id` are valid at the final size; the first render keeps them, and features still hear of the size before their next `prepare`.

**Scene depth in pass B** (soft particles, depth fades): `DrawCtx::scene_depth` is `Some` in `Refract` and `Transparent` on frames where a feature called `request_scene_depth`, and `None` otherwise and in pass A. It is a copy, in the view's depth convention (cleared value means nothing drawn), so pass B can read it while it depth-tests against the live depth. The depth format must be `Depth32Float` or `Depth16Unorm`; `store_depth` does not matter. A shader declares it as `texture_depth_2d` with one sample and `texture_depth_multisampled_2d` with more (`ViewCtx::scene_depth_wgsl_type()`, `DrawCtx::scene_depth_multisampled()`), reads it with `textureLoad` (no filtering sampler), and the bind group layout entry comes from `ViewCtx::scene_depth_layout_entry(binding, visibility)`. `Renderer::has_scene_depth(view)` tells whether the texture exists.

A `RenderFeature` can `prepare`, `encode` and `draw`, and is told when the view is resized. Draw contexts expose formats, sample count, depth convention and group 0, so game pipelines match the view; `PipelineCache` keys a feature's pipelines by those settings and by the view's game slots (`GameSlots::identity`, a hash of their layout entries and WGSL made once when the view is created), so two views that differ in either get one each. `PipelineKey::new(settings)` is the key of a view without slots; `PipelineKey::for_slots(settings, slots)` equals `ViewCtx::pipeline_key()`.

**Errors.** `Renderer::render` and `render_with` return `Err` for every failure; the core never only logs. Natively a wgpu validation error raised while the frame is built and submitted (a bad pipeline or pass in a post step, a `Composite` shader that does not compile) is caught by an error scope around the call and returned as `Err` (in the browser the scope cannot be waited for, so those reach the console). A post chain that fails to build stays dirty, so every frame reports the cause until `set_post` replaces it. A game that only logs the `Err` keeps showing the last good picture, which looks like stale frames: it should show or count the error and repair the feature or chain; there is nothing to reset in the renderer.

**Maths types.** `starboard_render::glam` (and `starboard_particles::glam`) re-exports the glam the API is built on (0.30); a game on another version uses the re-export or converts at the boundary.

A view costs its targets, three small uniform buffers and one bind group. Nothing is created per frame but the passes, bind groups are remade only on a slot swap, and nothing waits on the GPU, so a small second view (a camera feed) adds almost nothing.

**Group 0.** Starboard owns bindings 0–15:
- frame
- default lighting
- standard fog
- the rest reserved

Bindings 16 and up are the view's `GameSlots`, declared at creation. Their resources can be swapped without rebuilding the view. The view keeps what it was declared with, and hands it out (`Renderer::game_slots(view)`, `ViewCtx::game_slots`, and `ViewCtx::compose(hooks, modules, game)` for the composed text), so a starboard-owned feature builds its pipeline layout and composes its shaders without the game passing the slots twice. Starboard-owned shaders (particles, standard fog) see a game's data only through these slots. Groups 1–3 belong to the game's pipelines.

**WGSL.** `compose(slots, hooks, modules, game)` builds a shader in this order:
1. the uniformity prefix
2. group 0
3. the game slots
4. one definition of each hook
5. the requested library modules
6. the game's source

The text is stable for the same inputs, so composed shaders can be hashed. Library modules: `Noise`, `Camera` (depth-convention helpers, world position from depth, view rays), `Transform` (quaternions, placement) and `Shadow` (with `shadows`). Every composed shader is validated with naga in the tests. The hooks:
- `sb_fog(color, world, kind: u32) -> vec3`. The default returns `color` unchanged. The standard distance fog is an opt-in implementation; a game can also supply its own. With `HookSource::StandardScaled(wgsl)` the standard fog also calls the game's `sb_fog_scale(world, kind) -> f32` and multiplies it into the kind's strength (`Standard` uses a scale of 1), so per-fragment strength comes from the game's own group-0 data while `sb_fog` keeps its signature.
- `sb_light(albedo, normal, world, kind: u32) -> vec3`. The default is sun plus ambient from group 0.
- `sb_sky(direction) -> vec3`. The default returns black and exists only with the `sky` feature (or a game-supplied definition).

Kinds: `SB_SURFACE = 0` and `SB_PARTICLE = 1`. Each game numbers its own kinds from 16. Every HDR shader starboard owns calls `sb_fog`, particles included.

**Post.** A per-view chain of `PostStep`s:
- Steps may change size (upscaling from a line cap) and format.
- `PostSetup::input` is the view the step reads (an in-place step also draws onto it), so a step can build its bind groups in `resize`. It is the same view as `PostCtx::input` at every `encode` until the next `resize`: the chain remakes its targets, and gives every step a fresh setup and `resize`, only when the view's targets are remade (size, settings) or the chain is replaced.
- An in-place step draws onto its input, for example smoke resolved before glow.
- An empty chain copies the HDR target, which must already be the output format and size (checked when rendering); starboard draws and converts nothing.
- With the `post` feature, `post::composite::Composite` is one opt-in step: optional glow (a pyramid of up to four levels with firefly suppression, added back with cubic interpolation), an exposure, a filmic curve (Narkowicz's ACES fit), the game's `sb_grade` WGSL hook, and the sRGB curve for non-sRGB output formats. It is written for starboard and takes no code from other projects, so no extra notice ships with it.

**GPU timing.** Off by default. `Renderer::set_gpu_timer(max_views, every)` turns on timestamps (through `starboard::gpu_timer`) for up to `max_views` views per render call, every `every`th frame, and says whether it took: a device without `TIMESTAMP_QUERY` gets `false` and nothing is written or paid. Each view's time covers everything its frame encodes (the features' Shadow and Compute passes, scene passes, copy, `Resolved`, every post step): two empty compute passes, first and last in the view's work, write the timestamps, so no feature or step takes a slot. `Renderer::view_gpu_ms(view)` gives the latest reading that arrived; it comes a few frames late through a mapped buffer that is never waited for, and at most one reading is in flight.

**Capture and egui.** An `Output::Egui` view's output is registered as an egui native texture and updated when it is remade (the `TextureId` stays). `Output::EguiAs { filter, view_format }` registers a view of the output in another format of the same pair instead: with an `Rgba8UnormSrgb` output and `view_format: Rgba8Unorm`, post steps write through the sRGB curve and egui reads the bytes as they are, with no second decode. The output texture lists `view_format` in its `view_formats`, which WebGPU allows for an sRGB/non-sRGB pair (downlevel GL without `DownlevelFlags::VIEW_FORMATS` does not); other pairs are refused when the view is made. `Renderer::egui_view(view)` gives the registered view. `Renderer::capture_rgba8` and `capture_png` (native only) read a view's output back through `starboard::capture`; they wait for the GPU, so call them between frames.

**Culling.** `Frustum` for either depth convention, sphere and AABB tests, and distance tests with exemptions. All of it runs over data the game supplies; there is no scene graph.

## Depth views (`shadows`)

`DepthViews` is a set of depth maps of one size: `layers` independent 2D layers (`Ortho`) or the six faces of a cube (`Cube`). Every map:
- is `Depth32Float` with standard depth (cleared to 1, `Less`), whatever convention the main view uses;
- can be read two ways: a comparison sampler (shadow lookups) and a plain non-filtering sampler or `textureLoad` (reading depth values);
- carries a constant and slope bias, set per `DepthViews`; the game builds its caster pipelines from `depth_stencil()`;
- has a per-layer attachment view, written with `encode_layer(layer, |pass| ...)`, and binding views as `texture_depth_2d`, `texture_depth_2d_array` or `texture_depth_cube`.

**Helpers.**
- `OrthoFit` and `fit_box` fit an orthographic map around a centre or a box, with steady texels: the centre snaps to a lattice anchored at the world origin and the size is held (`hold_size`), so still shadows do not shimmer as the camera moves. `fit_box`'s arithmetic is fixed, because a game's shadow pixels depend on it exactly.
- `cube_face_view_projections` gives the six face matrices, in layer order, that agree with hardware cube sampling.
- WGSL, in the compose library's `Shadow` module: `sb_shadow_coord`, PCF taps over a 2D map or one layer of an array (`sb_shadow_pcf`, `sb_shadow_pcf_layer`) and `sb_cube_face`.

**Caching.** A `DepthViews` remembers what it last drew. The game decides when it is stale from:
- a `CacheKey(u64)`, a content hash the game computes from its casters (starboard hashes nothing);
- the eye's distance from where the map was drawn (`RedrawRule::eye_distance`);
- the light direction's angle from where it was drawn (`RedrawRule::light_angle`);
- never having been drawn, or an explicit `invalidate()`.

`stale(&CacheState)` answers; the game redraws the layers it needs and calls `mark_drawn`. It keeps the matrices from that redraw for its lookups. A map that must follow its casters each frame is just an uncached view: `encode_layer` every frame, never ask `stale`.

**Live mode.** With `live: true`, a second texture sits beside the cache. In a frame with moving casters, `copy_to_live` copies the whole cache (every layer, all six faces of a cube) and `encode_live_layer` draws the moving casters over the copy. Lookups bind the live map that frame and the cache otherwise. Still casters are drawn once; moving ones cost one copy and their own draws.

**Uses.** One sun map, kept until the sun or the eye moves; a baked map redrawn only when its key changes; a map from straight above; a cube around a point light, keyed on the light's position; several layers for cascades; moving casters in live mode.

**Limits.** Default WebGPU limits: sizes up to 8192 and up to 256 layers; one 2D texture per `DepthViews` (two in live mode). Starboard never waits on the GPU. The GPU tests need an adapter and skip without one.

## Particles

- **Base:**
  - One state buffer, 96 bytes per particle.
  - Slot counts are written once, in Rust. `Layout` generates the WGSL constants and the dispatch; `SlotAllocator` hands out ranges for emitters that come and go.
  - Recipes are WGSL the game writes.
  - Instanced draws can be opaque, additive or smoke. Smoke uses weighted blended transparency, resolved by an in-place post step that needs `store_depth`.
  - Group 1 is starboard's; group 2 is the game's `ParticleSlots` (wind texture, heightmap).
  - The `sb_wind` and `sb_ground` hooks have defaults of no wind and no ground.
  - Particles are hard-edged and depth-tested. Soft edges that sample the scene depth may come later, opt-in.
- **One-shot:** a pool of bursts whose state is a pure function of age, so they can be replayed and seeked. The game supplies kinds, the programs per kind, and a ranking for culling when the pool is full.
- **Continuous:** looping emitters (stateless, seekable) and simulated emitters (ring buffers kept between frames), driven by a rate or a timetable from the game.

## Order

1. Joint API stubs (this branch), reviewed by both leads.
2. Each game records pixel baselines from headless captures.
3. Utilities: games adopt `gpu_timer` and `headless`.
4. Camera maths and culling.
5. Core: each game switches over in turn.
6. `DepthViews`: each game's shadows switch over in turn.
7. Particles: base and one-shot, then continuous.

## Proof that a game's picture is unchanged

- **Exact pixels:** every step must match the game's headless baselines exactly. The only allowance is shadows at the `DepthViews` step: at most 1/255 per channel, with a heatmap reviewed.
- **Byte-identical WGSL:** for steps that only move code, the composed shaders must hash the same.
- **Identical particle states:** state buffers must match bit for bit.
- **Each game's own checks:** its interface tests, a browser build with screenshots, a GPU timing A/B, and side-by-side videos of anything that moves.
