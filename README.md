# starboard

The game-agnostic layer under a [wgpu](https://wgpu.rs) + [egui](https://egui.rs)
game, so the same code runs in a native window and on a web page (WebGPU, or
WebGL2 where the browser has no WebGPU; one thread). It holds no physics or game rules: only the parts every game on this
stack needs to start, save, draw and be driven by tools.

| Module | Natively | In the browser |
| --- | --- | --- |
| `capabilities` | what the device can do: backend, compute, timestamps, float render targets, per-stage binding limits | same |
| `shell` | `wgpu_setup` picks Vulkan or Metal | `run` starts the app on a canvas; `page_args` turns `?a&b=c` into `--a --b c`; `show_progress` and `yield_to_page` drive a loading bar through long start-up work; `page_files` hands over what `web/loader.js` downloaded |
| `fs` | re-exports `std::fs` | the same API over an in-memory tree saved to IndexedDB; `mount` loads it, `save_error` tells when the browser could not store a change |
| `time` | `Instant`, `SystemTime` | the same types, backed by `performance.now()` |
| `headless` | runs an app with no window and saves screenshots | — |
| `agent_bridge` | a loopback HTTP bridge with a token, for scripts and agents | — |
| `widgets` | labels egui widgets so scripts can find and click them | same |
| `pointer` | nothing (use egui's `CursorGrab`) | locks the pointer to the canvas and reports raw mouse movement, for mouse look |
| `gpu_timer` | times render and compute passes with timestamp queries: one span, or any number of timestamps the passes choose, summed by span; measures only the frames you pick, read back without stalling | same, where the browser offers timestamp queries |
| `msaa` | `supported_samples` lists the sample counts (1, 2, 4, 8) a device can draw a set of formats with; `nearest_samples` maps a wish onto one | same |
| `view_size` | `ViewSize::target` turns a window's size into the size of the target a scene is drawn at: a scale (above or below 1), a GPU size limit and an optional line cap | same |
| `capture` | `read_rgba8` reads a texture back as tightly packed RGBA bytes, `save_png` writes them, `capture_png` does both | — |

Two more crates in this workspace draw. Games add their own look through
their public API (stages, WGSL hooks, post steps) instead of patching them;
see [docs/render-plan.md](docs/render-plan.md). Their API is stubbed for
review.

| Crate | What it holds |
| --- | --- |
| `starboard-render` | views (several per frame, each with its own formats, depth convention, sample count and size cap), stages a game's features draw in, group 0 with game slots, WGSL composing with replaceable `sb_fog`/`sb_light`/`sb_sky` hooks, post chains, camera maths and culling; features `shadows` (cached and live depth views), `fog` (opt-in standard fog), `post` (glow and filmic) and `sky` |
| `starboard-particles` | GPU particles on top: a base (states, slot layouts, recipes, draws, weighted blended smoke), `oneshot` age-driven bursts and `continuous` emitters; simulates on the CPU where there is no compute ([how](crates/starboard-particles/docs/cpu-path.md)) |

## Use

```toml
[dependencies]
starboard = { git = "https://github.com/robertvaradan/starboard" }
```

Use `starboard::fs` and `starboard::time` in place of `std::fs` and
`std::time`: the `std` versions panic or fail on `wasm32-unknown-unknown`.

```rust
fn wgpu_options() -> eframe::egui_wgpu::WgpuConfiguration {
    eframe::egui_wgpu::WgpuConfiguration {
        wgpu_setup: starboard::shell::wgpu_setup(
            "My game GPU",
            wgpu::Features::TIMESTAMP_QUERY,
            wgpu::Limits::default(), // what every WebGPU browser guarantees
        )
        .into(),
        ..Default::default()
    }
}

#[cfg(target_arch = "wasm32")]
fn main() {
    let args = starboard::shell::page_args();
    starboard::shell::run("game", "status", wgpu_options(), async move || {
        starboard::fs::mount("my-game").await?; // load saves from IndexedDB
        Ok(Box::new(move |cc| Ok(Box::new(MyGame::new(cc, args)?) as Box<dyn eframe::App>))
            as eframe::AppCreator<'static>)
    });
}
```

The page needs a `<canvas id="game">` and an element `id="status"` for start-up
errors.

## Sound: starboard-audio

An optional crate in this workspace (`audio/`), kept apart so games without
sound don't build cpal. It plays natively through the default device (cpal)
and in the browser through Web Audio on the page's one thread, starting at
the player's first click or keypress, with buffers queued 70 ms ahead so a
slow frame costs a gap rather than lost sound. It ships no sounds: a game
brings its own files and cue names.

```toml
starboard-audio = { git = "https://github.com/robertvaradan/starboard" }
```

- `Audio`: start cues by name from an `Emitter` (`At` a point in the world,
  through the `Speaker`, or `Ambient` all around); steer each `Handle`'s gain,
  pitch and position, and stop it with a fade. Set a `Listener` (position,
  forward, up) each frame, then call `update`. Sounds behind the listener are
  darker and a little quieter; the loudspeaker band-limits, clips and crackles.
- `mix::Mixer`: fire-and-forget shots (clips, knocks, tones), fixed loops, an
  overall gain and a peak limiter, plus the game's own voices through the
  `Extension` trait, for synthesis or buses the crate doesn't have.
- `output::Output` sends it to the device, the page, a `Recorder` advanced in
  step with a headless run's frames, or nowhere.
- `bank` decodes mono Ogg Vorbis (pure Rust) and 16-bit mono WAV.

## Filming: starboard-film

An optional crate (`crates/starboard-film/`) for trailers: a fixed frame clock
at any rate, smooth camera paths, pictures as PNGs or piped to `ffmpeg`, the
`starboard-audio` mix in step with them, and a report of anything missed. It
is not a default member, so it costs nothing unless a game depends on it. See
[docs/filming.md](docs/filming.md).

```toml
starboard-film = { git = "https://github.com/robertvaradan/starboard" }
```

## Building for the browser

`tools/build-web.sh` builds the wasm, runs `wasm-bindgen --target web`, and
writes a folder to serve: the page, `starboard-loader.js` (from
`web/loader.js`), the wasm and the game's files gzipped, and `build.json`,
which lists every file with its size and a hash of its contents.

```sh
starboard=$(cargo metadata --format-version 1 \
  | grep -o '"manifest_path":"[^"]*starboard[^"]*"' | head -1 \
  | sed 's/"manifest_path":"//; s/Cargo.toml"$//; s/\\\\/\//g')
bash "$starboard/tools/build-web.sh" --bin my-game --files assets --serve 8000
```

The page starts the game with the loader instead of importing the wasm itself:

```html
<div id="status"></div><div id="bar" data-label="Downloading"><div></div></div>
<script type="module">
  import { start } from "./starboard-loader.js";
  start({ cache: "my-game" });
</script>
```

It downloads everything at once behind one progress bar, unpacks it with
`DecompressionStream`, and keeps it in the browser's Cache API under
`path?v=hash`. A second visit downloads only `build.json`; a new build
downloads only the files that changed, and drops the rest. The game reads
its files with `shell::page_files().await`.

`tools/test_web_storage.py` tests `starboard::fs` in a headless browser (a full
store, overlapping writes, retries, reloads); it needs Playwright for Python.
`tools/test_web_text.py` tests the loading path's wording the same way.

## Translating the loading text

Everything the player can be shown while the game loads, and the storage
messages, is English unless the page gives its own wording to `start`:

```js
start({ cache: "my-game", text: { downloading: "Téléchargement" } });
```

| Key | English default | Shown when |
| --- | --- | --- |
| `downloading` | `Downloading` | files are downloading: the bar's `data-label` |
| `noWebGpu` | `This browser has no WebGPU.\nTry a recent Chrome, Edge, Safari or Firefox.` | the loader finds no `navigator.gpu` |
| `loadFailed` | `{error}` | the game fails to start, in any way not listed here |
| `noGraphics` | `{error}` | no adapter or surface can be created to draw with |
| `downloadFailed` | `{error}` | a download gets no answer, or the connection drops |
| `fileFailed` | `{path}: HTTP {status}` | a required file is answered with an HTTP error; shown through `loadFailed` |
| `errorName` | `Error` | the word `fileFailed` is prefixed with, as in `Error: game.js: HTTP 404`; empty for no prefix |
| `noCanvas` | `The page has no canvas for the game` | `shell::run` finds no canvas; shown through `loadFailed` |
| `storageFull` | `Storage is full` | a change can't be saved (`fs::save_error`) |
| `writeStopped` | `The browser stopped the write` | a change can't be saved (`fs::save_error`) |
| `noStorage` | `This browser keeps no IndexedDB, so nothing can be saved` | `fs::mount` fails |
| `storageOpenFailed` | `Cannot open this browser's storage` | `fs::mount` fails; the reason follows it |

`{error}`, `{path}` and `{status}` are replaced with that text wherever they
appear. All are optional: a text without one just leaves the detail out. A key
left out, or given something that isn't a string, stays English.

For example, in English or French by the browser's language:

```html
<div id="status" style="white-space: pre-line"></div><div id="bar"><div></div></div>
<script type="module">
  import { start } from "./starboard-loader.js";
  const french = {
    downloading: "Téléchargement",
    noWebGpu: "Ce navigateur n'a pas WebGPU.\nEssayez une version récente de Chrome, Edge, Safari ou Firefox.",
    loadFailed: "Le jeu n'a pas pu démarrer : {error}",
    noGraphics: "Impossible d'afficher le jeu sur cet appareil.",
    downloadFailed: "Le téléchargement a échoué. Vérifiez votre connexion.",
    errorName: "Erreur",
    fileFailed: "{path} : erreur HTTP {status}",
    noCanvas: "La page n'a pas de zone de jeu",
    storageFull: "L'espace de stockage est plein",
    writeStopped: "Le navigateur a interrompu l'écriture",
    noStorage: "Ce navigateur n'a pas IndexedDB, rien ne peut être enregistré",
    storageOpenFailed: "Impossible d'ouvrir le stockage du navigateur",
  };
  // English is built in.
  start({ cache: "my-game", text: navigator.language.startsWith("fr") ? french : {} });
</script>
```

Give the bar no `data-label` of its own, or the page's one shows until the
loader sets it.

A page that doesn't use the loader sets `window.starboardText`, an object with
the same keys, before the wasm runs; the wasm reads the keys of `noGraphics`,
`loadFailed`, `noCanvas` and the four storage messages. The loader replaces it
with what `text` makes of the defaults.

Not covered: the browser's own question before leaving a page with unsaved
changes (browsers show their own wording there), messages meant for developers
(file errors such as "No such file or folder", a canvas id that names something
else, the console), and whatever `{error}` holds, which is the browser's, a
library's or the game's own message. `shell::show_progress` already shows the
label the game gives it.

## The browser, in short

- WebGPU where it works, else WebGL2 (below). Compute shaders and storage
  buffers exist only with WebGPU.
- One thread. rayon runs its work on the calling thread; nothing may block
  waiting for the GPU, so map buffers and read them on a later frame.
- Chrome rejects WGSL that calls derivatives in non-uniform control flow.
  Starting a shader with `diagnostic(off, derivative_uniformity);` keeps the
  native behaviour.

## WebGL2 fallback: what works, what doesn't

On the web `shell::wgpu_setup` offers WebGPU and WebGL2 (`webgl` feature of
wgpu). eframe tries WebGPU first and uses WebGL2 when the browser has none; the
device is then asked for WebGL2's limits (`shell::gl_limits`) instead of the
game's. Ask `starboard::capabilities::Capabilities` (or
`Renderer::capabilities`) before using what WebGL2 lacks. WebGPU behaviour and
limits are unchanged.

Works on GL (see the crate docs of `starboard-render` for the details):

- views, stages, features, game slots, WGSL compose and hooks (standard fog,
  sky, light), camera maths, post chains including the `post` composite;
- scene copy and scene depth in pass B, `store_depth`;
- depth views: 2D, array and cube maps with comparison sampling, cached and
  live.

Doesn't work, or differs:

- **Particles** (`starboard-particles`): simulated on the CPU and drawn from
  data textures, with a per-frame slot budget. A game adds a CPU version of
  each compute recipe it wrote; see
  [the CPU path](crates/starboard-particles/docs/cpu-path.md).
- **GPU timer**: off; `set_gpu_timer` returns false and `view_gpu_ms` is None.
- **Compute in games**: no compute pipelines or storage buffers. Starboard
  takes `COMPUTE` off the visibility of group-0 game slots (and leaves out a
  slot only compute would see); the game must not create its own compute
  pipelines.
- **MSAA**: views render single-sampled (`Renderer::settings` shows it), as
  WebGL2 cannot read a multisampled depth.
- **Scene depth type**: `texture_2d<f32>`, not `texture_depth_2d` (naga cannot
  translate `textureLoad` on a depth texture). `ViewCtx::scene_depth_wgsl`
  declares it and a loading function for both.
- **Reading depth without comparing** (a post step's `store_depth` view, a
  depth view): sample it with a non-filtering sampler through a
  `texture_2d<f32>` binding; `textureLoad` reads 0 on WebGL2.
- **Depth views**: no `Shape::D2Array` view of a cube or of a one-layer map;
  read depth values without comparing through an unfilterable float binding
  (`DepthViews::supports`, `shadows` docs).
- `Rgba16Float` targets need `EXT_color_buffer_float`
  (`Capabilities::float_targets`); without it `create_view` returns an `Err`,
  and a frame that asks for the scene depth (an `R32Float` copy) returns one.
- Texture `view_formats` don't exist; `Output::EguiAs` and `TextureAs` still
  work, through a second texture starboard fills after the post chain. A
  game's own `view_formats` textures fail.
- Binding budget per shader stage: 16 sampled textures, 16 samplers, 11
  uniform buffers (starboard's group 0 takes 3 of them, 2 without `fog`), no
  storage, 4 bind groups, uniform blocks of 16 KiB.
- The wasm file is larger, as it holds wgpu's GL backend too.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this crate by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.
