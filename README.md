# starboard

The game-agnostic layer under a [wgpu](https://wgpu.rs) + [egui](https://egui.rs)
game, so the same code runs in a native window and on a web page (WebGPU, one
thread). It holds no physics or game rules: only the parts every game on this
stack needs to start, save, draw and be driven by tools.

| Module | Natively | In the browser |
| --- | --- | --- |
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
| `capture` | `read_rgba8` reads a texture back as tightly packed RGBA bytes, `save_png` writes them, `capture_png` does both | � |

Two more crates in this workspace draw. Games add their own look through
their public API (stages, WGSL hooks, post steps) instead of patching them;
see [docs/render-plan.md](docs/render-plan.md). Their API is stubbed for
review.

| Crate | What it holds |
| --- | --- |
| `starboard-render` | views (several per frame, each with its own formats, depth convention, sample count and size cap), stages a game's features draw in, group 0 with game slots, WGSL composing with replaceable `sb_fog`/`sb_light`/`sb_sky` hooks, post chains, camera maths and culling; features `shadows` (cached and live depth views), `fog` (opt-in standard fog), `post` (glow and filmic) and `sky` |
| `starboard-particles` | GPU particles on top: a base (states, slot layouts, recipes, draws, weighted blended smoke), `oneshot` age-driven bursts and `continuous` emitters |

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

## The browser, in short

- WebGPU only. There is no WebGL fallback, so compute shaders and storage
  buffers work everywhere the game starts.
- One thread. rayon runs its work on the calling thread; nothing may block
  waiting for the GPU, so map buffers and read them on a later frame.
- Chrome rejects WGSL that calls derivatives in non-uniform control flow.
  Starting a shader with `diagnostic(off, derivative_uniformity);` keeps the
  native behaviour.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this crate by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.
