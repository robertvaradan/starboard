# starboard

The game-agnostic layer under a [wgpu](https://wgpu.rs) + [egui](https://egui.rs)
game, so the same code runs in a native window and on a web page (WebGPU, one
thread). It holds no rendering, physics or game rules: only the parts every
game on this stack needs to start, save and be driven by tools.

| Module | Natively | In the browser |
| --- | --- | --- |
| `shell` | `wgpu_setup` picks Vulkan or Metal | `run` starts the app on a canvas; `page_args` turns `?a&b=c` into `--a --b c`; `show_progress` and `yield_to_page` drive a loading bar through long start-up work |
| `fs` | re-exports `std::fs` | the same API over an in-memory tree saved to IndexedDB; `mount` loads it, `save_error` tells when the browser could not store a change |
| `time` | `Instant`, `SystemTime` | the same types, backed by `performance.now()` |
| `headless` | runs an app with no window and saves screenshots | — |
| `agent_bridge` | a loopback HTTP bridge with a token, for scripts and agents | — |
| `widgets` | labels egui widgets so scripts can find and click them | same |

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
errors. Build with `wasm-bindgen --target web`.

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
