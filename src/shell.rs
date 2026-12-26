//! Starts an eframe app in a native window or on a browser page, with the
//! GPU backend each platform has.
use eframe::egui_wgpu::WgpuSetupCreateNew;
use std::sync::Arc;

/// The backend each platform is drawn with. In a browser WebGPU is used
/// where it works and WebGL2 otherwise (see
/// [`crate::capabilities::Capabilities`]).
pub fn backends() -> wgpu::Backends {
    if cfg!(target_arch = "wasm32") {
        wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL
    } else if cfg!(target_os = "macos") {
        wgpu::Backends::METAL
    } else {
        wgpu::Backends::VULKAN
    }
}

/// A high-performance device on [`backends`], asking for `features` where the
/// adapter has them. `wgpu::Limits::default()` is what WebGPU guarantees, so
/// limits at or under it work in every WebGPU browser. On a GL adapter (the
/// WebGL2 fallback) `limits` cannot be met and [`gl_limits`] is asked for
/// instead.
pub fn wgpu_setup(
    label: &'static str,
    features: wgpu::Features,
    limits: wgpu::Limits,
) -> WgpuSetupCreateNew {
    let mut setup = WgpuSetupCreateNew::default();
    setup.instance_descriptor.backends = backends();
    setup.power_preference = wgpu::PowerPreference::HighPerformance;
    setup.device_descriptor = Arc::new(move |adapter| wgpu::DeviceDescriptor {
        label: Some(label),
        required_features: adapter.features() & features,
        required_limits: if adapter.get_info().backend == wgpu::Backend::Gl {
            gl_limits(adapter.limits())
        } else {
            limits.clone()
        },
        ..Default::default()
    });
    setup
}

/// What a WebGL2 device is asked for: WebGL2's guaranteed limits, with the
/// adapter's texture sizes and buffer alignments.
pub fn gl_limits(adapter: wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits::downlevel_webgl2_defaults()
        .using_resolution(adapter.clone())
        .using_alignment(adapter)
}

/// Command-line style arguments for a browser page, from its query string:
/// `?map&example=rocket` gives `--map --example rocket`.
pub fn query_args(query: &str) -> Vec<String> {
    let mut out = vec![];
    for pair in query
        .trim_start_matches('?')
        .split('&')
        .filter(|p| !p.is_empty())
    {
        let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
        out.push(format!("--{}", name.trim_start_matches('-')));
        if !value.is_empty() {
            out.push(value.replace("%20", " ").replace('+', " "));
        }
    }
    out
}

#[cfg(target_arch = "wasm32")]
pub use web::*;
#[cfg(target_arch = "wasm32")]
mod web {
    use super::*;
    use crate::text;
    use anyhow::{Context, Result, anyhow};
    use eframe::egui_wgpu::WgpuConfiguration;
    use wasm_bindgen::JsCast;

    /// This page's query string as arguments; see [`query_args`].
    pub fn page_args() -> Vec<String> {
        let search = web_sys::window()
            .and_then(|w| w.location().search().ok())
            .unwrap_or_default();
        query_args(&search)
    }

    /// Shows `message` in the page element `status_id`, for failures that
    /// happen before or instead of the first frame.
    pub fn show_status(status_id: &str, message: &str) {
        if !message.is_empty() {
            web_sys::console::error_1(&message.into());
        }
        if let Some(element) = web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.get_element_by_id(status_id))
        {
            element.set_text_content(Some(message));
        }
    }

    /// Moves the page's progress bar `bar_id` to `fraction` (0 to 1) over
    /// `seconds`, and names the step. The page draws it from the bar's
    /// `--done` and `--seconds` CSS properties and its `data-label`
    /// attribute. Give the step's expected length and its end, then
    /// [`yield_to_page`] before running it: a page that animates the fill
    /// with a transform keeps it moving while the step blocks the thread.
    pub fn show_progress(bar_id: &str, fraction: f32, seconds: f32, label: &str) {
        if let Some(bar) = web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.get_element_by_id(bar_id))
        {
            let style = bar.unchecked_ref::<web_sys::HtmlElement>().style();
            let _ = style.set_property("--done", &fraction.clamp(0.0, 1.0).to_string());
            let _ = style.set_property("--seconds", &format!("{}s", seconds.max(0.0)));
            let _ = bar.set_attribute("data-label", label);
        }
    }

    /// Hands the page's one thread back to the browser until it has drawn
    /// a frame, so changes such as [`show_progress`] show before the next
    /// long step. Background tabs draw no frames; there it waits 100 ms.
    pub async fn yield_to_page() {
        use wasm_bindgen::closure::Closure;
        let promise = js_sys::Promise::new(&mut |resolve, _| {
            let Some(window) = web_sys::window() else {
                let _ = resolve.call0(&wasm_bindgen::JsValue::NULL);
                return;
            };
            let _ = window.set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, 100);
            // The frame's callbacks run before it is drawn; a timer queued
            // from one runs after.
            let after_frame = Closure::once_into_js(move || {
                if let Some(window) = web_sys::window() {
                    let _ = window.set_timeout_with_callback(&resolve);
                }
            });
            let _ = window.request_animation_frame(after_frame.unchecked_ref());
        });
        let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
    }

    /// The files web/loader.js downloaded for the game, by path (without
    /// ".gz"), once they have all arrived. `None` if the page didn't start
    /// the game with the loader. A file that failed to download is absent.
    pub async fn page_files() -> Option<std::collections::HashMap<String, Vec<u8>>> {
        let window = web_sys::window()?;
        let promise = js_sys::Reflect::get(&window, &"starboardFiles".into())
            .ok()?
            .dyn_into::<js_sys::Promise>()
            .ok()?;
        let files: js_sys::Object = wasm_bindgen_futures::JsFuture::from(promise)
            .await
            .ok()?
            .unchecked_into();
        let mut out = std::collections::HashMap::new();
        for key in js_sys::Object::keys(&files).iter() {
            let Some(path) = key.as_string() else {
                continue;
            };
            let bytes = js_sys::Reflect::get(&files, &key).ok();
            if let Some(bytes) = bytes.and_then(|b| b.dyn_into::<js_sys::Uint8Array>().ok()) {
                out.insert(path, bytes.to_vec());
            }
        }
        Some(out)
    }

    /// Runs the app on the canvas `canvas_id` until the page closes. Call
    /// from `main` on wasm; it returns at once and runs on the page's loop.
    ///
    /// A failure to start is shown in `status_id`, worded by the page's
    /// `window.starboardText` where it sets one: `noGraphics` when there is
    /// no adapter or surface to draw with, `loadFailed` otherwise.
    pub fn run(
        canvas_id: &'static str,
        status_id: &'static str,
        wgpu_options: WgpuConfiguration,
        start: impl AsyncFnOnce() -> Result<eframe::AppCreator<'static>> + 'static,
    ) {
        console_error_panic_hook::set_once();
        wasm_bindgen_futures::spawn_local(async move {
            let outcome = async {
                let creator = start().await?;
                let canvas = web_sys::window()
                    .and_then(|w| w.document())
                    .and_then(|d| d.get_element_by_id(canvas_id))
                    .with_context(|| text::NO_CANVAS.get())?
                    .dyn_into::<web_sys::HtmlCanvasElement>()
                    .map_err(|_| anyhow!("#{canvas_id} is not a canvas"))?;
                let options = eframe::WebOptions {
                    wgpu_options,
                    ..Default::default()
                };
                eframe::WebRunner::new()
                    .start(canvas, options, creator)
                    .await
                    .map_err(|e| anyhow!("{e:?}"))
            }
            .await;
            match outcome {
                Ok(()) => show_status(status_id, ""),
                Err(e) => {
                    let error = format!("{e:#}");
                    let template = text::start_failure(&error).get();
                    let message = text::fill(&template, &[("error", &error)]);
                    show_status(status_id, &message);
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn query_strings_become_arguments() {
        assert_eq!(
            query_args("?map&example=rocket&load=My+craft.json"),
            ["--map", "--example", "rocket", "--load", "My craft.json"]
        );
        assert!(query_args("").is_empty());
    }
}
