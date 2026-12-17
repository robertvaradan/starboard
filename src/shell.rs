//! Starts an eframe app in a native window or on a browser page, with the
//! GPU backend each platform has.
use eframe::egui_wgpu::WgpuSetupCreateNew;
use std::sync::Arc;

/// The one backend each platform is drawn with.
pub fn backends() -> wgpu::Backends {
    if cfg!(target_arch = "wasm32") {
        wgpu::Backends::BROWSER_WEBGPU
    } else if cfg!(target_os = "macos") {
        wgpu::Backends::METAL
    } else {
        wgpu::Backends::VULKAN
    }
}

/// A high-performance device on [`backends`], asking for `features` where the
/// adapter has them. `wgpu::Limits::default()` is what WebGPU guarantees, so
/// limits at or under it work in every browser.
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
        required_limits: limits.clone(),
        ..Default::default()
    });
    setup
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

    /// Fills the page's progress bar `bar_id` to `fraction` (0 to 1) and
    /// names the step. The page draws it: the bar's `--done` CSS property
    /// holds the fraction and its `data-label` attribute the step.
    pub fn show_progress(bar_id: &str, fraction: f32, label: &str) {
        if let Some(bar) = web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.get_element_by_id(bar_id))
        {
            let _ = bar
                .unchecked_ref::<web_sys::HtmlElement>()
                .style()
                .set_property("--done", &fraction.clamp(0.0, 1.0).to_string());
            let _ = bar.set_attribute("data-label", label);
        }
    }

    /// Hands the page's one thread back to the browser for a moment, so it
    /// can repaint (a progress bar, say) between long steps of work.
    /// A timer, not an animation frame: those pause in background tabs.
    pub async fn yield_to_page() {
        let promise = js_sys::Promise::new(&mut |resolve, _| {
            if let Some(window) = web_sys::window() {
                let _ = window.set_timeout_with_callback(&resolve);
            }
        });
        let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
    }

    /// Runs the app on the canvas `canvas_id` until the page closes. Call
    /// from `main` on wasm; it returns at once and runs on the page's loop.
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
                    .context("The page has no canvas for the game")?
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
                Err(e) => show_status(status_id, &format!("{e:#}")),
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
