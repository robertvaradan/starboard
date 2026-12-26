//! A start that fails or finds no canvas, for `tools/test_web_text.py`, which
//! also calls `starboard::fs` from JavaScript. Natively there is nothing to do.
#[cfg(target_arch = "wasm32")]
mod page {
    use starboard::{fs, shell};
    use wasm_bindgen::prelude::wasm_bindgen;

    /// Shows a start failure in `#status`: with `?fail=message` that message,
    /// else what the page's `#game` (missing, or a canvas) leads to.
    pub fn run() {
        let fail = shell::page_args()
            .windows(2)
            .find(|pair| pair[0] == "--fail")
            .map(|pair| pair[1].clone());
        let options = eframe::egui_wgpu::WgpuConfiguration {
            wgpu_setup: shell::wgpu_setup(
                "starboard text test",
                wgpu::Features::empty(),
                wgpu::Limits::default(),
            )
            .into(),
            ..Default::default()
        };
        shell::run("game", "status", options, async move || {
            if let Some(message) = fail {
                anyhow::bail!(message);
            }
            Ok(Box::new(|_: &eframe::CreationContext<'_>| {
                Ok(Box::new(Blank) as Box<dyn eframe::App>)
            }) as eframe::AppCreator<'static>)
        });
    }

    struct Blank;
    impl eframe::App for Blank {
        fn update(&mut self, _: &eframe::egui::Context, _: &mut eframe::Frame) {}
    }

    #[wasm_bindgen]
    pub async fn mount(name: String) -> Result<(), String> {
        fs::mount(&name).await.map_err(|e| format!("{e:#}"))
    }
    #[wasm_bindgen]
    pub fn write(path: &str, contents: &[u8]) -> Result<(), String> {
        fs::write(path, contents).map_err(|e| e.to_string())
    }
    #[wasm_bindgen]
    pub fn save_error() -> Option<String> {
        fs::save_error()
    }
}

fn main() {
    // The storage checks load the module without a status line, and start nothing.
    #[cfg(target_arch = "wasm32")]
    if web_sys::window()
        .and_then(|w| w.document())
        .and_then(|d| d.get_element_by_id("status"))
        .is_some()
    {
        page::run();
    }
}
