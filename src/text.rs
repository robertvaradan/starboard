//! The wording of what a player may be shown before or instead of the game.
//! The page can replace it through `window.starboardText`, which
//! web/loader.js fills from its `text` option; these are the English defaults.

/// One message: its key in `window.starboardText` and its English.
#[derive(Clone, Copy)]
pub(crate) struct Text {
    key: &'static str,
    english: &'static str,
}

const fn text(key: &'static str, english: &'static str) -> Text {
    Text { key, english }
}

pub(crate) const LOAD_FAILED: Text = text("loadFailed", "{error}");
pub(crate) const NO_GRAPHICS: Text = text("noGraphics", "{error}");
pub(crate) const NO_CANVAS: Text = text("noCanvas", "The page has no canvas for the game");
pub(crate) const STORAGE_FULL: Text = text("storageFull", "Storage is full");
pub(crate) const WRITE_STOPPED: Text = text("writeStopped", "The browser stopped the write");
pub(crate) const NO_STORAGE: Text = text(
    "noStorage",
    "This browser keeps no IndexedDB, so nothing can be saved",
);
pub(crate) const STORAGE_OPEN_FAILED: Text =
    text("storageOpenFailed", "Cannot open this browser's storage");

#[cfg(target_arch = "wasm32")]
impl Text {
    /// The page's wording, or else the English.
    pub(crate) fn get(self) -> String {
        let read = |of: &wasm_bindgen::JsValue, key: &str| js_sys::Reflect::get(of, &key.into());
        web_sys::window()
            .and_then(|window| read(&window, "starboardText").ok())
            .and_then(|words| read(&words, self.key).ok())
            .and_then(|word| word.as_string())
            .unwrap_or_else(|| self.english.to_owned())
    }
}

/// What wgpu 27 and eframe 0.33 say when there is no adapter or surface to
/// draw with, in lower case.
const NO_GRAPHICS_ERRORS: [&str; 4] = [
    // eframe, around any wgpu::CreateSurfaceError.
    "failed to create wgpu surface",
    // wgpu::RequestAdapterError.
    "no suitable graphics adapter found",
    // eframe.
    "the surface isn't supported by this adapter",
    // egui_wgpu::WgpuError::NoSurfaceFormatsAvailable.
    "there was no valid format for the surface at all",
];

/// The message a failure to start is shown with: [`NO_GRAPHICS`] for the
/// failures known to mean that, [`LOAD_FAILED`] for every other.
pub(crate) fn start_failure(error: &str) -> Text {
    let error = error.to_lowercase();
    if NO_GRAPHICS_ERRORS.iter().any(|known| error.contains(known)) {
        NO_GRAPHICS
    } else {
        LOAD_FAILED
    }
}

/// Puts each `{name}` in `values` into the template, in one pass, so a value
/// holding braces stays as it is.
pub(crate) fn fill(template: &str, values: &[(&str, &str)]) -> String {
    let mut out = String::new();
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        rest = &rest[open..];
        let found = values.iter().find_map(|(name, value)| {
            let after = rest[1..].strip_prefix(name)?.strip_prefix('}')?;
            Some((value, after))
        });
        match found {
            Some((value, after)) => {
                out.push_str(value);
                rest = after;
            }
            None => {
                out.push('{');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn placeholders_are_filled_as_plain_text() {
        let values = [("path", "a{status}$&"), ("status", "404")];
        assert_eq!(
            fill("{path}: {status}, {status} {other} {", &values),
            "a{status}$&: 404, 404 {other} {"
        );
        assert_eq!(fill("Échec : {path}", &values), "Échec : a{status}$&");
        assert_eq!(fill("no placeholder", &values), "no placeholder");
    }

    #[test]
    fn a_text_without_the_placeholder_shows_no_detail() {
        for template in ["Impossible de démarrer", ""] {
            assert_eq!(fill(template, &[("error", "detail")]), template);
        }
    }

    #[test]
    fn only_adapter_and_surface_failures_mean_no_graphics() {
        for error in [
            // As shell::run formats what eframe's web runner returns.
            "JsValue(\"failed to create wgpu surface: canvas.getContext() returned null\")",
            "JsValue(\"No suitable graphics adapter found; vulkan not requested\")",
            "JsValue(\"The surface isn't supported by this adapter\")",
            "JsValue(\"There was no valid format for the surface at all.\")",
            "NO SUITABLE GRAPHICS ADAPTER FOUND",
        ] {
            assert_eq!(start_failure(error).key, "noGraphics", "{error}");
        }
        for error in [
            "The page has no canvas for the game",
            "JsValue(\"app creation error: missing surface texture\")",
            "Cannot open this browser's storage: Storage is full",
            "",
        ] {
            assert_eq!(start_failure(error).key, "loadFailed", "{error}");
        }
    }

    #[test]
    fn the_loader_has_the_same_english() {
        let loader = include_str!("../web/loader.js");
        let (_, table) = loader.split_once("const TEXT = {\n").expect("TEXT");
        let (table, _) = table.split_once("\n};").expect("the end of TEXT");
        let mut theirs: BTreeMap<&str, String> = table
            .lines()
            .map(|line| {
                let (key, value) = line.trim().split_once(": ").expect("key: value");
                let value = value.strip_suffix(',').expect("a comma after the value");
                (key, serde_json::from_str(value).expect("a JSON string"))
            })
            .collect();
        // What only the loader shows.
        for key in [
            "downloading",
            "noWebGpu",
            "downloadFailed",
            "errorName",
            "fileFailed",
        ] {
            assert!(theirs.remove(key).is_some(), "loader.js has no {key}");
        }
        let ours = [
            LOAD_FAILED,
            NO_GRAPHICS,
            NO_CANVAS,
            STORAGE_FULL,
            WRITE_STOPPED,
            NO_STORAGE,
            STORAGE_OPEN_FAILED,
        ];
        let ours: BTreeMap<&str, String> = ours.map(|t| (t.key, t.english.to_owned())).into();
        assert_eq!(ours, theirs);
    }
}
