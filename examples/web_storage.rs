//! `starboard::fs` driven from JavaScript, for `tools/test_web_storage.py`.
//! Natively there is nothing to do.
#[cfg(target_arch = "wasm32")]
mod page {
    use starboard::fs;
    use wasm_bindgen::prelude::wasm_bindgen;

    #[wasm_bindgen]
    pub async fn mount(name: String) -> Result<(), String> {
        fs::mount(&name).await.map_err(|e| format!("{e:#}"))
    }
    #[wasm_bindgen]
    pub fn write(path: &str, contents: &[u8]) -> Result<(), String> {
        fs::write(path, contents).map_err(|e| e.to_string())
    }
    #[wasm_bindgen]
    pub fn read(path: &str) -> Option<Vec<u8>> {
        fs::read(path).ok()
    }
    #[wasm_bindgen]
    pub fn create_dir(path: &str) -> Result<(), String> {
        fs::create_dir(path).map_err(|e| e.to_string())
    }
    #[wasm_bindgen]
    pub fn remove_file(path: &str) -> Result<(), String> {
        fs::remove_file(path).map_err(|e| e.to_string())
    }
    #[wasm_bindgen]
    pub fn save_error() -> Option<String> {
        fs::save_error()
    }
}

fn main() {}
