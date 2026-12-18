//! Where each labelled widget was drawn this frame, so scripted replays and
//! agents can find controls by name instead of by pixel.
use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

fn widget_rects_map() -> &'static Mutex<HashMap<String, Vec<egui::Rect>>> {
    static RECTS: OnceLock<Mutex<HashMap<String, Vec<egui::Rect>>>> = OnceLock::new();
    RECTS.get_or_init(Default::default)
}
pub fn begin_frame() {
    widget_rects_map()
        .lock()
        .expect("UI widget registry")
        .clear();
}
pub fn register_widget(label: &str, response: &egui::Response) {
    if response.enabled() {
        widget_rects_map()
            .lock()
            .expect("UI widget registry")
            .entry(label.into())
            .or_default()
            .push(response.rect);
    }
}
/// A rect drawn without a response of its own, under `label`.
pub fn register_rect(label: &str, rect: egui::Rect) {
    widget_rects_map()
        .lock()
        .expect("UI widget registry")
        .entry(label.into())
        .or_default()
        .push(rect);
}
/// Where `label` was first drawn this frame.
pub fn widget_rect(label: &str) -> Option<egui::Rect> {
    widget_rects_map()
        .lock()
        .expect("UI widget registry")
        .get(label)
        .and_then(|rects| rects.first().copied())
}
pub fn widget_snapshot() -> serde_json::Value {
    serde_json::to_value(
        widget_rects_map()
            .lock()
            .expect("UI widget registry")
            .iter()
            .map(|(name, rects)| {
                (
                    name.clone(),
                    rects
                        .iter()
                        .map(|r| [r.min.x, r.min.y, r.max.x, r.max.y])
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<std::collections::BTreeMap<_, _>>(),
    )
    .expect("Finite widget rectangles")
}
/// Every place `label` was drawn this frame.
pub fn widget_rects(label: &str) -> Vec<egui::Rect> {
    widget_rects_map()
        .lock()
        .expect("UI widget registry")
        .get(label)
        .cloned()
        .unwrap_or_default()
}
