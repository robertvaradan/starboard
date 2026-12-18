//! Mouse look in the browser. eframe neither locks the pointer nor reports
//! raw mouse movement on the web, so the page's canvas does both here.
//! Natively these do nothing: lock the cursor with egui's
//! `ViewportCommand::CursorGrab` and read `egui::Event::MouseMoved`.
//!
//! ```ignore
//! starboard::pointer::install("game"); // once, before the app starts
//! // every frame:
//! if clicked { starboard::pointer::lock(); }
//! let captured = starboard::pointer::locked(); // the browser frees it on Esc
//! if let Some([x, y]) = starboard::pointer::take() { /* turn by x, y pixels */ }
//! ```

#[cfg(target_arch = "wasm32")]
mod imp {
    use std::cell::{Cell, RefCell};
    use wasm_bindgen::JsCast;
    use wasm_bindgen::closure::Closure;

    thread_local! {
        static MOVED: Cell<[f32; 2]> = const { Cell::new([0.0; 2]) };
        static CANVAS: RefCell<Option<web_sys::Element>> = const { RefCell::new(None) };
    }

    /// Starts collecting raw mouse movement while the pointer is locked to
    /// the element `canvas_id`.
    pub fn install(canvas_id: &str) {
        let Some(document) = web_sys::window().and_then(|w| w.document()) else {
            return;
        };
        let canvas = document.get_element_by_id(canvas_id);
        CANVAS.with(|c| *c.borrow_mut() = canvas);
        let on_move = Closure::<dyn FnMut(web_sys::MouseEvent)>::new(|e: web_sys::MouseEvent| {
            if locked() {
                MOVED.with(|m| {
                    let [x, y] = m.get();
                    m.set([x + e.movement_x() as f32, y + e.movement_y() as f32]);
                });
            }
        });
        let _ = document
            .add_event_listener_with_callback("mousemove", on_move.as_ref().unchecked_ref());
        on_move.forget();
    }

    /// Asks the browser to lock the pointer to the canvas. Browsers allow it
    /// only in answer to a click or key press.
    pub fn lock() {
        CANVAS.with(|c| {
            if let Some(canvas) = &*c.borrow() {
                canvas.request_pointer_lock();
            }
        });
    }

    /// Whether the pointer is locked. The browser frees it on Esc.
    pub fn locked() -> bool {
        web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.pointer_lock_element())
            .is_some()
    }

    /// The movement since the last call, in pixels: right, down.
    pub fn take() -> Option<[f32; 2]> {
        Some(MOVED.with(|m| m.replace([0.0; 2])))
    }
}
#[cfg(target_arch = "wasm32")]
pub use imp::*;

/// Natively: nothing to install.
#[cfg(not(target_arch = "wasm32"))]
pub fn install(_canvas_id: &str) {}
/// Natively: `None`; read `egui::Event::MouseMoved` instead.
#[cfg(not(target_arch = "wasm32"))]
pub fn take() -> Option<[f32; 2]> {
    None
}
/// Natively: nothing; use `egui::ViewportCommand::CursorGrab`.
#[cfg(not(target_arch = "wasm32"))]
pub fn lock() {}
/// Natively: always `false`.
#[cfg(not(target_arch = "wasm32"))]
pub fn locked() -> bool {
    false
}
