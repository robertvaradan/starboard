//! The game-agnostic layer shared by games built on wgpu and egui: files,
//! time and start-up that work the same natively and in the browser, plus
//! the tooling that lets scripts and agents drive a game: headless frames,
//! a loopback HTTP bridge and a registry of named widgets.
pub mod agent_bridge;
pub mod capabilities;
#[cfg(not(target_arch = "wasm32"))]
pub mod capture;
pub mod fs;
pub mod gpu_timer;
#[cfg(not(target_arch = "wasm32"))]
pub mod headless;
pub mod msaa;
pub mod pointer;
pub mod shell;
#[cfg(any(test, target_arch = "wasm32"))]
mod text;
pub mod time;
pub mod view_size;
pub mod widgets;

/// This process's id, or 0 in the browser, which has no processes.
pub fn process_id() -> u32 {
    #[cfg(target_arch = "wasm32")]
    return 0;
    #[cfg(not(target_arch = "wasm32"))]
    std::process::id()
}
