//! The render frame shared by games on starboard: views, stages and
//! features, group 0 with game slots, WGSL compose and hooks, post steps,
//! camera maths and culling.
//!
//! Starboard draws nothing on its own. A game adds its look from its own
//! code through this API and never patches starboard: its pipelines draw in
//! [`Stage`]s, its own passes are encoded at stages, its WGSL replaces the
//! named hooks, and its post steps finish each view.
//!
//! Rules for every module here and in `starboard-particles`:
//! - Fits `wgpu::Limits::default()` (what every WebGPU browser guarantees)
//!   and runs on one thread.
//! - Never waits on the GPU in a frame; readbacks are mapped and polled.
//! - Converts no colour: only a game's or an opt-in [`post`] step does.
//! - Fixes no vertex format, vertex buffer or material model.
//! - Ships no fog, lighting or sky maths unless a view opts in.
//! - Holds only licensed code and assets; adapted code keeps its notice.

pub mod camera;
pub mod cull;
pub mod frame;
pub mod pipeline;
pub mod post;
pub mod view;
pub mod wgsl;

mod renderer;

#[cfg(feature = "fog")]
pub mod fog;
#[cfg(feature = "shadows")]
pub mod shadows;

/// The maths crate this API's vectors and matrices come from. Starboard is on
/// glam 0.30; a game on another version converts at the boundary, or uses
/// this re-export (`starboard_render::glam::Vec3`) so the types always match.
pub use glam;
pub use view::{
    DepthConvention, DrawCtx, EncodeCtx, FeatureId, FrameInput, GameSlots, Output, PrepareCtx,
    RenderFeature, Renderer, Stage, ViewCamera, ViewCtx, ViewFrame, ViewId, ViewSettings, ViewSize,
    ViewTargets,
};
