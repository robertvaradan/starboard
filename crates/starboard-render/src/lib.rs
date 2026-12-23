//! The render frame shared by games on starboard: views, stages and
//! features, group 0 with game slots, WGSL compose and hooks, post steps,
//! camera maths and culling.
//!
//! Starboard draws nothing on its own. A game adds its look from its own
//! code through this API and never patches starboard: its pipelines draw in
//! [`Stage`]s, its own passes are encoded at stages, its WGSL replaces the
//! named hooks, and its post steps finish each view.
//!
//! # WebGL2 fallback: what works, what doesn't
//!
//! On a GL device ([`Capabilities::is_gl`]) everything here works with these
//! differences; on WebGPU and natively nothing changes.
//!
//! - **One sample.** Views run with `samples` = 1 whatever their settings ask
//!   ([`Renderer::settings`]): WebGL2 has no multisampled textures and wgpu
//!   no depth resolve. Scene depth and `store_depth` are therefore always
//!   single-sample.
//! - **Scene depth** is an `R32Float` copy (it needs `float_targets`; without
//!   it a frame that asks for depth fails with `Err`), bound as an
//!   unfilterable float:
//!   [`view::ViewCtx::scene_depth_wgsl`] declares it with a loading function
//!   that suits every backend; [`view::ViewCtx::scene_depth_layout_entry`]
//!   matches.
//! - **Copies** of depth (the scene depth, a live depth view) are fullscreen
//!   draws.
//! - **No GPU timer** and **no compute**: [`Renderer::set_gpu_timer`] returns
//!   false; `COMPUTE` is taken off group-0 visibilities, and a game slot only
//!   compute sees is left out of the layout (`set_slots` still takes it).
//!   [`pipeline::PipelineKey`] hashes the game's own declaration.
//! - **`Rgba16Float` targets** need `EXT_color_buffer_float`
//!   ([`Capabilities::float_targets`]), else `create_view` is an `Err`.
//! - **sRGB views** (`Output::EguiAs`, `Output::TextureAs`) are a second
//!   texture, filled after the post chain.
//! - **Binding budget** per shader stage (`downlevel_webgl2_defaults`): 16
//!   sampled textures, 16 samplers, 11 uniform buffers, no storage buffers or
//!   textures, 4 bind groups, 16 KiB uniform blocks. Starboard's group 0 uses
//!   2 uniform buffers (3 with `fog`) and no textures; the composite uses one
//!   sampler, one uniform buffer and up to 5 textures in its own group. What
//!   is left is the game's, across its slots and groups.
//! - **Depth textures read without comparing** (`store_depth` in a post step,
//!   a depth view) need `textureSampleLevel` with a non-filtering sampler on
//!   a `texture_2d<f32>` binding: `textureLoad` reads 0 on WebGL2.
//! - **Depth views** have the shapes listed in the `shadows` module docs.
//!
//! Every shader shipped here is checked for translation to GLSL ES 3.0 in the
//! tests.
//!
//! Rules for every module here and in `starboard-particles`:
//! - Fits `wgpu::Limits::default()` (what every WebGPU browser guarantees;
//!   see above for WebGL2) and runs on one thread.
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

mod blit;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod glsl_tests;
mod renderer;

#[cfg(feature = "fog")]
pub mod fog;
#[cfg(feature = "shadows")]
pub mod shadows;

/// The maths crate this API's vectors and matrices come from. Starboard is on
/// glam 0.30; a game on another version converts at the boundary, or uses
/// this re-export (`starboard_render::glam::Vec3`) so the types always match.
pub use glam;
/// What the device can do (see [`Renderer::capabilities`]); shared with
/// `starboard-particles` and the game.
pub use starboard::capabilities::{self, Capabilities};
pub use view::{
    DepthConvention, DrawCtx, EncodeCtx, FeatureId, FrameInput, GameSlots, Output, PrepareCtx,
    RenderFeature, Renderer, Stage, ViewCamera, ViewCtx, ViewFrame, ViewId, ViewSettings, ViewSize,
    ViewTargets,
};
