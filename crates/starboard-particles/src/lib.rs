//! GPU particles on starboard-render.
//!
//! The base holds particle states on the GPU, runs the game's recipes in
//! compute passes and draws them with instanced meshes. Recipes are WGSL
//! the game writes; slot counts are written once, in Rust, and the WGSL
//! constants and dispatch are generated from them.
//!
//! Same rules as starboard-render: default WebGPU limits, one thread, no
//! GPU readback in a frame, no colour conversion. Every particle shader is
//! composed for its view, so it sees group 0 (the frame and the view's game
//! slots) and calls `sb_light` and `sb_fog(color, world, SB_PARTICLE)`.
//!
//! Bind groups of particle pipelines: 0 = the view's frame; 1 = particle
//! states and instances (starboard's); 2 = the game's [`base::ParticleSlots`].
//!
//! Particles are hard-edged and depth-tested against the scene. Soft edges
//! that sample the scene depth may come later, opt-in.
//!
//! [`base::Particles`] is a [`starboard_render::RenderFeature`]; its smoke is
//! a post step ([`base::SmokeResolve`]) that a game places before the
//! composite in its chain. Layers: [`oneshot`] (feature `oneshot`) and
//! `continuous` (feature `continuous`).
//!
//! Without compute shaders (WebGL2) particles simulate on the CPU and draw
//! from data textures. The API and the draws' WGSL are the same; a game adds
//! a CPU version of each compute recipe it wrote
//! ([`base::Particles::set_cpu_recipe`]). See `docs/cpu-path.md`.
/// The maths crate this API's vectors and matrices come from (glam 0.30, the
/// same as `starboard_render::glam`). Use this re-export, or the same
/// version, so a game's `Vec3` is the one these functions take.
pub use starboard_render::glam;
pub mod base;
#[cfg(feature = "continuous")]
pub mod continuous;
#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    feature = "continuous",
    feature = "oneshot"
))]
mod cpu_tests;
#[cfg(all(test, not(target_arch = "wasm32"), feature = "continuous"))]
mod glsl_tests;
#[cfg(feature = "oneshot")]
pub mod oneshot;
