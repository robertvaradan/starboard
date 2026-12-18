//! GPU particles on starboard-render. API STUBS for review.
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
// Stubs: arguments and fields are unused until the bodies are written.
#![allow(unused_variables, dead_code, clippy::ptr_arg)]
pub mod base;
#[cfg(feature = "continuous")]
pub mod continuous;
#[cfg(feature = "oneshot")]
pub mod oneshot;
