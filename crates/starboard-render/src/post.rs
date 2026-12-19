//! A view's post chain: the steps from its resolved HDR picture to its output.
//!
//! Starboard converts no colour itself. With an empty chain the HDR target
//! is copied, so it must already match the output in format and size
//! (checked when the view renders). Otherwise each step
//! reads the previous picture and writes the next; the last writes the
//! output. A step may change size (upscaling from a line cap) and format.
//!
//! Opt-in steps behind the `post` feature:
//! - `Composite`: optional glow pyramid (weights set by the game), a filmic
//!   curve, then the game's grade. Written for starboard; no code from other
//!   projects, so no extra notice.
use anyhow::Result;

/// What a step is created or resized for.
pub struct PostSetup<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub input_format: wgpu::TextureFormat,
    pub input_size: [u32; 2],
    pub output_format: wgpu::TextureFormat,
    pub output_size: [u32; 2],
    /// The view's sample count, for steps that draw into the scene depth.
    pub samples: u32,
    /// The view of the picture this step reads (and, for an in-place step,
    /// draws onto), with [`Self::input_format`] and [`Self::input_size`]. It
    /// is the very view the step's `PostCtx::input` is at every `encode`
    /// until the next `resize`, so a step may build bind groups on it here.
    /// The chain gives every step a fresh setup, and calls `resize`, when
    /// the view's targets are remade (resize, new settings) and when the
    /// chain is replaced; nothing else changes a step's input.
    pub input: &'a wgpu::TextureView,
}

pub struct PostCtx<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub encoder: &'a mut wgpu::CommandEncoder,
    pub input: &'a wgpu::TextureView,
    pub input_size: [u32; 2],
    /// The scene depth, only when the view stores depth.
    pub depth: Option<&'a wgpu::TextureView>,
    pub output: &'a wgpu::TextureView,
    pub output_format: wgpu::TextureFormat,
    pub output_size: [u32; 2],
    pub frame: u64,
    pub time: f32,
}

pub trait PostStep {
    /// What this step writes. Starboard makes the targets between steps.
    fn output_format(&self, setup: &PostSetup<'_>) -> wgpu::TextureFormat {
        setup.output_format
    }
    /// Draws onto its input instead of into a new target (smoke resolved
    /// over the scene before glow). The input is then passed on.
    fn in_place(&self) -> bool {
        false
    }
    fn resize(&mut self, setup: &PostSetup<'_>) -> Result<()>;
    fn encode(&mut self, ctx: &mut PostCtx<'_>) -> Result<()>;
}

#[cfg(feature = "post")]
pub mod composite;
