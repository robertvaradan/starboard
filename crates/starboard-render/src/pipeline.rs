//! A small pipeline cache keyed by what a view's settings fix about a
//! pipeline: colour format, depth format, sample count, depth direction and
//! the view's game slots (their layout and WGSL, which every shader
//! composed for the view includes).
//!
//! A game feature owns its caches (drawing takes `&self`, so pipelines are
//! made in `prepare` or `resize`, where the feature is `&mut`). Two views
//! whose settings agree share their pipelines; views that differ (a main
//! view with 4 samples and a small feed with 1) get one each.
//!
//! ```ignore
//! struct Water { cache: PipelineCache<wgpu::RenderPipeline> }
//! fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<()> {
//!     self.cache.get_or_insert_with(&ctx.view, |key| make_pipeline(ctx.view.device, key));
//!     Ok(())
//! }
//! fn draw(&self, stage: Stage, pass: &mut wgpu::RenderPass<'_>, ctx: &DrawCtx<'_>) {
//!     if let Some(pipeline) = self.cache.get(&ctx.view) { pass.set_pipeline(pipeline); /* ... */ }
//! }
//! ```
use crate::view::{DepthConvention, GameSlots, ViewCtx, ViewSettings};
use std::collections::HashMap;

/// What a pipeline drawing in a view's scene pass must match.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    /// The scene colour target.
    pub hdr_format: wgpu::TextureFormat,
    pub depth_format: wgpu::TextureFormat,
    pub samples: u32,
    /// True for [`DepthConvention::ReverseZInfinite`].
    pub reverse_z: bool,
    /// [`GameSlots::identity`] of the view: its group 0 layout and WGSL, so
    /// two views that differ only in their slots do not share a pipeline.
    pub slots: u64,
}
impl PipelineKey {
    /// The key of a view without game slots. For one with slots use
    /// [`Self::for_slots`], or take [`ViewCtx::pipeline_key`], which has it
    /// from the view at no cost.
    pub fn new(settings: &ViewSettings) -> Self {
        Self::for_slots(settings, &GameSlots::default())
    }
    /// The key of a view made with `settings` and `slots`
    /// (`Renderer::game_slots(view)`); equal to [`ViewCtx::pipeline_key`].
    pub fn for_slots(settings: &ViewSettings, slots: &GameSlots) -> Self {
        Self::with_slots_identity(settings, slots.identity())
    }
    pub(crate) fn with_slots_identity(settings: &ViewSettings, slots: u64) -> Self {
        Self {
            hdr_format: settings.hdr_format,
            depth_format: settings.depth_format,
            samples: settings.samples,
            reverse_z: matches!(settings.depth, DepthConvention::ReverseZInfinite { .. }),
            slots,
        }
    }
    /// The compare function for ordinary geometry.
    pub fn depth_compare(&self) -> wgpu::CompareFunction {
        if self.reverse_z {
            wgpu::CompareFunction::GreaterEqual
        } else {
            wgpu::CompareFunction::Less
        }
    }
    /// The compare function for geometry drawn exactly at the far plane.
    pub fn depth_compare_at_far(&self) -> wgpu::CompareFunction {
        if self.reverse_z {
            wgpu::CompareFunction::GreaterEqual
        } else {
            wgpu::CompareFunction::LessEqual
        }
    }
    /// Depth state for ordinary geometry; `write` turns depth writes on.
    pub fn depth_stencil(&self, write: bool) -> wgpu::DepthStencilState {
        wgpu::DepthStencilState {
            format: self.depth_format,
            depth_write_enabled: write,
            depth_compare: self.depth_compare(),
            stencil: Default::default(),
            bias: Default::default(),
        }
    }
    /// Depth state for a sky or backdrop drawn at the far plane: tested
    /// against the scene, never written.
    pub fn depth_stencil_at_far(&self) -> wgpu::DepthStencilState {
        wgpu::DepthStencilState {
            depth_compare: self.depth_compare_at_far(),
            ..self.depth_stencil(false)
        }
    }
    /// Depth state for a backdrop drawn first, over everything: always
    /// passes, never written.
    pub fn depth_stencil_always(&self) -> wgpu::DepthStencilState {
        wgpu::DepthStencilState {
            depth_compare: wgpu::CompareFunction::Always,
            ..self.depth_stencil(false)
        }
    }
    pub fn multisample(&self) -> wgpu::MultisampleState {
        wgpu::MultisampleState {
            count: self.samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        }
    }
    /// A colour target on the HDR format.
    pub fn color_target(&self, blend: Option<wgpu::BlendState>) -> wgpu::ColorTargetState {
        wgpu::ColorTargetState {
            format: self.hdr_format,
            blend,
            write_mask: wgpu::ColorWrites::ALL,
        }
    }
}

/// Values made for a [`PipelineKey`], made once and kept.
pub struct PipelineCache<T> {
    map: HashMap<PipelineKey, T>,
}
impl<T> Default for PipelineCache<T> {
    fn default() -> Self {
        Self {
            map: HashMap::new(),
        }
    }
}
impl<T> PipelineCache<T> {
    pub fn new() -> Self {
        Self::default()
    }
    /// The value for the view's settings, made by `make` the first time.
    pub fn get_or_insert_with(
        &mut self,
        view: &ViewCtx<'_>,
        make: impl FnOnce(&PipelineKey) -> T,
    ) -> &T {
        let key = view.pipeline_key();
        self.map.entry(key).or_insert_with(|| make(&key))
    }
    /// The value for the view's settings, when it was made.
    pub fn get(&self, view: &ViewCtx<'_>) -> Option<&T> {
        self.map.get(&view.pipeline_key())
    }
    /// Forgets everything (a shader changed, the device was replaced).
    pub fn clear(&mut self) {
        self.map.clear();
    }
    pub fn len(&self) -> usize {
        self.map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}
