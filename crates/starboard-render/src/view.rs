//! Views, stages and the features games plug into them.
//!
//! One [`Renderer`] runs any number of views per frame (a game's main view,
//! a camera feed shown on a screen in the world, ...). Each view has its own
//! camera, settings, targets, features, game slots in group 0 and post chain.
//!
//! Features are per view. A second view runs its own features: a feature
//! that keeps a cached depth view may share it between views (it is not
//! stale on the second), while per-frame work such as a live shadow copy
//! may be skipped there.
//!
//! A frame of one view, in order:
//! 1. `prepare` on every feature (uploads; may ask for a scene copy and/or
//!    the scene depth).
//! 2. [`Stage::Shadow`], then [`Stage::Compute`]: `encode` only, own passes.
//! 3. Scene pass A, into the HDR target (multisampled when `samples > 1`,
//!    resolved in the pass; samples are discarded):
//!    [`Stage::Background`], [`Stage::Opaque`], [`Stage::Sky`], and
//!    [`Stage::Transparent`] when no scene copy was asked for.
//! 4. Only when a feature asked for a scene copy
//!    ([`PrepareCtx::request_scene_copy`]) and/or the scene depth
//!    ([`PrepareCtx::request_scene_depth`]) this frame: A resolves into
//!    [`ViewTargets::scene_copy`] (with one sample, the colour is copied
//!    into it) and the depth attachment is copied whole into
//!    [`DrawCtx::scene_depth`]'s texture, then scene pass B (colour and depth
//!    loaded, so it carries on from A): [`Stage::Refract`], then
//!    [`Stage::Transparent`]. Both requests share one split. The copy
//!    textures are made on the first request; multisampled colour and depth
//!    are stored only on frames that split, so an unused copy costs nothing.
//! 5. [`Stage::Resolved`]: `encode` only, on the resolved HDR texture.
//! 6. The view's post chain into its output (an empty chain copies the HDR
//!    target); an egui view's texture is updated when its output was remade.
//!
//! A view may instead run only step 6 of that list on the HDR picture the
//! last scene left, in the same submit as the other views
//! ([`Renderer::render_with`]): a feed whose scene redraws every other frame
//! but whose grain moves every frame. No feature does anything on such a
//! frame (no `prepare`, no `encode`, no `draw`).
//!
//! Everything that depends on size is remade lazily at the start of
//! [`Renderer::render`]: `set_shown_size` and `set_settings` only record
//! the change, and [`Renderer::size`] answers for it at once.
//! [`Renderer::sync`] applies it without rendering, so the output texture
//! has its final size (and egui its texture id) before the first frame.
//!
//! A view costs its targets, three small uniform buffers and one bind
//! group. Nothing is created per frame but the passes; bind groups are
//! remade only on a slot swap, and nothing waits on the GPU.
//!
//! Within a stage, features run by priority (low first), then in the order
//! they were added.
use anyhow::Result;
use glam::{Mat4, Vec3};
use std::any::Any;

pub use crate::renderer::Renderer;
pub use starboard::msaa::{nearest_samples, supported_samples};
pub use starboard::view_size::ViewSize;

/// Depth for a view. Shadow depth views always use [`DepthConvention::Standard`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DepthConvention {
    /// Infinite far plane, cleared to 0, `GreaterEqual`.
    ReverseZInfinite { near: f32 },
    /// Cleared to 1, `Less`.
    Standard { near: f32, far: f32 },
}
impl DepthConvention {
    pub fn clear(self) -> f32 {
        match self {
            DepthConvention::ReverseZInfinite { .. } => 0.0,
            DepthConvention::Standard { .. } => 1.0,
        }
    }
    pub fn compare(self) -> wgpu::CompareFunction {
        match self {
            DepthConvention::ReverseZInfinite { .. } => wgpu::CompareFunction::GreaterEqual,
            DepthConvention::Standard { .. } => wgpu::CompareFunction::Less,
        }
    }
    /// Compare function for geometry drawn exactly at the far plane (a sky).
    pub fn compare_at_far(self) -> wgpu::CompareFunction {
        match self {
            DepthConvention::ReverseZInfinite { .. } => wgpu::CompareFunction::GreaterEqual,
            DepthConvention::Standard { .. } => wgpu::CompareFunction::LessEqual,
        }
    }
    /// Right-handed perspective matching this convention; `fov_y` in radians.
    pub fn perspective(self, fov_y: f32, aspect: f32) -> Mat4 {
        match self {
            DepthConvention::ReverseZInfinite { near } => {
                Mat4::perspective_infinite_reverse_rh(fov_y, aspect, near)
            }
            DepthConvention::Standard { near, far } => {
                Mat4::perspective_rh(fov_y, aspect, near, far)
            }
        }
    }
    /// Written into the frame block so WGSL can reconstruct positions.
    pub fn wgsl_id(self) -> u32 {
        match self {
            DepthConvention::ReverseZInfinite { .. } => 0,
            DepthConvention::Standard { .. } => 1,
        }
    }
}

/// Where a view's finished picture goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    /// Registered with egui as a native texture, drawn with `filter`; see
    /// [`Renderer::texture_id`].
    Egui { filter: wgpu::FilterMode },
    /// [`Output::Egui`], but egui is given a view of the output texture in
    /// `view_format` instead of in the output format. The pair must be the
    /// same format with and without the sRGB curve (`Rgba8UnormSrgb` and
    /// `Rgba8Unorm`, or the `Bgra8` pair); anything else fails when the
    /// view is made or its settings change.
    ///
    /// The use is a picture whose bytes egui should read as they are: with
    /// output `Rgba8UnormSrgb` and `view_format: Rgba8Unorm`, post steps write
    /// through the sRGB curve (hardware encodes) and egui, which expects
    /// display values, reads those bytes without decoding them again. The
    /// output texture is made with `view_format` among its `view_formats`;
    /// WebGPU allows exactly this pair of formats there. (Downlevel GL
    /// without `DownlevelFlags::VIEW_FORMATS` does not.)
    EguiAs {
        filter: wgpu::FilterMode,
        view_format: wgpu::TextureFormat,
    },
    /// A sampleable texture for the game, such as a screen in the world.
    Texture,
    /// [`Output::Texture`] that also lets the game bind the output in
    /// `view_format` ([`Renderer::output_view_as`]) instead of in the output
    /// format: the same bytes read with or without the sRGB curve, e.g. a
    /// material sampling an `Rgba8UnormSrgb` output as `Rgba8Unorm` so that
    /// it gets the stored bytes undecoded (the cause of a +-1/255 when a
    /// shader decodes, re-encodes and rounds again). The pair must be the
    /// same format with and without the sRGB curve, exactly as for
    /// [`Output::EguiAs`]; anything else fails when the view is made or its
    /// settings change. The output texture is made with `view_format` among
    /// its `view_formats` (not on downlevel GL without
    /// `DownlevelFlags::VIEW_FORMATS`). [`Renderer::output_view`] stays the
    /// view in the output format.
    TextureAs { view_format: wgpu::TextureFormat },
}

impl Output {
    /// The filter egui draws the view with, for the egui outputs.
    pub fn egui_filter(&self) -> Option<wgpu::FilterMode> {
        match *self {
            Output::Egui { filter } | Output::EguiAs { filter, .. } => Some(filter),
            Output::Texture | Output::TextureAs { .. } => None,
        }
    }

    /// The format of the alternate view of the output texture
    /// ([`Output::EguiAs`], [`Output::TextureAs`]).
    pub fn view_format(&self) -> Option<wgpu::TextureFormat> {
        match *self {
            Output::EguiAs { view_format, .. } | Output::TextureAs { view_format } => {
                Some(view_format)
            }
            Output::Egui { .. } | Output::Texture => None,
        }
    }
}

/// Chosen by the game when it creates a view; nothing is picked for it.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewSettings {
    /// Usually `Rgba16Float`.
    pub hdr_format: wgpu::TextureFormat,
    /// Usually `Depth32Float`.
    pub depth_format: wgpu::TextureFormat,
    pub depth: DepthConvention,
    /// 1, 2, 4 or 8. See [`supported_samples`] for what an adapter allows.
    pub samples: u32,
    pub size: ViewSize,
    /// What the last post step writes (an sRGB format, or a plain one
    /// holding display values). With an empty post chain it must equal
    /// `hdr_format` and the target must not be scaled or capped, or
    /// [`Renderer::render`] fails for the view: a copy cannot convert or
    /// resize. (Checked at render, since the chain is set after the view
    /// is made.) The output texture is the view's shown size.
    pub output_format: wgpu::TextureFormat,
    pub output: Output,
    /// Keep the scene depth after the scene passes, so later passes can
    /// depth-test against it (read-only attachment) and post steps receive
    /// it. Default off: depth is discarded after the resolve.
    pub store_depth: bool,
}
impl Default for ViewSettings {
    /// Rgba16Float HDR, Depth32Float standard depth (near 0.05, far 1000),
    /// one sample, unscaled, Rgba8UnormSrgb into egui (linear filter),
    /// depth not stored.
    fn default() -> Self {
        Self {
            hdr_format: wgpu::TextureFormat::Rgba16Float,
            depth_format: wgpu::TextureFormat::Depth32Float,
            depth: DepthConvention::Standard {
                near: 0.05,
                far: 1000.0,
            },
            samples: 1,
            size: ViewSize::lines(None),
            output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            output: Output::Egui {
                filter: wgpu::FilterMode::Linear,
            },
            store_depth: false,
        }
    }
}

/// A game's own entries in group 0, after starboard's (bindings 0..16).
/// Group 0 is set without dynamic offsets, so these entries can't use them;
/// per-draw data with offsets belongs in the game's own groups.
/// Starboard-owned shaders (particles, the standard fog) see them too, so
/// this is where a game's per-view environment goes: fog, lights, extra
/// depth maps.
#[derive(Clone, Debug, Default)]
pub struct GameSlots {
    /// Bindings must be 16 or above.
    pub entries: Vec<wgpu::BindGroupLayoutEntry>,
    /// WGSL declaring them, e.g. `@group(0) @binding(16) var<uniform> env: Env;`
    /// plus any structs they use. Added to every shader composed for the view.
    pub wgsl: String,
}

impl GameSlots {
    /// A number that is equal for equal slots (layout entries and WGSL) in
    /// this process. Pipelines cached per view
    /// ([`crate::pipeline::PipelineKey`]) tell views with different slots
    /// apart by it. The renderer computes it once, when the view is made.
    pub fn identity(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.entries.hash(&mut hasher);
        self.wgsl.hash(&mut hasher);
        hasher.finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewCamera {
    pub view: Mat4,
    pub projection: Mat4,
    pub eye: Vec3,
}

/// One view's part of a frame: its camera and this frame's clear colour
/// (which may change every frame without remaking anything).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewFrame {
    pub view: ViewId,
    pub camera: ViewCamera,
    pub clear: wgpu::Color,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameInput {
    /// Seconds, as the game counts them (paused, slowed or captured).
    pub time: f32,
    pub frame: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage {
    /// `encode`: own depth passes (shadow maps, press maps).
    Shadow,
    /// `encode`: compute passes (particles, bakes).
    Compute,
    /// `draw`, first in pass A: drawn behind everything, depth `Always`.
    Background,
    /// `draw`, pass A.
    Opaque,
    /// `draw`, pass A, after opaque geometry, at the far plane.
    Sky,
    /// `draw`, first in pass B, only when a scene copy was asked for: can
    /// sample [`ViewTargets::scene_copy`] (refraction, see-through surfaces).
    Refract,
    /// `draw`, last scene stage: pass B when there is one, else pass A.
    Transparent,
    /// `encode`: on the resolved HDR texture, before the post chain.
    Resolved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewId(pub(crate) u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FeatureId(pub(crate) u32);

/// What every context offers about the view being drawn.
#[derive(Clone, Copy)]
pub struct ViewCtx<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub view: ViewId,
    pub settings: &'a ViewSettings,
    /// What the device can do ([`Renderer::capabilities`]).
    pub capabilities: &'a crate::Capabilities,
    /// Target size in pixels, after scale and caps.
    pub size: [u32; 2],
    pub camera: &'a ViewCamera,
    pub input: &'a FrameInput,
    /// Group 0: starboard's frame entries plus the view's game slots.
    pub frame_layout: &'a wgpu::BindGroupLayout,
    /// What the view's game slots were declared with (layout entries and
    /// WGSL), so a feature can build its pipeline layouts and compose its
    /// shaders for the view without the game passing them again. A borrow;
    /// nothing is copied per frame.
    pub game_slots: &'a GameSlots,
    /// [`GameSlots::identity`] of `game_slots`, computed when the view was
    /// made.
    pub slots_identity: u64,
    pub frame_group: &'a wgpu::BindGroup,
}
impl ViewCtx<'_> {
    /// [`crate::wgsl::compose`] for this view: its game slots, the `hooks`
    /// the game uses, library `modules` and the shader's own `game` source.
    pub fn compose(
        &self,
        hooks: &crate::wgsl::Hooks,
        modules: &[crate::wgsl::Module],
        game: &str,
    ) -> String {
        crate::wgsl::compose(self.game_slots, hooks, modules, game)
    }

    /// The bind group layout entry for the scene depth
    /// ([`DrawCtx::scene_depth`]) at `binding`: depth sample type, 2D,
    /// multisampled when the view is. On GL (WebGL2) the depth is bound as
    /// an unfilterable float instead, which is what
    /// [`Self::scene_depth_wgsl_type`] declares there.
    pub fn scene_depth_layout_entry(
        &self,
        binding: u32,
        visibility: wgpu::ShaderStages,
    ) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: if self.capabilities.is_gl() {
                    wgpu::TextureSampleType::Float { filterable: false }
                } else {
                    wgpu::TextureSampleType::Depth
                },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: self.settings.samples > 1,
            },
            count: None,
        }
    }

    /// The WGSL type of the scene depth: `texture_depth_2d`, or
    /// `texture_depth_multisampled_2d` when the view has several samples.
    /// On GL the view is of an `R32Float` copy, `texture_2d<f32>`, so
    /// `textureLoad` gives a `vec4` whose `x` is the depth (GL views are
    /// single-sample).
    /// [`Self::scene_depth_wgsl`] hides the difference.
    pub fn scene_depth_wgsl_type(&self) -> &'static str {
        if self.capabilities.is_gl() {
            "texture_2d<f32>"
        } else if self.settings.samples > 1 {
            "texture_depth_multisampled_2d"
        } else {
            "texture_depth_2d"
        }
    }

    /// WGSL declaring the scene depth at `group` / `binding` and
    /// `fn sb_load_scene_depth(pixel: vec2<i32>) -> f32` reading it (sample 0
    /// with several samples), right on every backend. Bind it with
    /// [`Self::scene_depth_layout_entry`].
    pub fn scene_depth_wgsl(&self, group: u32, binding: u32) -> String {
        let channel = if self.capabilities.is_gl() { ".x" } else { "" };
        format!(
            "@group({group}) @binding({binding}) var sb_scene_depth_map: {};\n\
             fn sb_load_scene_depth(pixel: vec2<i32>) -> f32 {{\n\
             return textureLoad(sb_scene_depth_map, pixel, 0){channel};\n}}\n",
            self.scene_depth_wgsl_type()
        )
    }

    /// What pipelines for this view must match; see [`crate::pipeline`]:
    /// the view's formats, sample count, depth direction and game slots.
    pub fn pipeline_key(&self) -> crate::pipeline::PipelineKey {
        crate::pipeline::PipelineKey::with_slots_identity(self.settings, self.slots_identity)
    }
}

pub struct PrepareCtx<'a> {
    pub view: ViewCtx<'a>,
    pub(crate) scene_copy: &'a mut bool,
    pub(crate) scene_depth: &'a mut bool,
}
impl PrepareCtx<'_> {
    /// Split the scene into passes A and B this frame (see the module docs).
    pub fn request_scene_copy(&mut self) {
        *self.scene_copy = true;
    }

    /// Split the scene into passes A and B this frame, like
    /// [`Self::request_scene_copy`], and hand pass B the depth pass A wrote
    /// as [`DrawCtx::scene_depth`] ([`Stage::Refract`] and
    /// [`Stage::Transparent`]): soft particles, depth fades. A frame in
    /// which nobody asks makes no texture, no copy and no split; the texture
    /// is made on the first request, kept, and remade with the targets.
    /// Needs a `Depth32Float` or `Depth16Unorm` view (`render` fails
    /// otherwise). Both requests in one frame share one split.
    pub fn request_scene_depth(&mut self) {
        *self.scene_depth = true;
    }
}

/// The view's targets, for passes a feature encodes itself.
pub struct ViewTargets<'a> {
    /// Resolved HDR colour.
    pub hdr: &'a wgpu::TextureView,
    pub hdr_texture: &'a wgpu::Texture,
    /// Multisampled colour; None with one sample.
    pub multisampled: Option<&'a wgpu::TextureView>,
    /// Scene depth (multisampled with the view). Holds the scene only at
    /// [`Stage::Resolved`] and only with `store_depth`.
    pub depth: &'a wgpu::TextureView,
    /// The scene as pass A left it, on frames that asked for a copy.
    pub scene_copy: Option<&'a wgpu::TextureView>,
    /// The depth pass A left, on frames that asked for it with
    /// [`PrepareCtx::request_scene_depth`]; see [`DrawCtx::scene_depth`].
    pub scene_depth: Option<&'a wgpu::TextureView>,
}

pub struct EncodeCtx<'a> {
    pub view: ViewCtx<'a>,
    pub encoder: &'a mut wgpu::CommandEncoder,
    pub targets: ViewTargets<'a>,
}

/// Drawing inside starboard's scene pass. Group 0 is already set.
pub struct DrawCtx<'a> {
    pub view: ViewCtx<'a>,
    /// The colour pass A left, in pass B on frames that called
    /// [`PrepareCtx::request_scene_copy`]; `None` otherwise and in pass A.
    pub scene_copy: Option<&'a wgpu::TextureView>,
    /// The depth pass A wrote, in pass B ([`Stage::Refract`] and
    /// [`Stage::Transparent`]) on frames where a feature called
    /// [`PrepareCtx::request_scene_depth`]; `None` otherwise and in pass A.
    /// It is a copy: pass B's own depth attachment is separate, so reading
    /// this while depth-testing against the live depth is fine. Values are in
    /// the view's depth convention (`DepthConvention::clear` is "nothing
    /// drawn": 0 reverse-Z, 1 standard).
    ///
    /// Declare it in a shader as `texture_depth_2d` with one sample and
    /// `texture_depth_multisampled_2d` with more ([`ViewCtx::scene_depth_wgsl_type`]);
    /// the layout entry is [`ViewCtx::scene_depth_layout_entry`]. Read it with
    /// `textureLoad(depth, vec2<i32>(frag_coord.xy), 0)` (the last argument is
    /// the sample index with several samples, the mip level with one); a
    /// depth texture cannot be read through a filtering sampler.
    pub scene_depth: Option<&'a wgpu::TextureView>,
}
impl DrawCtx<'_> {
    /// Whether [`Self::scene_depth`] has several samples, so that the shader
    /// must declare `texture_depth_multisampled_2d`.
    pub fn scene_depth_multisampled(&self) -> bool {
        self.view.settings.samples > 1
    }
}

/// A game's rendering, registered on a view. Every method is optional.
pub trait RenderFeature: Any {
    fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<()> {
        let _ = ctx;
        Ok(())
    }
    /// Called at [`Stage::Shadow`], [`Stage::Compute`] and [`Stage::Resolved`].
    fn encode(&mut self, stage: Stage, ctx: &mut EncodeCtx<'_>) -> Result<()> {
        let _ = (stage, ctx);
        Ok(())
    }
    /// Called at the drawing stages, inside starboard's pass. Pipelines must
    /// match the view's formats, sample count and depth convention.
    fn draw(&self, stage: Stage, pass: &mut wgpu::RenderPass<'_>, ctx: &DrawCtx<'_>) {
        let _ = (stage, pass, ctx);
    }
    /// The view's targets were remade at a new size.
    fn resize(&mut self, ctx: &ViewCtx<'_>) -> Result<()> {
        let _ = ctx;
        Ok(())
    }
}
