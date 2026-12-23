//! The [`Renderer`]: owns the views and runs a frame (see [`crate::view`]).
use crate::Capabilities;
use crate::blit::{Blit, SCENE_DEPTH_GL};
use crate::frame::{self, BINDING_FRAME, BINDING_LIGHTING, SbFrame, SbLighting};
use crate::post::{PostCtx, PostSetup, PostStep};
use crate::view::{
    DepthConvention, DrawCtx, EncodeCtx, FeatureId, FrameInput, GameSlots, Output, PrepareCtx,
    RenderFeature, Stage, ViewCamera, ViewCtx, ViewFrame, ViewId, ViewSettings, ViewTargets,
};
use crate::wgsl::{FrameLighting, GAME_SLOT_START};
use anyhow::{Context, Result, bail, ensure};
use eframe::egui_wgpu;
use std::any::Any;
use std::collections::BTreeSet;

struct FeatureSlot {
    id: FeatureId,
    priority: i32,
    feature: Box<dyn RenderFeature>,
    /// Has been told the targets' size.
    sized: bool,
}

#[derive(Clone, Debug, PartialEq)]
struct TargetKey {
    size: [u32; 2],
    hdr_format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    samples: u32,
    store_depth: bool,
}

struct Targets {
    key: TargetKey,
    hdr: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    msaa: Option<(wgpu::Texture, wgpu::TextureView)>,
    depth: wgpu::Texture,
    depth_view: wgpu::TextureView,
}

#[derive(Clone, Debug, PartialEq)]
struct OutputKey {
    size: [u32; 2],
    format: wgpu::TextureFormat,
    output: Output,
}

struct OutputTarget {
    key: OutputKey,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// The alternate view: `view`, or one in the format the output asked
    /// for ([`Output::EguiAs`], [`Output::TextureAs`]). egui reads it when
    /// there is an `egui_id`.
    egui_view: wgpu::TextureView,
    egui_id: Option<egui::TextureId>,
    /// GL only: the alternate view is a second texture, drawn from
    /// `texture` after the post chain.
    alias: Option<Alias>,
}

/// GL cannot view a texture in the other sRGB format, so the bytes are
/// copied into a second texture of that format.
struct Alias {
    blit: Blit,
    group: wgpu::BindGroup,
}

struct SceneCopy {
    view: wgpu::TextureView,
    texture: wgpu::Texture,
}

/// The scene's depth as pass A left it, for pass B to sample.
struct SceneDepth {
    view: wgpu::TextureView,
    texture: wgpu::Texture,
}

/// Which copies of pass A this frame's features asked for.
#[derive(Clone, Copy, Default)]
struct Split {
    colour: bool,
    depth: bool,
}
impl Split {
    fn any(self) -> bool {
        self.colour || self.depth
    }
}

struct PostMid {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// What a step reads and writes, worked out when the chain is (re)built.
struct PostPlan {
    in_place: bool,
    input_size: [u32; 2],
    output_format: wgpu::TextureFormat,
    output_size: [u32; 2],
    /// The target between this step and the next (never the last).
    mid: Option<PostMid>,
}

#[derive(Default)]
struct PostChain {
    steps: Vec<Box<dyn PostStep>>,
    plan: Vec<PostPlan>,
    /// Steps get `resize` and the plan is rebuilt at the next render.
    dirty: bool,
}

pub(crate) struct ViewState {
    settings: ViewSettings,
    caps: Capabilities,
    /// Game-slot bindings left out of the layout (visible only to compute,
    /// on a device without it).
    dropped: BTreeSet<u32>,
    slots: GameSlots,
    /// [`GameSlots::identity`], computed once.
    slots_identity: u64,
    shown: [u32; 2],
    layout: wgpu::BindGroupLayout,
    group: Option<wgpu::BindGroup>,
    frame_buffer: wgpu::Buffer,
    lighting_buffer: wgpu::Buffer,
    lighting: FrameLighting,
    lighting_dirty: bool,
    #[cfg(feature = "fog")]
    fog_buffer: wgpu::Buffer,
    #[cfg(feature = "fog")]
    pub(crate) fog: crate::fog::StandardFog,
    #[cfg(feature = "fog")]
    pub(crate) fog_dirty: bool,
    targets: Targets,
    scene_copy: Option<SceneCopy>,
    scene_depth: Option<SceneDepth>,
    /// The HDR target holds the scene of an earlier render (and the targets
    /// were not remade since), so a frame may run the post chain alone.
    scene_held: bool,
    /// [`Renderer::sync`] remade the targets and the features have not been
    /// told yet.
    resized: bool,
    output: OutputTarget,
    features: Vec<FeatureSlot>,
    post: PostChain,
    camera: ViewCamera,
    input: FrameInput,
    /// The latest GPU time of the view, milliseconds.
    gpu_ms: Option<f32>,
}

/// Opt-in GPU timing of every view in a render call.
struct Timing {
    timer: starboard::gpu_timer::GpuTimer,
    /// Timestamps the timer holds, two per view.
    capacity: u32,
    /// Measure frames whose number is a multiple of this.
    every: u64,
    /// Views (and their timestamp pair) of the frame whose reading is in
    /// flight.
    pending: Vec<(ViewId, u32)>,
    /// The ticks last attributed, to notice a new reading.
    seen: Vec<u64>,
}

/// Owns the views; the game owns the device and queue (from eframe).
pub struct Renderer {
    caps: Capabilities,
    /// GL only: the copy of the scene depth.
    depth_copy: Option<Blit>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    views: Vec<Option<ViewState>>,
    next_feature: u32,
    timing: Option<Timing>,
}

fn texture_2d(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    samples: u32,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

/// The output texture, its default view, the view egui reads and, on GL with
/// an alternate format, the copy that fills the latter.
fn make_output(
    device: &wgpu::Device,
    key: &OutputKey,
    gl: bool,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::TextureView,
    Option<Alias>,
) {
    let egui_format = key
        .output
        .view_format()
        .filter(|&format| format != key.format);
    let view_formats: &[wgpu::TextureFormat] = match &egui_format {
        Some(format) if !gl => std::slice::from_ref(format),
        _ => &[],
    };
    let size = wgpu::Extent3d {
        width: key.size[0],
        height: key.size[1],
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("starboard output"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: key.format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats,
    });
    let view = texture.create_view(&Default::default());
    let mut alias = None;
    let egui_view = match egui_format {
        Some(format) if gl => {
            let copy = texture_2d(
                device,
                "starboard output alias",
                key.size,
                format,
                1,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            let blit = Blit::color(device, format);
            let group = blit.bind(device, &view);
            alias = Some(Alias { blit, group });
            copy.create_view(&Default::default())
        }
        Some(format) => texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("starboard output for egui"),
            format: Some(format),
            ..Default::default()
        }),
        None => view.clone(),
    };
    (texture, view, egui_view, alias)
}

fn make_targets(device: &wgpu::Device, key: TargetKey, gl: bool) -> Targets {
    let attach = wgpu::TextureUsages::RENDER_ATTACHMENT;
    let hdr = texture_2d(
        device,
        "starboard hdr",
        key.size,
        key.hdr_format,
        1,
        attach
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
    );
    let hdr_view = hdr.create_view(&Default::default());
    let msaa = (key.samples > 1).then(|| {
        let texture = texture_2d(
            device,
            "starboard hdr samples",
            key.size,
            key.hdr_format,
            key.samples,
            attach,
        );
        let view = texture.create_view(&Default::default());
        (texture, view)
    });
    // COPY_SRC lets a feature ask for the scene depth in pass B
    // (`PrepareCtx::request_scene_depth`); it costs nothing otherwise. GL
    // copies depth by drawing from it instead, and has no multisampled
    // textures, only multisampled attachments.
    let depth_usage = if gl {
        attach | wgpu::TextureUsages::TEXTURE_BINDING
    } else if key.store_depth {
        attach | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC
    } else {
        attach | wgpu::TextureUsages::COPY_SRC
    };
    let depth = texture_2d(
        device,
        "starboard depth",
        key.size,
        key.depth_format,
        key.samples,
        depth_usage,
    );
    let depth_view = depth.create_view(&Default::default());
    Targets {
        key,
        hdr,
        hdr_view,
        msaa,
        depth,
        depth_view,
    }
}

fn validate_settings(settings: &ViewSettings, caps: &Capabilities) -> Result<()> {
    ensure!(
        caps.float_targets || !is_float_colour(settings.hdr_format),
        "{:?} cannot be rendered to on this device (WebGL2 without EXT_color_buffer_float); \
         see Renderer::capabilities().float_targets",
        settings.hdr_format
    );
    ensure!(
        matches!(settings.samples, 1 | 2 | 4 | 8),
        "Sample count {} is not 1, 2, 4 or 8",
        settings.samples
    );
    ensure!(
        settings.depth_format.has_depth_aspect() && !settings.depth_format.has_stencil_aspect(),
        "{:?} is not a depth-only format",
        settings.depth_format
    );
    if let Some(view_format) = settings.output.view_format() {
        ensure!(
            view_format.remove_srgb_suffix() == settings.output_format.remove_srgb_suffix(),
            "The output view format {view_format:?} must be {:?} with or without the sRGB curve",
            settings.output_format
        );
    }
    ensure!(
        settings.size.scale > 0.0 && settings.size.scale.is_finite(),
        "View scale {} is not a positive number",
        settings.size.scale
    );
    Ok(())
}

fn is_float_colour(format: wgpu::TextureFormat) -> bool {
    use wgpu::TextureFormat::*;
    matches!(
        format,
        R16Float | Rg16Float | Rgba16Float | R32Float | Rg32Float | Rgba32Float | Rg11b10Ufloat
    )
}

/// The group-0 entries for a device: without compute, stages only compute
/// has are taken off, and an entry left with no stage is left out. Returns
/// the bindings left out.
fn fit_entries(
    entries: Vec<wgpu::BindGroupLayoutEntry>,
    compute: bool,
) -> (Vec<wgpu::BindGroupLayoutEntry>, BTreeSet<u32>) {
    let mut dropped = BTreeSet::new();
    if compute {
        return (entries, dropped);
    }
    let kept = entries
        .into_iter()
        .filter_map(|mut entry| {
            entry.visibility.remove(wgpu::ShaderStages::COMPUTE);
            if entry.visibility.is_empty() {
                dropped.insert(entry.binding);
                None
            } else {
                Some(entry)
            }
        })
        .collect();
    (kept, dropped)
}

/// The settings the view runs with: on GL one sample, whatever was asked
/// for (see the crate docs).
fn effective(mut settings: ViewSettings, caps: &Capabilities) -> ViewSettings {
    if caps.is_gl() {
        settings.samples = 1;
    }
    settings
}

fn validate_slots(slots: &GameSlots) -> Result<()> {
    let mut seen = BTreeSet::new();
    for entry in &slots.entries {
        ensure!(
            entry.binding >= GAME_SLOT_START,
            "Game slot binding {} is below {GAME_SLOT_START}, which starboard owns",
            entry.binding
        );
        ensure!(
            seen.insert(entry.binding),
            "Game slot binding {} is declared twice",
            entry.binding
        );
    }
    Ok(())
}

impl ViewState {
    /// Size of the scene targets and of the output, both within the device.
    fn sizes(&self, device: &wgpu::Device) -> ([u32; 2], [u32; 2]) {
        let limit = device.limits().max_texture_dimension_2d;
        let shown = self.shown.map(|side| side.clamp(1, limit));
        let target = self
            .settings
            .size
            .target(shown)
            .map(|side| side.clamp(1, limit));
        (target, shown)
    }

    fn target_key(&self, device: &wgpu::Device) -> TargetKey {
        TargetKey {
            size: self.sizes(device).0,
            hdr_format: self.settings.hdr_format,
            depth_format: self.settings.depth_format,
            samples: self.settings.samples,
            store_depth: self.settings.store_depth,
        }
    }

    fn output_key(&self, device: &wgpu::Device) -> OutputKey {
        OutputKey {
            size: self.sizes(device).1,
            format: self.settings.output_format,
            output: self.settings.output,
        }
    }

    fn view_ctx<'a>(
        &'a self,
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        id: ViewId,
    ) -> ViewCtx<'a> {
        ViewCtx {
            device,
            queue,
            view: id,
            settings: &self.settings,
            capabilities: &self.caps,
            size: self.targets.key.size,
            camera: &self.camera,
            input: &self.input,
            frame_layout: &self.layout,
            game_slots: &self.slots,
            slots_identity: self.slots_identity,
            frame_group: self.group.as_ref().expect("checked before the frame"),
        }
    }

    fn view_targets(&self, split: Split) -> ViewTargets<'_> {
        ViewTargets {
            hdr: &self.targets.hdr_view,
            hdr_texture: &self.targets.hdr,
            multisampled: self.targets.msaa.as_ref().map(|m| &m.1),
            depth: &self.targets.depth_view,
            scene_copy: self
                .scene_copy
                .as_ref()
                .filter(|_| split.colour)
                .map(|copy| &copy.view),
            scene_depth: self
                .scene_depth
                .as_ref()
                .filter(|_| split.depth)
                .map(|depth| &depth.view),
        }
    }

    fn build_group(
        &self,
        device: &wgpu::Device,
        game: &[wgpu::BindGroupEntry<'_>],
    ) -> wgpu::BindGroup {
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: BINDING_FRAME,
                resource: self.frame_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: BINDING_LIGHTING,
                resource: self.lighting_buffer.as_entire_binding(),
            },
        ];
        #[cfg(feature = "fog")]
        entries.push(wgpu::BindGroupEntry {
            binding: frame::BINDING_FOG,
            resource: self.fog_buffer.as_entire_binding(),
        });
        entries.extend(
            game.iter()
                .filter(|e| !self.dropped.contains(&e.binding))
                .cloned(),
        );
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("starboard frame"),
            layout: &self.layout,
            entries: &entries,
        })
    }

    /// Remakes whatever the settings or shown size changed. Returns whether
    /// the scene targets were remade.
    fn sync(&mut self, device: &wgpu::Device, egui: &mut egui_wgpu::Renderer) -> bool {
        let mut remade = false;
        let key = self.target_key(device);
        if key != self.targets.key {
            self.targets = make_targets(device, key, self.caps.is_gl());
            self.scene_copy = None;
            self.scene_depth = None;
            self.scene_held = false;
            self.post.dirty = true;
            remade = true;
        }
        let key = self.output_key(device);
        if key != self.output.key {
            let (texture, view, egui_view, alias) = make_output(device, &key, self.caps.is_gl());
            match (key.output.egui_filter(), self.output.egui_id) {
                (Some(filter), Some(id)) => {
                    egui.update_egui_texture_from_wgpu_texture(device, &egui_view, filter, id)
                }
                (Some(filter), None) => {
                    self.output.egui_id =
                        Some(egui.register_native_texture(device, &egui_view, filter));
                }
                (None, Some(id)) => {
                    egui.free_texture(&id);
                    self.output.egui_id = None;
                }
                (None, None) => {}
            }
            self.output.texture = texture;
            self.output.view = view;
            self.output.egui_view = egui_view;
            self.output.alias = alias;
            self.output.key = key;
            self.post.dirty = true;
        }
        remade
    }

    fn ensure_scene_copy(&mut self, device: &wgpu::Device) {
        if self.scene_copy.is_none() {
            let texture = texture_2d(
                device,
                "starboard scene copy",
                self.targets.key.size,
                self.settings.hdr_format,
                1,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST,
            );
            let view = texture.create_view(&Default::default());
            self.scene_copy = Some(SceneCopy { view, texture });
        }
    }

    fn ensure_scene_depth(&mut self, device: &wgpu::Device) -> Result<()> {
        if self.scene_depth.is_none() {
            let format = self.settings.depth_format;
            ensure!(
                matches!(
                    format,
                    wgpu::TextureFormat::Depth32Float | wgpu::TextureFormat::Depth16Unorm
                ),
                "The scene depth can be copied only in Depth32Float or Depth16Unorm, not {format:?}"
            );
            let gl = self.caps.is_gl();
            ensure!(
                !gl || self.caps.float_targets,
                "The scene depth on GL is an R32Float copy, which needs EXT_color_buffer_float"
            );
            let texture = texture_2d(
                device,
                "starboard scene depth",
                self.targets.key.size,
                if gl { SCENE_DEPTH_GL } else { format },
                self.settings.samples,
                // Multisampled textures must be render attachments too.
                wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | if gl {
                        wgpu::TextureUsages::empty()
                    } else {
                        wgpu::TextureUsages::COPY_DST
                    },
            );
            let view = texture.create_view(&wgpu::TextureViewDescriptor {
                aspect: if gl {
                    wgpu::TextureAspect::All
                } else {
                    wgpu::TextureAspect::DepthOnly
                },
                ..Default::default()
            });
            self.scene_depth = Some(SceneDepth { view, texture });
        }
        Ok(())
    }

    /// Works out every step's formats and sizes, makes the targets between
    /// steps and tells the steps. Fails when the chain cannot reach the
    /// output (see [`ViewSettings::output_format`]).
    /// Builds the chain's plan and targets. A chain that fails stays dirty,
    /// so that every render reports why instead of carrying on with half a
    /// plan.
    fn rebuild_post(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<()> {
        let result = scoped(device, || self.plan_post(device, queue));
        if result.is_err() {
            self.post.dirty = true;
        }
        result
    }

    fn plan_post(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<()> {
        self.post.dirty = false;
        self.post.plan.clear();
        let mut format = self.settings.hdr_format;
        let mut size = self.targets.key.size;
        let output_size = self.output.key.size;
        let output_format = self.settings.output_format;
        let count = self.post.steps.len();
        // The view the next step reads; it stays the same until a step that
        // is not in place makes the next one.
        let mut input = self.targets.hdr_view.clone();
        for (i, step) in self.post.steps.iter_mut().enumerate() {
            let last = i + 1 == count;
            let in_place = step.in_place();
            let mut setup = PostSetup {
                device,
                queue,
                input_format: format,
                input_size: size,
                output_format: if last && !in_place {
                    output_format
                } else {
                    format
                },
                output_size: if last && !in_place { output_size } else { size },
                samples: self.settings.samples,
                input: &input,
            };
            if in_place {
                step.resize(&setup)?;
                self.post.plan.push(PostPlan {
                    in_place,
                    input_size: size,
                    output_format: format,
                    output_size: size,
                    mid: None,
                });
                continue;
            }
            setup.output_format = step.output_format(&setup);
            if last {
                ensure!(
                    setup.output_format == output_format,
                    "The last post step writes {:?} but the view's output is {:?}",
                    setup.output_format,
                    output_format
                );
            }
            step.resize(&setup)?;
            let (out_format, out_size) = (setup.output_format, setup.output_size);
            let mid = (!last).then(|| {
                let texture = texture_2d(
                    device,
                    "starboard post",
                    out_size,
                    out_format,
                    1,
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                );
                let view = texture.create_view(&Default::default());
                PostMid { texture, view }
            });
            self.post.plan.push(PostPlan {
                in_place,
                input_size: size,
                output_format: out_format,
                output_size: out_size,
                mid,
            });
            if let Some(mid) = self.post.plan.last().and_then(|plan| plan.mid.as_ref()) {
                input = mid.view.clone();
            }
            format = out_format;
            size = out_size;
        }
        let ends_in_output = self.post.plan.last().is_some_and(|plan| !plan.in_place);
        if !ends_in_output {
            ensure!(
                format == output_format && size == output_size,
                "With no post step writing the output, the picture ({format:?}, {size:?}) is \
                 copied to it and must match it exactly ({output_format:?}, {output_size:?}): \
                 starboard converts and resizes nothing by itself"
            );
        }
        Ok(())
    }
}

impl Renderer {
    /// A renderer for `device`, with what [`Capabilities::from_limits`]
    /// tells from it (exact in browsers).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self::with_capabilities(device, queue, Capabilities::from_limits(device))
    }

    /// [`Self::new`] with capabilities the caller worked out, usually by
    /// [`Capabilities::from_device`]: needed for a native GL device with
    /// more than WebGL2's limits, and to try a fallback path.
    pub fn with_capabilities(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        caps: Capabilities,
    ) -> Self {
        let depth_copy = caps.is_gl().then(|| Blit::scene_depth(device));
        Self {
            caps,
            depth_copy,
            device: device.clone(),
            queue: queue.clone(),
            views: Vec::new(),
            next_feature: 0,
            timing: None,
        }
    }

    /// What the device can do, and with it which paths this renderer takes.
    pub fn capabilities(&self) -> &Capabilities {
        &self.caps
    }

    fn state(&self, view: ViewId) -> &ViewState {
        self.views
            .get(view.0 as usize)
            .and_then(Option::as_ref)
            .expect("the view was removed")
    }

    pub(crate) fn view_mut(&mut self, view: ViewId) -> &mut ViewState {
        self.views
            .get_mut(view.0 as usize)
            .and_then(Option::as_mut)
            .expect("the view was removed")
    }

    /// Makes a view. Its targets start 1×1 until [`Self::set_shown_size`]
    /// and the first [`Self::render`]. With game slots declared, the view
    /// cannot render until [`Self::set_slots`] gave them resources.
    pub fn create_view(
        &mut self,
        settings: ViewSettings,
        slots: GameSlots,
        egui: &mut egui_wgpu::Renderer,
    ) -> Result<ViewId> {
        validate_settings(&settings, &self.caps)?;
        let settings = effective(settings, &self.caps);
        validate_slots(&slots)?;
        let device = &self.device;
        let mut entries = frame::starboard_entries();
        entries.extend(slots.entries.iter().cloned());
        let (entries, dropped) = fit_entries(entries, self.caps.compute);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("starboard frame"),
            entries: &entries,
        });
        let buffer = |label: &str, size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let shown = [1, 1];
        let key = TargetKey {
            size: settings.size.target(shown),
            hdr_format: settings.hdr_format,
            depth_format: settings.depth_format,
            samples: settings.samples,
            store_depth: settings.store_depth,
        };
        let targets = make_targets(device, key, self.caps.is_gl());
        let output_key = OutputKey {
            size: shown,
            format: settings.output_format,
            output: settings.output,
        };
        let (texture, view, egui_view, alias) = make_output(device, &output_key, self.caps.is_gl());
        let egui_id = settings
            .output
            .egui_filter()
            .map(|filter| egui.register_native_texture(device, &egui_view, filter));
        let mut state = ViewState {
            caps: self.caps,
            dropped,
            slots_identity: slots.identity(),
            slots,
            shown,
            layout,
            group: None,
            frame_buffer: buffer("starboard frame block", size_of::<SbFrame>()),
            lighting_buffer: buffer("starboard lighting block", size_of::<SbLighting>()),
            lighting: FrameLighting::default(),
            lighting_dirty: true,
            #[cfg(feature = "fog")]
            fog_buffer: buffer("starboard fog block", size_of::<crate::fog::SbFog>()),
            #[cfg(feature = "fog")]
            fog: crate::fog::StandardFog::NONE,
            #[cfg(feature = "fog")]
            fog_dirty: true,
            targets,
            scene_copy: None,
            scene_depth: None,
            scene_held: false,
            resized: false,
            output: OutputTarget {
                key: output_key,
                texture,
                view,
                egui_view,
                egui_id,
                alias,
            },
            features: Vec::new(),
            post: PostChain {
                dirty: true,
                ..Default::default()
            },
            camera: ViewCamera {
                view: glam::Mat4::IDENTITY,
                projection: glam::Mat4::IDENTITY,
                eye: glam::Vec3::ZERO,
            },
            input: FrameInput {
                time: 0.0,
                frame: 0,
            },
            gpu_ms: None,
            settings,
        };
        if state.slots.entries.is_empty() {
            state.group = Some(state.build_group(device, &[]));
        }
        self.views.push(Some(state));
        Ok(ViewId(self.views.len() as u32 - 1))
    }

    /// Takes the view down and frees its egui texture. Its id is not reused.
    pub fn remove_view(&mut self, view: ViewId, egui: &mut egui_wgpu::Renderer) {
        if let Some(state) = self.views.get_mut(view.0 as usize).and_then(Option::take)
            && let Some(id) = state.output.egui_id
        {
            egui.free_texture(&id);
        }
    }

    /// Swap the resources behind the view's game slots, e.g. a recreated
    /// shadow map. The layout stays; the view is not rebuilt. Every slot the
    /// view declared must be given, and no others.
    pub fn set_slots(&mut self, view: ViewId, entries: &[wgpu::BindGroupEntry<'_>]) -> Result<()> {
        let device = self.device.clone();
        let state = self.view_mut(view);
        let want: BTreeSet<u32> = state.slots.entries.iter().map(|e| e.binding).collect();
        let got: BTreeSet<u32> = entries.iter().map(|e| e.binding).collect();
        ensure!(
            got.len() == entries.len() && got == want,
            "Slot bindings given {got:?} differ from the {want:?} the view declared"
        );
        state.group = Some(state.build_group(&device, entries));
        Ok(())
    }

    /// Change settings later (antialiasing, scale). Targets and the
    /// output are remade at the next render; features get `resize` and must
    /// rebuild pipelines whose formats or sample count changed (see
    /// [`crate::pipeline::PipelineCache`]).
    pub fn set_settings(&mut self, view: ViewId, settings: ViewSettings) -> Result<()> {
        validate_settings(&settings, &self.caps)?;
        self.view_mut(view).settings = effective(settings, &self.caps);
        Ok(())
    }

    /// The settings the view runs with. They are the ones it was given,
    /// except on GL, where `samples` is 1. A game building pipelines before
    /// the first frame takes the sample count from here.
    pub fn settings(&self, view: ViewId) -> &ViewSettings {
        &self.state(view).settings
    }

    /// The size the view is shown at; targets follow after scale and caps.
    pub fn set_shown_size(&mut self, view: ViewId, size: [u32; 2]) {
        self.view_mut(view).shown = size;
    }

    pub fn add_feature(
        &mut self,
        view: ViewId,
        feature: Box<dyn RenderFeature>,
        priority: i32,
    ) -> FeatureId {
        let id = FeatureId(self.next_feature);
        self.next_feature += 1;
        let state = self.view_mut(view);
        let at = state.features.partition_point(|s| s.priority <= priority);
        state.features.insert(
            at,
            FeatureSlot {
                id,
                priority,
                feature,
                sized: false,
            },
        );
        id
    }

    pub fn feature_mut<T: RenderFeature>(&mut self, id: FeatureId) -> Option<&mut T> {
        let slot = self
            .views
            .iter_mut()
            .flatten()
            .flat_map(|state| state.features.iter_mut())
            .find(|slot| slot.id == id)?;
        let any: &mut dyn Any = &mut *slot.feature;
        any.downcast_mut::<T>()
    }

    pub fn remove_feature(&mut self, id: FeatureId) -> Option<Box<dyn RenderFeature>> {
        for state in self.views.iter_mut().flatten() {
            if let Some(at) = state.features.iter().position(|s| s.id == id) {
                return Some(state.features.remove(at).feature);
            }
        }
        None
    }

    /// Replaces the view's post chain. See [`crate::post`].
    pub fn set_post(&mut self, view: ViewId, steps: Vec<Box<dyn PostStep>>) {
        let state = self.view_mut(view);
        state.post.steps = steps;
        state.post.dirty = true;
    }

    pub fn set_frame_lighting(&mut self, view: ViewId, lighting: FrameLighting) {
        let state = self.view_mut(view);
        state.lighting = lighting;
        state.lighting_dirty = true;
    }

    /// Times each view on the GPU, every `every`th frame (frames whose
    /// [`FrameInput::frame`] is a multiple of it), for up to `max_views`
    /// views of a render call; `max_views` 0 turns it off, which is how a
    /// renderer starts. Returns whether timing is on: it is not where the
    /// device lacks `Features::TIMESTAMP_QUERY` (ask for it in the device
    /// setup; browsers offer it in Chrome), and then nothing is written or
    /// paid.
    ///
    /// A view's time spans everything its frame encodes: the features' own
    /// passes at Shadow and Compute, the scene passes, the copy, `Resolved`
    /// and every post step. Two empty compute passes, one first and one last
    /// in the view's work, write the timestamps, so no feature or step has to
    /// take a slot. The frame number must differ from call to call. Read the
    /// result with [`Self::view_gpu_ms`]. It arrives a few frames late, by a
    /// mapped buffer that is never waited for (natively the device needs
    /// polling, as eframe's renderer does every frame); at most one
    /// reading is in flight. Always off on GL (WebGL2 has no timestamps).
    pub fn set_gpu_timer(&mut self, max_views: u32, every: u64) -> bool {
        use starboard::gpu_timer::GpuTimer;
        self.timing = (max_views > 0 && every > 0 && !self.caps.is_gl())
            .then(|| GpuTimer::with_timestamps(&self.device, &self.queue, max_views * 2))
            .flatten()
            .map(|timer| Timing {
                timer,
                capacity: max_views * 2,
                every,
                pending: Vec::new(),
                seen: Vec::new(),
            });
        for state in self.views.iter_mut().flatten() {
            state.gpu_ms = None;
        }
        self.timing.is_some()
    }

    /// The view's GPU time in milliseconds from the latest reading that
    /// arrived; `None` until one has, and always without
    /// [`Self::set_gpu_timer`].
    pub fn view_gpu_ms(&self, view: ViewId) -> Option<f32> {
        self.state(view).gpu_ms
    }

    /// Applies the view's pending size and settings now, without rendering:
    /// resizes the targets, remakes the output texture (and updates its egui
    /// registration) and rebuilds the post chain, exactly as the next
    /// [`Self::render`] would first do. [`Self::output`], [`Self::output_view`]
    /// and [`Self::texture_id`] are then valid at the final size (a view
    /// starts 1x1 until its first render). Features hear about the new size
    /// before their next `prepare`, as always. Fails when the post chain
    /// cannot reach the output (see [`Self::render`]); the chain is then
    /// rebuilt again at the next render or `sync`.
    pub fn sync(&mut self, view: ViewId, egui: &mut egui_wgpu::Renderer) -> Result<()> {
        let device = self.device.clone();
        let queue = self.queue.clone();
        let state = self.view_mut(view);
        if state.sync(&device, egui) {
            state.resized = true;
        }
        if state.post.dirty {
            state.rebuild_post(&device, &queue)?;
        }
        Ok(())
    }

    /// Draws the given views in order into one encoder and submits once.
    /// Timing is described at [`Self::set_gpu_timer`].
    ///
    /// Every failure is an `Err` (a removed view, slots not set, a chain
    /// that cannot reach the output, a feature or step returning `Err`);
    /// see the section on errors at [`Self::render_with`].
    pub fn render(
        &mut self,
        input: &FrameInput,
        views: &[ViewFrame],
        egui: &mut egui_wgpu::Renderer,
    ) -> Result<()> {
        self.render_with(input, views, &[], egui)
    }

    /// [`Self::render`], where the views in `reuse_scene` run only their
    /// post chain on the HDR picture the last scene render left (a feed
    /// whose scene redraws every second frame but whose grain must move
    /// every frame), in the same encoder and submit as the others.
    ///
    /// For such a view the frame skips `prepare`, the `Shadow`, `Compute`,
    /// scene and `Resolved` stages of every feature (their work is part of
    /// the scene; nothing is drawn or encoded, `frame.camera` and `frame.clear`
    /// are not used), and runs the chain's steps with
    /// `PostCtx::frame` and `time` from `input` as given. The steps see the
    /// scene exactly as it was left. The scene is drawn as usual, so a
    /// `reuse_scene` view is never an error, when
    /// - no scene was rendered yet,
    /// - the targets were remade since (size, scale or settings changed, so
    ///   the held picture is gone), or
    /// - the chain has an `in_place` step, which draws over the HDR target
    ///   and would pile onto it again every frame.
    ///
    /// [`Self::scene_held`] says beforehand whether a view can reuse its
    /// scene. A view in `reuse_scene` that is not among `views` is ignored.
    ///
    /// # Errors
    /// Every failure is an `Err`, none is only logged: a removed view, slots
    /// not set, a post chain that cannot reach the output, a feature or step
    /// returning `Err`, and (natively) a wgpu validation error raised while
    /// the frame was built and submitted, such as a bad pipeline or pass in a
    /// post step or a `Composite` shader that does not compile. Those are
    /// caught with a validation error scope around the whole call, so
    /// wgpu's uncaptured error handler does not see them; a game's own
    /// scope around `render` still works (this one is inside it). In the
    /// browser the scope's result cannot be waited for, so there a
    /// validation error reaches the console, not the `Err`.
    ///
    /// When an `Err` returns before the frame was submitted, nothing was
    /// drawn and the views keep their previous output; after a validation
    /// error the frame was submitted but its commands may have been dropped,
    /// so the output may be stale too. A failed frame leaves the renderer
    /// usable: the next render starts as usual, and a post chain that failed
    /// to build is built again (so that every frame says why, until the chain
    /// is replaced with [`Self::set_post`] or the cause is gone).
    ///
    /// The core never swallows an error. What to do with the `Err` is the
    /// game's: a game that only logs it (the usual `if let Err(e) = ...
    /// { log::error!(...) }` in an update loop) keeps showing the last good
    /// picture, which looks like stale frames, so log it once per cause or
    /// show it (an overlay, a failing test or capture) and repair or replace
    /// the offending feature or chain; there is nothing to reset in the
    /// renderer.
    pub fn render_with(
        &mut self,
        input: &FrameInput,
        views: &[ViewFrame],
        reuse_scene: &[ViewId],
        egui: &mut egui_wgpu::Renderer,
    ) -> Result<()> {
        let device = self.device.clone();
        let drawn = scoped(&device, || {
            self.render_frame(input, views, reuse_scene, egui)
        })?;
        // The scene is held once the work that draws it was submitted
        // without an error.
        for view in drawn {
            self.view_mut(view).scene_held = true;
        }
        Ok(())
    }

    fn render_frame(
        &mut self,
        input: &FrameInput,
        views: &[ViewFrame],
        reuse_scene: &[ViewId],
        egui: &mut egui_wgpu::Renderer,
    ) -> Result<Vec<ViewId>> {
        if let Some(timing) = &mut self.timing {
            timing.timer.begin_sampled(input.frame, timing.every);
            // A reading that arrived belongs to the frame that was measured.
            if timing.timer.last_ticks() != timing.seen.as_slice() {
                timing.seen = timing.timer.last_ticks().to_vec();
                for &(view, pair) in &timing.pending {
                    if let Some(state) =
                        self.views.get_mut(view.0 as usize).and_then(Option::as_mut)
                    {
                        state.gpu_ms = timing.timer.span_ms(&[[pair * 2, pair * 2 + 1]]);
                    }
                }
                timing.pending.clear();
            }
            if timing.timer.measuring() {
                timing.pending.clear();
            }
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("starboard frame"),
            });
        let mut drawn = Vec::with_capacity(views.len());
        for (i, frame) in views.iter().enumerate() {
            let state = self
                .views
                .get_mut(frame.view.0 as usize)
                .and_then(Option::as_mut)
                .context("Rendering a view that was removed")?;
            let pair = self
                .timing
                .as_mut()
                .filter(|t| t.timer.measuring() && (i as u32 + 1) * 2 <= t.capacity)
                .map(|t| {
                    t.pending.push((frame.view, i as u32));
                    (&t.timer, i as u32 * 2)
                });
            if let Some((timer, first)) = pair {
                stamp(&mut encoder, timer, Some(first), None);
            }
            if render_view(
                &self.device,
                &self.queue,
                state,
                frame,
                input,
                reuse_scene.contains(&frame.view),
                self.depth_copy.as_ref(),
                &mut encoder,
                egui,
            )? {
                drawn.push(frame.view);
            }
            if let Some((timer, first)) = pair {
                stamp(&mut encoder, timer, None, Some(first + 1));
            }
        }
        if let Some(timing) = &self.timing {
            timing.timer.end(&mut encoder);
        }
        self.queue.submit([encoder.finish()]);
        if let Some(timing) = &mut self.timing {
            timing.timer.submitted();
        }
        Ok(drawn)
    }

    /// Whether the view holds the scene of an earlier render, so that
    /// [`Self::render_with`] can run its post chain alone (false until the
    /// first render and after the targets are remade).
    pub fn scene_held(&self, view: ViewId) -> bool {
        self.state(view).scene_held
    }

    /// The view's target size (HDR, depth and samples), after scale and caps.
    pub fn size(&self, view: ViewId) -> [u32; 2] {
        self.state(view).sizes(&self.device).0
    }

    /// The size of the view's output texture: the shown size.
    pub fn output_size(&self, view: ViewId) -> [u32; 2] {
        self.state(view).sizes(&self.device).1
    }

    /// What the view's game slots were declared with: their layout entries
    /// and WGSL. Features get the same from [`ViewCtx::game_slots`].
    pub fn game_slots(&self, view: ViewId) -> &GameSlots {
        &self.state(view).slots
    }

    /// Whether the view holds a scene depth texture
    /// ([`PrepareCtx::request_scene_depth`]): false until a feature first
    /// asks, and again after the targets are remade. For memory diagnostics.
    pub fn has_scene_depth(&self, view: ViewId) -> bool {
        self.state(view).scene_depth.is_some()
    }

    pub fn frame_layout(&self, view: ViewId) -> &wgpu::BindGroupLayout {
        &self.state(view).layout
    }

    /// For [`Output::Egui`] views.
    pub fn texture_id(&self, view: ViewId) -> Option<egui::TextureId> {
        self.state(view).output.egui_id
    }

    /// The finished picture, for [`Output::Texture`] views (and captures).
    /// It is replaced when the output is remade at the next render.
    pub fn output(&self, view: ViewId) -> &wgpu::Texture {
        &self.state(view).output.texture
    }

    /// The view's finished picture as tightly packed RGBA8 rows, at its
    /// shown size, as of the last [`Self::render`]. Waits for the GPU, so
    /// call it between frames (a capture tool, a test), never inside one.
    /// See `starboard::capture::read_rgba8` for the formats and how values
    /// are read.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture_rgba8(&self, view: ViewId) -> Result<Vec<u8>> {
        starboard::capture::read_rgba8(
            &self.device,
            &self.queue,
            self.output(view),
            self.output_size(view),
        )
    }

    /// [`Self::capture_rgba8`], saved as a PNG file.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture_png(&self, view: ViewId, path: impl AsRef<std::path::Path>) -> Result<()> {
        starboard::capture::capture_png(
            &self.device,
            &self.queue,
            self.output(view),
            self.output_size(view),
            path,
        )
    }

    /// The view egui reads for an [`Output::Egui`] or [`Output::EguiAs`]
    /// view: the one registered under [`Self::texture_id`].
    pub fn egui_view(&self, view: ViewId) -> Option<&wgpu::TextureView> {
        let state = self.state(view);
        state.output.egui_id.map(|_| &state.output.egui_view)
    }

    /// The finished picture as a view, for binding.
    pub fn output_view(&self, view: ViewId) -> &wgpu::TextureView {
        &self.state(view).output.view
    }

    /// The finished picture in the alternate format the view's output asked
    /// for ([`Output::TextureAs`], or [`Output::EguiAs`]), e.g. an sRGB
    /// output read as non-sRGB so that a shader gets the stored bytes. `None`
    /// for the other outputs. Like [`Self::output_view`] it is replaced when
    /// the output is remade.
    pub fn output_view_as(&self, view: ViewId) -> Option<&wgpu::TextureView> {
        let state = self.state(view);
        state
            .output
            .key
            .output
            .view_format()
            .map(|_| &state.output.egui_view)
    }
}

/// Runs `work` inside a wgpu validation error scope and turns what the scope
/// caught into an `Err` (the work's own `Err` first). Natively the scope's
/// result is ready at once; where it is not (the browser) it is dropped.
fn scoped<T>(device: &wgpu::Device, work: impl FnOnce() -> Result<T>) -> Result<T> {
    use std::future::Future;
    use std::task::{Context, Poll, Waker};
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let result = work();
    let mut caught = std::pin::pin!(device.pop_error_scope());
    let error = match caught
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(error) => error,
        Poll::Pending => None,
    };
    let value = result?;
    match error {
        Some(error) => bail!("wgpu rejected the frame: {error}"),
        None => Ok(value),
    }
}

/// An empty compute pass that writes a timestamp when it begins or ends.
fn stamp(
    encoder: &mut wgpu::CommandEncoder,
    timer: &starboard::gpu_timer::GpuTimer,
    begin: Option<u32>,
    end: Option<u32>,
) {
    drop(encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("starboard timestamp"),
        timestamp_writes: timer.compute_writes_at(begin, end),
    }));
}

#[allow(clippy::too_many_arguments)]
fn render_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    state: &mut ViewState,
    frame: &ViewFrame,
    input: &FrameInput,
    reuse_scene: bool,
    depth_blit: Option<&Blit>,
    encoder: &mut wgpu::CommandEncoder,
    egui: &mut egui_wgpu::Renderer,
) -> Result<bool> {
    ensure!(
        state.group.is_some(),
        "The view declares game slots; call set_slots before rendering it"
    );
    state.input = *input;
    let remade = state.sync(device, egui) | std::mem::take(&mut state.resized);
    if state.post.dirty {
        state.rebuild_post(device, queue)?;
    }
    if reuse_scene && state.scene_held && !state.post.plan.iter().any(|plan| plan.in_place) {
        // The chain alone, on the picture the last scene left. Features
        // hear about a resize only with a scene frame (it also remade
        // the targets, which drops the held scene).
        let mut steps = std::mem::take(&mut state.post.steps);
        let result = run_post(device, queue, state, &mut steps, encoder);
        state.post.steps = steps;
        result?;
        return Ok(false);
    }
    state.camera = frame.camera;
    // The frame block, lighting and fog are small writes, once per frame.
    let block = SbFrame::new(
        &state.camera,
        state.settings.depth,
        state.targets.key.size,
        state.settings.samples,
        input,
    );
    queue.write_buffer(&state.frame_buffer, 0, bytemuck::bytes_of(&block));
    if std::mem::take(&mut state.lighting_dirty) {
        let lighting = SbLighting::from(&state.lighting);
        queue.write_buffer(&state.lighting_buffer, 0, bytemuck::bytes_of(&lighting));
    }
    #[cfg(feature = "fog")]
    if std::mem::take(&mut state.fog_dirty) {
        queue.write_buffer(
            &state.fog_buffer,
            0,
            bytemuck::bytes_of(&state.fog.to_gpu()),
        );
    }
    let mut features = std::mem::take(&mut state.features);
    let mut steps = std::mem::take(&mut state.post.steps);
    let result = run_view(
        device,
        queue,
        state,
        frame,
        remade,
        &mut features,
        &mut steps,
        depth_blit,
        encoder,
    );
    state.features = features;
    state.post.steps = steps;
    result.map(|()| true)
}

#[allow(clippy::too_many_arguments)]
fn run_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    state: &mut ViewState,
    frame: &ViewFrame,
    remade: bool,
    features: &mut [FeatureSlot],
    steps: &mut [Box<dyn PostStep>],
    depth_blit: Option<&Blit>,
    encoder: &mut wgpu::CommandEncoder,
) -> Result<()> {
    let id = frame.view;
    // Features hear about the targets' size, once and after each remake.
    {
        let ctx = state.view_ctx(device, queue, id);
        for slot in features.iter_mut().filter(|s| remade || !s.sized) {
            slot.feature.resize(&ctx)?;
            slot.sized = true;
        }
    }
    // 1. prepare
    let mut split = Split::default();
    {
        let ctx = state.view_ctx(device, queue, id);
        for slot in features.iter_mut() {
            let mut prepare = PrepareCtx {
                view: ctx,
                scene_copy: &mut split.colour,
                scene_depth: &mut split.depth,
            };
            slot.feature.prepare(&mut prepare)?;
        }
    }
    if split.colour {
        state.ensure_scene_copy(device);
    }
    if split.depth {
        state.ensure_scene_depth(device)?;
    }
    let state = &*state;
    // 2. own passes before the scene
    for stage in [Stage::Shadow, Stage::Compute] {
        for slot in features.iter_mut() {
            let mut ctx = EncodeCtx {
                view: state.view_ctx(device, queue, id),
                encoder: &mut *encoder,
                targets: state.view_targets(split),
            };
            slot.feature.encode(stage, &mut ctx)?;
        }
    }
    // 3.–4. the scene
    scene_passes(
        device, queue, state, frame, split, features, depth_blit, encoder,
    );
    // 5. own passes on the resolved picture
    for slot in features.iter_mut() {
        let mut ctx = EncodeCtx {
            view: state.view_ctx(device, queue, id),
            encoder: &mut *encoder,
            targets: state.view_targets(split),
        };
        slot.feature.encode(Stage::Resolved, &mut ctx)?;
    }
    // 6. post
    run_post(device, queue, state, steps, encoder)
}

fn draw_stages(
    features: &[FeatureSlot],
    stages: &[Stage],
    pass: &mut wgpu::RenderPass<'_>,
    ctx: &DrawCtx<'_>,
) {
    for &stage in stages {
        pass.set_bind_group(0, ctx.view.frame_group, &[]);
        for slot in features {
            slot.feature.draw(stage, pass, ctx);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scene_passes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    state: &ViewState,
    frame: &ViewFrame,
    split: Split,
    features: &[FeatureSlot],
    depth_blit: Option<&Blit>,
    encoder: &mut wgpu::CommandEncoder,
) {
    let targets = &state.targets;
    let settings = &state.settings;
    let msaa = targets.msaa.as_ref().map(|m| &m.1);
    let color_view = msaa.unwrap_or(&targets.hdr_view);
    let copy = state.scene_copy.as_ref().filter(|_| split.colour);
    let depth_copy = state.scene_depth.as_ref().filter(|_| split.depth);
    let ctx_a = DrawCtx {
        view: state.view_ctx(device, queue, frame.view),
        scene_copy: None,
        scene_depth: None,
    };
    {
        // Pass A: into the samples when there are any, resolved in the pass.
        let resolve = msaa.map(|_| match copy {
            Some(copy) => &copy.view,
            None => &targets.hdr_view,
        });
        let keep_samples = split.any();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("starboard scene"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: resolve,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(frame.clear),
                    store: if msaa.is_some() && !keep_samples {
                        wgpu::StoreOp::Discard
                    } else {
                        wgpu::StoreOp::Store
                    },
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(DepthConvention::clear(settings.depth)),
                    store: if split.any() || settings.store_depth {
                        wgpu::StoreOp::Store
                    } else {
                        wgpu::StoreOp::Discard
                    },
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        let stages_a: &[Stage] = if split.any() {
            &[Stage::Background, Stage::Opaque, Stage::Sky]
        } else {
            &[
                Stage::Background,
                Stage::Opaque,
                Stage::Sky,
                Stage::Transparent,
            ]
        };
        draw_stages(features, stages_a, &mut pass, &ctx_a);
    }
    if !split.any() {
        return;
    }
    let size = wgpu::Extent3d {
        width: targets.key.size[0],
        height: targets.key.size[1],
        depth_or_array_layers: 1,
    };
    if let Some(copy) = copy
        && msaa.is_none()
    {
        // One sample: the colour is in the HDR target, copy it aside.
        encoder.copy_texture_to_texture(
            targets.hdr.as_image_copy(),
            copy.texture.as_image_copy(),
            size,
        );
    }
    if let Some(depth_copy) = depth_copy
        && let Some(blit) = depth_blit
    {
        // GL cannot copy depth: draw it into the colour texture.
        let group = blit.bind(device, &targets.depth_view);
        blit.run(encoder, &group, 0, &depth_copy.view, false);
    } else if let Some(depth_copy) = depth_copy {
        // The whole depth subresource, samples included.
        encoder.copy_texture_to_texture(
            targets.depth.as_image_copy(),
            depth_copy.texture.as_image_copy(),
            size,
        );
    }
    // Pass B carries on from A.
    let ctx_b = DrawCtx {
        view: ctx_a.view,
        scene_copy: copy.map(|copy| &copy.view),
        scene_depth: depth_copy.map(|depth| &depth.view),
    };
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("starboard scene refract"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color_view,
            depth_slice: None,
            resolve_target: msaa.map(|_| &targets.hdr_view),
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: if msaa.is_some() {
                    wgpu::StoreOp::Discard
                } else {
                    wgpu::StoreOp::Store
                },
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &targets.depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: if settings.store_depth {
                    wgpu::StoreOp::Store
                } else {
                    wgpu::StoreOp::Discard
                },
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    draw_stages(
        features,
        &[Stage::Refract, Stage::Transparent],
        &mut pass,
        &ctx_b,
    );
}

fn run_post(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    state: &ViewState,
    steps: &mut [Box<dyn PostStep>],
    encoder: &mut wgpu::CommandEncoder,
) -> Result<()> {
    debug_assert_eq!(steps.len(), state.post.plan.len());
    let mut texture = &state.targets.hdr;
    let mut input = &state.targets.hdr_view;
    let depth = state
        .settings
        .store_depth
        .then_some(&state.targets.depth_view);
    let count = steps.len();
    for (i, (step, plan)) in steps.iter_mut().zip(&state.post.plan).enumerate() {
        let last = i + 1 == count;
        let (out_texture, output) = if plan.in_place {
            (texture, input)
        } else if last {
            (&state.output.texture, &state.output.view)
        } else {
            let mid = plan.mid.as_ref().expect("a middle step has a target");
            (&mid.texture, &mid.view)
        };
        let mut ctx = PostCtx {
            device,
            queue,
            encoder: &mut *encoder,
            input,
            input_size: plan.input_size,
            depth,
            output,
            output_format: plan.output_format,
            output_size: plan.output_size,
            frame: state.input.frame,
            time: state.input.time,
        };
        step.encode(&mut ctx)?;
        if !plan.in_place {
            texture = out_texture;
            input = output;
        }
    }
    // A chain that ends in place (or is empty) leaves the picture where it is.
    if !state.post.plan.last().is_some_and(|plan| !plan.in_place) {
        bail_unless_same(texture, &state.output.texture)?;
        encoder.copy_texture_to_texture(
            texture.as_image_copy(),
            state.output.texture.as_image_copy(),
            texture.size(),
        );
    }
    if let Some(alias) = &state.output.alias {
        alias
            .blit
            .run(encoder, &alias.group, 0, &state.output.egui_view, false);
    }
    Ok(())
}

fn bail_unless_same(from: &wgpu::Texture, to: &wgpu::Texture) -> Result<()> {
    if from.format() != to.format() || from.size() != to.size() {
        bail!(
            "Cannot copy {:?} {:?} to the output {:?} {:?}",
            from.format(),
            from.size(),
            to.format(),
            to.size()
        );
    }
    Ok(())
}
