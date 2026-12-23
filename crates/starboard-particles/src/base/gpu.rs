//! Particle states, programs and draws. The programs run on the GPU, or on
//! the CPU where there is no compute (see [`super::cpu`]).
use super::cpu::{
    self, Ask, CpuBudget, CpuConfig, CpuHooks, CpuRecipe, CpuSlots, CpuStats, Dirty, SbParticle,
};
use super::prelude::GpuViewAxes;
use super::smoke::SmokeResolve;
use super::wgsl::{self, MAX_WORKGROUPS_X, WORKGROUP_SIZE};
use super::{
    Blend, DrawRecipe, INSTANCE_BYTES, Layout, Mesh, ParticleHooks, ParticleSlots, Prelude,
    ProgramBinding, ProgramId, ProgramOptions, Recipe, STATE_BYTES, SlotAllocator,
};
use anyhow::{Context, Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use starboard_render::capabilities::Capabilities;
use starboard_render::pipeline::PipelineKey;
use starboard_render::wgsl::Hooks;
use starboard_render::{
    DrawCtx, EncodeCtx, GameSlots, PrepareCtx, RenderFeature, Stage, ViewCtx, ViewSettings,
};
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::num::NonZeroU64;
use std::ops::Range;
use std::rc::Rc;

/// Sizes of the buffers the base keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// State slots in all (96 bytes each).
    pub state_slots: u32,
    /// Instances queued in one frame, across all programs.
    pub max_instances: u32,
    /// Compute dispatches in one frame (batches of instances).
    pub max_dispatches: u32,
}
impl Config {
    pub fn new(state_slots: u32) -> Self {
        Self {
            state_slots,
            max_instances: 1024,
            max_dispatches: 64,
        }
    }
}

/// What the base needs of a view to build its pipelines. With the view
/// being drawn everything is at hand ([`Particles::new`] takes a
/// [`ViewCtx`]); at setup time the game has these from the renderer.
#[derive(Clone, Copy)]
pub struct ViewSetup<'a> {
    pub device: &'a wgpu::Device,
    /// `Renderer::frame_layout(view)`: group 0.
    pub frame_layout: &'a wgpu::BindGroupLayout,
    /// What the view was made with: the pipelines match its formats,
    /// sample count and depth direction.
    pub settings: &'a ViewSettings,
    /// The view's game slots (`Renderer::game_slots(view)`): their WGSL goes
    /// into every particle shader.
    pub game_slots: &'a GameSlots,
    /// The view's hooks, as passed to `compose` for the game's own shaders.
    pub hooks: &'a Hooks,
}

/// One burst or emitter as the GPU reads it (`SbInstance`, 144 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SbInstance {
    pub transform: [[f32; 4]; 4],
    /// Age or clock (s), kind, flags, dt (s) this frame.
    pub time: [f32; 4],
    /// Velocity xyz, ground plane y.
    pub motion: [f32; 4],
    /// First state slot, slots in use, 0, 0.
    pub slots: [u32; 4],
    /// The game's.
    pub params: [[f32; 4]; 2],
}
impl SbInstance {
    /// An instance placed by `transform`, owning `count` state slots from
    /// `first`; everything else zero.
    pub fn placed(transform: Mat4, first: u32, count: u32) -> Self {
        Self {
            transform: transform.to_cols_array_2d(),
            slots: [first, count, 0, 0],
            ..Self::default()
        }
    }
}
const _: () = assert!(size_of::<SbInstance>() as u64 == INSTANCE_BYTES);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuDispatch {
    first: u32,
    count: u32,
    unused: [u32; 2],
}

struct Program {
    slots: u32,
    /// `None` on the CPU path.
    compute: Option<(wgpu::ComputePipeline, wgpu::BindGroup)>,
    /// The CPU path's recipes, one per layout range.
    ranges: Vec<CpuRange>,
    budget: CpuBudget,
}

struct CpuRange {
    name: String,
    slots: Range<u32>,
    recipe: Option<CpuRecipe>,
}

/// What the CPU path keeps.
struct Cpu {
    config: CpuConfig,
    hooks: Rc<dyn CpuHooks>,
    states: Vec<SbParticle>,
    /// This frame's instances, in queue order, and what each asks.
    instances: Vec<SbInstance>,
    asked: Vec<Ask>,
    /// The data textures the draws read.
    state_texture: wgpu::Texture,
    instance_texture: wgpu::Texture,
    state_view: wgpu::TextureView,
    instance_view: wgpu::TextureView,
    queue: Option<wgpu::Queue>,
    dirty: Dirty,
    asks: Vec<Ask>,
    order: Vec<u32>,
    grants: Vec<u32>,
    /// The batches that run, split around dropped instances.
    runs: Vec<Batch>,
    /// First slots of instances the budget dropped, to be emptied when they
    /// come back.
    dropped: HashSet<u32>,
    stats: CpuStats,
    /// Programs skipped for lack of a recipe (each reported once).
    skipped: Vec<ProgramId>,
    /// Standard recipes the layers built on the base brought, by the buffer
    /// their programs bind at group 1 binding 2.
    standard: RefCell<Vec<StandardRecipe>>,
}

/// A layer's built-in CPU recipe: for programs whose range WGSL is
/// `text(name)` and which bind `buffer` at group 1 binding 2.
struct StandardRecipe {
    buffer: wgpu::Buffer,
    text: fn(&str) -> String,
    recipe: CpuRecipe,
}

/// A draw, with what it takes to remake its pipeline when the view's
/// formats or sample count change.
pub(crate) struct Draw {
    program: ProgramId,
    recipe: DrawRecipe,
    options: ProgramOptions,
    shader: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    pipeline: wgpu::RenderPipeline,
    /// A smoke draw without independent blending: `pipeline` writes the
    /// accumulation and this one the reveal, each in a pass of its own.
    reveal_pipeline: Option<wgpu::RenderPipeline>,
    /// Group 1. A soft draw has none until a scene depth is bound to it.
    group: Option<wgpu::BindGroup>,
    group_layout: wgpu::BindGroupLayout,
    /// What group 1 binds besides the scene depth.
    buffers: Vec<(u32, wgpu::Buffer)>,
    /// The CPU path's data textures, at their bindings.
    textures: Vec<(u32, wgpu::TextureView)>,
    mesh: Mesh,
}
impl Draw {
    fn is_soft(&self) -> bool {
        self.recipe.soft.is_some()
    }

    /// Group 1 with the buffers and, for a soft draw, the scene depth.
    fn make_group(
        &self,
        device: &wgpu::Device,
        scene_depth: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = self
            .buffers
            .iter()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        entries.extend(
            self.textures
                .iter()
                .map(|(binding, view)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: wgpu::BindingResource::TextureView(view),
                }),
        );
        if let Some(depth) = scene_depth {
            entries.push(wgpu::BindGroupEntry {
                binding: SOFT_DEPTH_BINDING,
                resource: wgpu::BindingResource::TextureView(depth),
            });
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle draw"),
            layout: &self.group_layout,
            entries: &entries,
        })
    }
}

/// Group 1 binding of a soft draw's scene depth texture.
const SOFT_DEPTH_BINDING: u32 = 3;

/// The layout entry of a soft draw's scene depth: what the core's
/// `ViewCtx::scene_depth_layout_entry` gives (checked against it in
/// `prepare`; at setup there is no `ViewCtx` to ask).
fn soft_depth_layout_entry(samples: u32, float: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: SOFT_DEPTH_BINDING,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: if float {
                wgpu::TextureSampleType::Float { filterable: false }
            } else {
                wgpu::TextureSampleType::Depth
            },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: samples > 1 && !float,
        },
        count: None,
    }
}

/// Instances of one program queued for one dispatch.
#[derive(Clone, Copy, Debug)]
struct Batch {
    program: ProgramId,
    first: u32,
    count: u32,
}

/// What drawing needs, shared with the smoke post step.
#[derive(Default)]
pub(crate) struct Shared {
    draws: Vec<Draw>,
    /// What the last `encode_compute` ran, which draws instance.
    submitted: Vec<Batch>,
    slots_group: Option<wgpu::BindGroup>,
    slots_declared: bool,
    /// Group 0 as the view last gave it (`prepare`), for the smoke step,
    /// which is not handed the view's frame.
    pub(crate) frame_group: Option<wgpu::BindGroup>,
    /// The host bound a scene depth by hand ([`Particles::set_scene_depth`]):
    /// the core's is then not asked for.
    hand_bound: bool,
    /// The frame whose core scene depth the soft draws are bound to.
    depth_frame: Option<u64>,
    /// The CPU path: soft smoke reads the core's copy of the scene depth
    /// too, as WebGL2 cannot sample the depth it has attached.
    cpu: bool,
    smoke_depth: Option<wgpu::TextureView>,
    /// No independent blending (WebGL2): smoke takes two passes.
    pub(crate) split_smoke: bool,
}
impl Shared {
    pub(crate) fn has_smoke(&self) -> bool {
        self.draws
            .iter()
            .filter(|d| d.recipe.blend == Blend::Smoke)
            .any(|d| {
                self.submitted
                    .iter()
                    .any(|b| b.program == d.program && b.count > 0)
            })
    }

    /// Gives the soft draws a scene depth to read: those of the smoke
    /// (`smoke`) or the others.
    pub(crate) fn bind_depth(
        &mut self,
        device: &wgpu::Device,
        depth: &wgpu::TextureView,
        smoke: bool,
    ) {
        for draw in &mut self.draws {
            if draw.is_soft() && (draw.recipe.blend == Blend::Smoke) == smoke {
                draw.group = Some(draw.make_group(device, Some(depth)));
            }
        }
    }

    /// Whether some soft draw (not smoke) needs the core's scene depth.
    fn wants_core_depth(&self) -> bool {
        self.draws.iter().any(|d| {
            d.is_soft()
                && if d.recipe.blend == Blend::Smoke {
                    self.cpu
                } else {
                    !self.hand_bound
                }
        })
    }

    /// The depth soft smoke reads, when it is not the view's stored one.
    pub(crate) fn smoke_depth(&self) -> Option<wgpu::TextureView> {
        self.smoke_depth.clone()
    }

    /// Drops what the soft draws were bound to (the view's targets were
    /// remade): the core's depth is bound again in the next pass B, a hand-bound
    /// one by the host.
    fn forget_depth(&mut self) {
        self.hand_bound = false;
        self.depth_frame = None;
        self.smoke_depth = None;
        for draw in &mut self.draws {
            if draw.is_soft() && draw.recipe.blend != Blend::Smoke {
                draw.group = None;
            }
        }
    }

    /// Draws every non-smoke draw of `stage`, or (`None`) every smoke draw.
    pub(crate) fn draw(
        &self,
        stage: Option<Stage>,
        pass: &mut wgpu::RenderPass<'_>,
        frame_group: Option<&wgpu::BindGroup>,
    ) {
        self.draw_target(stage, false, pass, frame_group);
    }

    /// [`Self::draw`]; with `reveal`, the smoke's second pass.
    pub(crate) fn draw_target(
        &self,
        stage: Option<Stage>,
        reveal: bool,
        pass: &mut wgpu::RenderPass<'_>,
        frame_group: Option<&wgpu::BindGroup>,
    ) {
        if self.slots_declared && self.slots_group.is_none() {
            return;
        }
        for draw in self.draws.iter().filter(|d| match stage {
            Some(stage) => d.recipe.stage == stage && d.recipe.blend != Blend::Smoke,
            None => d.recipe.blend == Blend::Smoke,
        }) {
            let Some(group) = &draw.group else {
                continue;
            };
            let slots = draw.recipe.range.end - draw.recipe.range.start;
            let mut first = true;
            for batch in self.submitted.iter().filter(|b| b.program == draw.program) {
                if first {
                    match &draw.reveal_pipeline {
                        Some(second) if reveal => pass.set_pipeline(second),
                        _ => pass.set_pipeline(&draw.pipeline),
                    }
                    if let Some(group) = frame_group {
                        pass.set_bind_group(0, group, &[]);
                    }
                    pass.set_bind_group(1, group, &[]);
                    if let Some(group) = &self.slots_group {
                        pass.set_bind_group(2, group, &[]);
                    }
                    pass.set_vertex_buffer(0, draw.mesh.vertices.slice(..));
                    if let Some((buffer, format)) = &draw.mesh.indices {
                        pass.set_index_buffer(buffer.slice(..), *format);
                    }
                    first = false;
                }
                // The draw's `instance_index` runs over absolute instances
                // times its slots, so its shader indexes `sb_instances`
                // directly.
                let range = batch.first * slots..(batch.first + batch.count) * slots;
                if draw.mesh.indices.is_some() {
                    pass.draw_indexed(0..draw.mesh.count, 0, range);
                } else {
                    pass.draw(0..draw.mesh.count, range);
                }
            }
        }
    }
}

/// Particle states, programs and draws for one view. A [`RenderFeature`]:
/// add it to the view and the view's frame runs its programs at
/// [`Stage::Compute`] and draws at the stages its draws name.
pub struct Particles {
    device: wgpu::Device,
    prelude: Prelude,
    key: PipelineKey,
    hooks: ParticleHooks,
    slots: ParticleSlots,
    slots_layout: Option<wgpu::BindGroupLayout>,
    config: Config,
    states: wgpu::Buffer,
    instances: wgpu::Buffer,
    dispatches: wgpu::Buffer,
    axes: wgpu::Buffer,
    dispatch_stride: u64,
    allocator: SlotAllocator,
    programs: Vec<Program>,
    /// Queued since the last `encode_compute`.
    pending: Vec<Batch>,
    cursor: u32,
    shared: Rc<RefCell<Shared>>,
    /// The view's size as of the last `resize`.
    size: Option<[u32; 2]>,
    /// The camera basis of the last [`Particles::set_view`], and the eye,
    /// for CPU recipes.
    view_axes: Cell<GpuViewAxes>,
    eye: Cell<glam::Vec3>,
    /// `Some` on the CPU path.
    cpu: Option<Box<Cpu>>,
    /// The view hands out the scene depth as a float texture (GL).
    float_depth: bool,
    /// `Rgba16Float` can be rendered to. WebGL2 without the extension cannot,
    /// and then soft draws are hard-edged and there is no smoke.
    targets_float: bool,
}

impl Particles {
    /// For a view being drawn (inside a feature's callbacks). At setup, when
    /// there is no [`ViewCtx`] yet, use [`Particles::for_view`].
    ///
    /// `capacity` is the number of state slots (96 bytes each); [`Config`]
    /// has the other sizes. The view's game slots come from `view`.
    pub fn new(
        view: &ViewCtx<'_>,
        capacity: u32,
        slots: ParticleSlots,
        hooks: &Hooks,
    ) -> Result<Self> {
        Self::for_view(
            &ViewSetup {
                device: view.device,
                frame_layout: view.frame_layout,
                settings: view.settings,
                game_slots: view.game_slots,
                hooks,
            },
            Config::new(capacity),
            slots,
            ParticleHooks::default(),
        )
    }

    /// Particles for a view from what the game has at setup.
    ///
    /// `slots` is the game's group 2 (empty entries: no group 2); call
    /// [`Particles::set_slots`] before the first dispatch when it has any.
    /// `hooks` replaces `sb_wind` and `sb_ground`.
    pub fn for_view(
        setup: &ViewSetup<'_>,
        config: Config,
        slots: ParticleSlots,
        hooks: ParticleHooks,
    ) -> Result<Self> {
        Self::for_view_with_cpu(setup, config, slots, hooks, CpuConfig::default())
    }

    /// [`Particles::for_view`] saying how the CPU path is chosen and budgeted.
    pub fn for_view_with_cpu(
        setup: &ViewSetup<'_>,
        config: Config,
        slots: ParticleSlots,
        hooks: ParticleHooks,
        cpu: CpuConfig,
    ) -> Result<Self> {
        let prelude = Prelude::for_view(
            setup.frame_layout,
            setup.game_slots,
            setup.hooks,
            &slots.modules,
        );
        Self::with_prelude_and_cpu(
            setup.device,
            prelude,
            PipelineKey::for_slots(setup.settings, setup.game_slots),
            config,
            slots,
            hooks,
            cpu,
        )
    }

    /// Particles over any group 0 that follows the [`Prelude`] contract,
    /// for pipelines matching `key`.
    pub fn with_prelude(
        device: &wgpu::Device,
        prelude: Prelude,
        key: PipelineKey,
        config: Config,
        slots: ParticleSlots,
        hooks: ParticleHooks,
    ) -> Result<Self> {
        Self::with_prelude_and_cpu(
            device,
            prelude,
            key,
            config,
            slots,
            hooks,
            CpuConfig::default(),
        )
    }

    /// [`Particles::with_prelude`] saying how the CPU path is chosen and
    /// budgeted.
    pub fn with_prelude_and_cpu(
        device: &wgpu::Device,
        prelude: Prelude,
        key: PipelineKey,
        config: Config,
        slots: ParticleSlots,
        hooks: ParticleHooks,
        cpu_config: CpuConfig,
    ) -> Result<Self> {
        ensure!(
            config.state_slots > 0,
            "The state buffer needs at least one slot"
        );
        ensure!(
            config.max_instances > 0 && config.max_dispatches > 0,
            "Config has zero capacity"
        );
        ensure!(
            matches!(key.samples, 1 | 2 | 4 | 8),
            "Sample count must be 1, 2, 4 or 8"
        );
        let limits = device.limits();
        let caps = Capabilities::from_limits(device);
        let on_cpu = cpu_config.force || !caps.compute;
        // The CPU path's buffers hold whole texture rows.
        let state_rows = config.state_slots.div_ceil(cpu::SLOTS_PER_ROW);
        let instance_rows = config.max_instances.div_ceil(cpu::INSTANCES_PER_ROW);
        let mut state_bytes = u64::from(config.state_slots) * STATE_BYTES;
        let mut instance_bytes = u64::from(config.max_instances) * INSTANCE_BYTES;
        if on_cpu {
            let side = limits.max_texture_dimension_2d;
            ensure!(
                state_rows <= side && instance_rows <= side,
                "{} state slots and {} instances do not fit data textures of side {side}",
                config.state_slots,
                config.max_instances
            );
            state_bytes = u64::from(state_rows * cpu::SLOTS_PER_ROW) * STATE_BYTES;
            instance_bytes = u64::from(instance_rows * cpu::INSTANCES_PER_ROW) * INSTANCE_BYTES;
            ensure!(
                state_bytes <= limits.max_buffer_size,
                "{} state slots are {state_bytes} bytes, past the device's buffer limit",
                config.state_slots
            );
        } else {
            ensure!(
                state_bytes <= u64::from(limits.max_storage_buffer_binding_size)
                    && state_bytes <= limits.max_buffer_size,
                "{} state slots are {state_bytes} bytes, past the device's storage buffer limit of {}",
                config.state_slots,
                limits.max_storage_buffer_binding_size
            );
            ensure!(
                instance_bytes <= u64::from(limits.max_storage_buffer_binding_size),
                "{} instances are past the device's storage buffer limit",
                config.max_instances
            );
        }
        for entry in &slots.entries {
            ensure!(
                entry.binding < 16,
                "Particle slots at group 2 binding {} (the game's resources are at group 2, bindings 0 to 15)",
                entry.binding
            );
        }
        let slot_entries: Vec<_> = slots
            .entries
            .iter()
            .map(|&entry| {
                let mut entry = entry;
                if on_cpu {
                    entry.visibility.remove(wgpu::ShaderStages::COMPUTE);
                }
                entry
            })
            .collect();
        let slots_layout = (!slots.entries.is_empty()).then(|| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("particle slots"),
                entries: &slot_entries,
            })
        });
        let dispatch_stride = u64::from(limits.min_uniform_buffer_offset_alignment)
            .max(size_of::<GpuDispatch>() as u64);
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let shared = Shared {
            slots_declared: slots_layout.is_some(),
            cpu: on_cpu,
            split_smoke: !caps.compute,
            ..Shared::default()
        };
        let cpu = on_cpu.then(|| {
            let data = |label, width, height| {
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba32Uint,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let view = texture.create_view(&Default::default());
                (texture, view)
            };
            let (state_texture, state_view) = data(
                "particle state data",
                cpu::SLOTS_PER_ROW * cpu::STATE_TEXELS,
                state_rows,
            );
            let (instance_texture, instance_view) = data(
                "particle instance data",
                cpu::INSTANCES_PER_ROW * cpu::INSTANCE_TEXELS,
                instance_rows,
            );
            Box::new(Cpu {
                config: cpu_config,
                hooks: cpu::calm(),
                states: vec![
                    bytemuck::Zeroable::zeroed();
                    (state_rows * cpu::SLOTS_PER_ROW) as usize
                ],
                instances: Vec::new(),
                asked: Vec::new(),
                state_texture,
                instance_texture,
                state_view,
                instance_view,
                queue: None,
                dirty: Dirty::new(state_rows),
                asks: Vec::new(),
                order: Vec::new(),
                grants: Vec::new(),
                runs: Vec::new(),
                dropped: HashSet::new(),
                stats: CpuStats::default(),
                skipped: Vec::new(),
                standard: RefCell::default(),
            })
        });
        // The CPU path's buffers are only the source of the data textures
        // (and readback): no STORAGE anywhere.
        let data_usage = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let storage_usage = if on_cpu {
            wgpu::BufferUsages::empty()
        } else {
            wgpu::BufferUsages::STORAGE
        };
        Ok(Self {
            device: device.clone(),
            prelude,
            key,
            hooks,
            slots,
            slots_layout,
            states: buffer("particle states", state_bytes, storage_usage | data_usage),
            instances: buffer(
                "particle instances",
                instance_bytes,
                storage_usage
                    | if on_cpu {
                        data_usage
                    } else {
                        wgpu::BufferUsages::COPY_DST
                    },
            ),
            dispatches: buffer(
                "particle dispatch windows",
                dispatch_stride * u64::from(config.max_dispatches),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            axes: buffer(
                "particle camera axes",
                size_of::<GpuViewAxes>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            dispatch_stride,
            allocator: SlotAllocator::new(config.state_slots),
            config,
            programs: Vec::new(),
            pending: Vec::new(),
            cursor: 0,
            shared: Rc::new(RefCell::new(shared)),
            size: None,
            view_axes: Cell::new(GpuViewAxes::default()),
            eye: Cell::new(glam::Vec3::ZERO),
            cpu,
            float_depth: caps.is_gl(),
            targets_float: caps.float_targets,
        })
    }

    // ----- The CPU path -----

    /// Whether these particles draw. Always true: a device without compute
    /// runs them on the CPU ([`Self::is_cpu`]).
    pub fn supported(&self) -> bool {
        true
    }

    /// Whether programs run on the CPU: the device has no compute, or
    /// [`CpuConfig::force`].
    pub fn is_cpu(&self) -> bool {
        self.cpu.is_some()
    }

    /// The CPU recipe of one layout range of `program`, used on the CPU path
    /// (accepted and ignored on the GPU path, so games need no branch). A
    /// program runs on the CPU only when every range has one; otherwise it is
    /// skipped, logged once and listed by [`Particles::skipped_programs`].
    /// The continuous layer's standard recipe needs none.
    pub fn set_cpu_recipe(
        &mut self,
        program: ProgramId,
        range: &str,
        recipe: impl Fn(&mut CpuSlots<'_>, &SbInstance, u32, u32) + 'static,
    ) -> Result<()> {
        let entry = self
            .programs
            .get_mut(program.0 as usize)
            .with_context(|| format!("Unknown program {}", program.0))?;
        let entry = entry
            .ranges
            .iter_mut()
            .find(|r| r.name == range)
            .with_context(|| format!("Program {} has no range `{range}`", program.0))?;
        entry.recipe = Some(Rc::new(recipe));
        if let Some(cpu) = &mut self.cpu {
            cpu.skipped.retain(|p| *p != program);
        }
        Ok(())
    }

    /// The CPU versions of `sb_wind` and `sb_ground`; ignored on the GPU
    /// path.
    pub fn set_cpu_hooks(&mut self, hooks: Rc<dyn CpuHooks>) {
        if let Some(cpu) = &mut self.cpu {
            cpu.hooks = hooks;
        }
    }

    /// The camera position CPU recipes read. A view's frame sets it in
    /// `prepare`; hosts that run the base without one set it here.
    pub fn set_cpu_eye(&self, eye: glam::Vec3) {
        self.eye.set(eye);
    }

    /// Changes [`CpuConfig::max_live_slots`].
    pub fn set_cpu_max_live_slots(&mut self, slots: u32) {
        if let Some(cpu) = &mut self.cpu {
            cpu.config.max_live_slots = slots;
        }
    }

    /// How the instances of `program` share the CPU budget when they come
    /// without one of their own (emitters have theirs:
    /// `Emitters::set_cpu_budget`).
    pub fn set_program_cpu_budget(&mut self, program: ProgramId, budget: CpuBudget) -> Result<()> {
        self.programs
            .get_mut(program.0 as usize)
            .with_context(|| format!("Unknown program {}", program.0))?
            .budget = budget;
        Ok(())
    }

    #[cfg(feature = "continuous")]
    pub(crate) fn program_cpu_budget(&self, program: ProgramId) -> CpuBudget {
        self.program(program)
            .map_or_else(|_| CpuBudget::default(), |p| p.budget)
    }

    /// What the CPU path's per-frame lists hold room for.
    #[cfg(all(
        test,
        not(target_arch = "wasm32"),
        feature = "continuous",
        feature = "oneshot"
    ))]
    pub(crate) fn cpu_scratch_capacity(&self) -> Option<usize> {
        self.cpu.as_ref().map(|cpu| {
            cpu.instances.capacity()
                + cpu.asked.capacity()
                + cpu.asks.capacity()
                + cpu.order.capacity()
                + cpu.grants.capacity()
                + cpu.runs.capacity()
                + cpu.dropped.capacity()
                + cpu.skipped.capacity()
                + self.pending.capacity()
        })
    }

    /// The last frame's CPU work; `None` on the GPU path.
    pub fn cpu_stats(&self) -> Option<CpuStats> {
        self.cpu.as_ref().map(|c| c.stats)
    }

    /// Programs the CPU path was asked to run and could not (a range without
    /// a CPU recipe). Empty on the GPU path.
    pub fn skipped_programs(&self) -> &[ProgramId] {
        self.cpu.as_ref().map_or(&[], |c| &c.skipped)
    }

    /// A layer's own CPU recipe (see [`StandardRecipe`]). Nothing on the GPU
    /// path.
    #[cfg(feature = "continuous")]
    pub(crate) fn add_standard_cpu_recipe(
        &self,
        buffer: wgpu::Buffer,
        text: fn(&str) -> String,
        recipe: CpuRecipe,
    ) {
        if let Some(cpu) = &self.cpu {
            cpu.standard.borrow_mut().push(StandardRecipe {
                buffer,
                text,
                recipe,
            });
        }
    }

    /// A compute program over `instances × layout.slots()` slots.
    ///
    /// The recipes' WGSL is composed with the prelude and the library,
    /// validated (errors name the line) and made into a pipeline. Programs
    /// run in the order they are queued each frame; queue them in the
    /// order they must run.
    pub fn add_program(&mut self, layout: &Layout, recipes: &[Recipe]) -> Result<ProgramId> {
        self.add_program_with(layout, recipes, ProgramOptions::default())
    }

    /// [`Particles::add_program`] with buffers of its own at group 1.
    pub fn add_program_with(
        &mut self,
        layout: &Layout,
        recipes: &[Recipe],
        options: ProgramOptions,
    ) -> Result<ProgramId> {
        check_bindings(&options, true)?;
        let source = wgsl::compose_program(
            &self.prelude.wgsl,
            &self.slots,
            &self.hooks,
            &options,
            layout,
            recipes,
        )?;
        wgsl::validate(&source).context("Composed particle program")?;
        let ranges = layout
            .ranges()
            .map(|(name, slots)| {
                let recipe = recipes.iter().find(|r| r.name == name);
                CpuRange {
                    name: name.to_owned(),
                    slots,
                    recipe: recipe.and_then(|r| self.standard_recipe(r, &options)),
                }
            })
            .collect();
        let id = ProgramId(self.programs.len() as u32);
        if self.cpu.is_some() {
            self.programs.push(Program {
                slots: layout.slots(),
                compute: None,
                ranges,
                budget: CpuBudget::default(),
            });
            return Ok(id);
        }
        let compute = wgpu::ShaderStages::COMPUTE;
        let mut entries = vec![
            storage_entry(0, compute, false),
            storage_entry(1, compute, true),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: compute,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(size_of::<GpuDispatch>() as u64),
                },
                count: None,
            },
            axes_entry(compute),
        ];
        entries.extend(options.bindings.iter().map(|b| layout_entry(b, compute)));
        let group_layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("particle program"),
                entries: &entries,
            });
        let mut group_entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: self.states.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: self.instances.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.dispatches,
                    offset: 0,
                    size: NonZeroU64::new(size_of::<GpuDispatch>() as u64),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: self.axes.as_entire_binding(),
            },
        ];
        group_entries.extend(options.bindings.iter().map(|b| wgpu::BindGroupEntry {
            binding: b.binding,
            resource: b.buffer.as_entire_binding(),
        }));
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle program"),
            layout: &group_layout,
            entries: &group_entries,
        });
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("particle program"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let mut layouts = vec![&self.prelude.layout, &group_layout];
        layouts.extend(self.slots_layout.as_ref());
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("particle program"),
                bind_group_layouts: &layouts,
                push_constant_ranges: &[],
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("particle program"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("sb_main"),
                compilation_options: Default::default(),
                cache: None,
            });
        self.programs.push(Program {
            slots: layout.slots(),
            compute: Some((pipeline, group)),
            ranges,
            budget: CpuBudget::default(),
        });
        Ok(id)
    }

    fn standard_recipe(&self, recipe: &Recipe, options: &ProgramOptions) -> Option<CpuRecipe> {
        let cpu = self.cpu.as_ref()?;
        let emitters = &options.bindings.iter().find(|b| b.binding == 2)?.buffer;
        cpu.standard
            .borrow()
            .iter()
            .find(|s| &s.buffer == emitters && (s.text)(&recipe.name) == recipe.wgsl)
            .map(|s| Rc::clone(&s.recipe))
    }

    pub fn add_draw(&mut self, program: ProgramId, draw: DrawRecipe, mesh: Mesh) -> Result<()> {
        self.add_draw_with(program, draw, mesh, ProgramOptions::default())
    }

    /// [`Particles::add_draw`] with buffers of its own at group 1.
    pub fn add_draw_with(
        &mut self,
        program: ProgramId,
        draw: DrawRecipe,
        mesh: Mesh,
        options: ProgramOptions,
    ) -> Result<()> {
        let draw = self.make_draw(program, draw, mesh, options)?;
        self.shared.borrow_mut().draws.push(draw);
        Ok(())
    }

    /// Overrides the scene depth the soft [`Blend::Additive`] and
    /// [`Blend::Alpha`] draws read (see [`super::Soft`]). Not needed: the
    /// view's frame hands the draws the depth pass A wrote
    /// (`DrawCtx::scene_depth`). Give a sampleable texture of the view's depth
    /// format, size and sample count (multisampled when the view is), which
    /// must not be an attachment of the pass the draws run in. A resize of
    /// the view drops the override and the view's own depth takes over again.
    /// Smoke draws read the view's stored depth in [`SmokeResolve`].
    pub fn set_scene_depth(&mut self, depth: &wgpu::TextureView) {
        let mut shared = self.shared.borrow_mut();
        shared.hand_bound = true;
        shared.bind_depth(&self.device, depth, false);
    }

    fn make_draw(
        &self,
        program: ProgramId,
        draw: DrawRecipe,
        mesh: Mesh,
        options: ProgramOptions,
    ) -> Result<Draw> {
        let program_slots = self.program(program)?.slots;
        check_bindings(&options, false)?;
        ensure!(
            draw.vertex_layouts.len() == 1,
            "Draw `{}` has {} vertex layouts; a mesh is one vertex buffer",
            draw.name,
            draw.vertex_layouts.len()
        );
        // No float targets (WebGL2 without the extension): no scene depth to
        // read, so soft draws are hard-edged.
        let mut draw = draw;
        if !self.targets_float && draw.soft.take().is_some() {
            draw.wgsl = format!(
                "fn sb_soft(position: vec4<f32>) -> f32 {{ return 1.0; }}\n{}",
                draw.wgsl
            );
        }
        let soft = draw.soft.is_some();
        ensure!(
            !soft
                || draw.blend == Blend::Smoke
                || matches!(draw.stage, Stage::Refract | Stage::Transparent),
            "Soft draw `{}` is at {:?}: additive and alpha draws can only be soft in \
             Stage::Refract or Stage::Transparent, where the view has the scene depth \
             (smoke is drawn in the post chain whatever its stage)",
            draw.name,
            draw.stage
        );
        let flavour = if self.cpu.is_some() {
            ensure!(
                options
                    .bindings
                    .iter()
                    .all(|b| b.ty == wgpu::BufferBindingType::Uniform),
                "Draw `{}` binds a storage buffer, which the CPU path cannot have",
                draw.name
            );
            if self.float_depth {
                wgsl::Flavour::DataFloatDepth
            } else {
                wgsl::Flavour::Data
            }
        } else {
            wgsl::Flavour::Storage
        };
        let source = wgsl::compose_draw_flavour(
            flavour,
            if soft {
                &self.prelude.camera_wgsl
            } else {
                &self.prelude.wgsl
            },
            &self.slots,
            &self.hooks,
            &options,
            &draw,
            program_slots,
            self.key.samples,
        )?;
        wgsl::validate(&source).with_context(|| format!("Composed draw `{}`", draw.name))?;
        let stages = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let mut entries = if self.cpu.is_some() {
            vec![data_entry(0), data_entry(1), axes_entry(stages)]
        } else {
            vec![
                storage_entry(0, stages, true),
                storage_entry(1, stages, true),
                axes_entry(stages),
            ]
        };
        entries.extend(options.bindings.iter().map(|b| layout_entry(b, stages)));
        if soft {
            entries.push(soft_depth_layout_entry(self.key.samples, self.float_depth));
        }
        let group_layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("particle draw"),
                entries: &entries,
            });
        let mut buffers = vec![(4, self.axes.clone())];
        let mut textures = Vec::new();
        match &self.cpu {
            Some(cpu) => {
                textures.push((0, cpu.state_view.clone()));
                textures.push((1, cpu.instance_view.clone()));
            }
            None => {
                buffers.push((0, self.states.clone()));
                buffers.push((1, self.instances.clone()));
            }
        }
        buffers.extend(
            options
                .bindings
                .iter()
                .map(|b| (b.binding, b.buffer.clone())),
        );
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&draw.name),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let mut layouts = vec![&self.prelude.layout, &group_layout];
        layouts.extend(self.slots_layout.as_ref());
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&draw.name),
                bind_group_layouts: &layouts,
                push_constant_ranges: &[],
            });
        let (pipeline, reveal_pipeline) = draw_pipelines(
            &self.device,
            &self.key,
            &draw,
            &shader,
            &layout,
            self.shared.borrow().split_smoke,
        );
        let mut made = Draw {
            program,
            recipe: draw,
            options,
            shader,
            layout,
            pipeline,
            reveal_pipeline,
            group: None,
            group_layout,
            buffers,
            textures,
            mesh,
        };
        if !soft {
            made.group = Some(made.make_group(&self.device, None));
        }
        Ok(made)
    }

    /// Swaps the resources behind the game's group 2 (the layout stays).
    pub fn set_slots(&mut self, entries: &[wgpu::BindGroupEntry<'_>]) -> Result<()> {
        let Some(layout) = &self.slots_layout else {
            bail!("These particles declared no slots");
        };
        self.shared.borrow_mut().slots_group =
            Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("particle slots"),
                layout,
                entries,
            }));
        Ok(())
    }

    /// Smoke drawn this frame, for [`SmokeResolve`].
    pub fn has_smoke(&self) -> bool {
        self.shared.borrow().has_smoke()
    }

    /// The post step that draws this frame's smoke (the draws added with
    /// [`Blend::Smoke`]) into weighted targets and lays it over the view's
    /// picture. Add it to the view's post chain; the view needs
    /// `store_depth`.
    pub fn smoke_resolve(&self) -> SmokeResolve {
        SmokeResolve::new(Rc::clone(&self.shared), self.targets_float)
    }

    // ----- Slots -----

    /// Takes a range of state slots that stays put until freed. `None` when
    /// no gap is long enough.
    pub fn allocate_slots(&mut self, slots: u32) -> Option<Range<u32>> {
        self.allocator.allocate(slots)
    }

    /// Gives back a range from [`Particles::allocate_slots`]; panics if it
    /// was not one (see [`SlotAllocator::free`]).
    pub fn free_slots(&mut self, range: Range<u32>) {
        self.allocator.free(range);
    }

    pub fn allocator(&self) -> &SlotAllocator {
        &self.allocator
    }

    /// The state buffer (96 bytes per slot), for copies and readback in
    /// tests and captures.
    pub fn states(&self) -> &wgpu::Buffer {
        &self.states
    }

    /// Slots per instance of a program.
    pub fn program_slots(&self, program: ProgramId) -> Option<u32> {
        self.programs.get(program.0 as usize).map(|p| p.slots)
    }

    pub fn config(&self) -> Config {
        self.config
    }

    fn program(&self, id: ProgramId) -> Result<&Program> {
        self.programs
            .get(id.0 as usize)
            .with_context(|| format!("Unknown program {}", id.0))
    }

    // ----- A frame -----

    /// Writes the camera basis (`sb_view_right()` and friends) from
    /// `view_projection`, which is `projection * view`. A view's frame does
    /// this itself in `prepare`; hosts that run the base without a view's
    /// frame call it once per frame.
    pub fn set_view(&self, queue: &wgpu::Queue, view_projection: Mat4) -> Result<()> {
        ensure!(
            view_projection.is_finite() && view_projection.determinant().abs() > 1e-12,
            "Invalid particle view"
        );
        let axes = GpuViewAxes::new(view_projection);
        self.view_axes.set(axes);
        queue.write_buffer(&self.axes, 0, bytemuck::bytes_of(&axes));
        Ok(())
    }

    /// Queues `instances` to run `program` this frame, in this order, as
    /// one dispatch. Dispatches run in the order they are queued. Writes the
    /// instance data and the dispatch window to the GPU (two buffer writes);
    /// nothing runs until [`Particles::encode_compute`].
    ///
    /// Errors, queueing nothing, when the program is unknown, the frame's
    /// instance or dispatch capacity is used up, or an instance's slots are
    /// outside the state buffer or past the program's slot count.
    pub fn queue_instances(
        &mut self,
        queue: &wgpu::Queue,
        program: ProgramId,
        instances: &[SbInstance],
    ) -> Result<()> {
        self.queue_budgeted(queue, program, instances, None)
    }

    /// [`Particles::queue_instances`] with each instance's share of the CPU
    /// budget (`None`: the program's).
    pub(crate) fn queue_budgeted(
        &mut self,
        queue: &wgpu::Queue,
        program: ProgramId,
        instances: &[SbInstance],
        asks: Option<&[Ask]>,
    ) -> Result<()> {
        let slots = self.program(program)?.slots;
        if instances.is_empty() {
            return Ok(());
        }
        let count = u32::try_from(instances.len()).context("Too many instances")?;
        ensure!(
            u64::from(self.cursor) + u64::from(count) <= u64::from(self.config.max_instances),
            "{} instances queued; the frame holds {}",
            u64::from(self.cursor) + u64::from(count),
            self.config.max_instances
        );
        ensure!(
            (self.pending.len() as u32) < self.config.max_dispatches,
            "More than {} dispatches in one frame",
            self.config.max_dispatches
        );
        ensure!(
            u64::from(count) * u64::from(slots) <= u64::from(u32::MAX),
            "The dispatch is too large"
        );
        for (index, instance) in instances.iter().enumerate() {
            let [first, used, ..] = instance.slots;
            ensure!(
                used > 0 && used <= slots,
                "Instance {index} uses {used} slots; the program has {slots}"
            );
            ensure!(
                u64::from(first) + u64::from(used) <= u64::from(self.config.state_slots),
                "Instance {index} slots {first}.. +{used} are outside the {} state slots",
                self.config.state_slots
            );
        }
        let batch = Batch {
            program,
            first: self.cursor,
            count,
        };
        if let Some(cpu) = &mut self.cpu {
            // Kept until the programs run; written to the GPU then.
            cpu.queue = Some(queue.clone());
            let default = self.programs[program.0 as usize].budget;
            cpu.instances.truncate(batch.first as usize);
            cpu.instances.extend_from_slice(instances);
            cpu.asked.truncate(batch.first as usize);
            match asks {
                Some(asks) => cpu.asked.extend_from_slice(asks),
                None => cpu.asked.resize(cpu.instances.len(), default.into()),
            }
        } else {
            queue.write_buffer(
                &self.instances,
                u64::from(self.cursor) * INSTANCE_BYTES,
                bytemuck::cast_slice(instances),
            );
            queue.write_buffer(
                &self.dispatches,
                self.pending.len() as u64 * self.dispatch_stride,
                bytemuck::bytes_of(&GpuDispatch {
                    first: batch.first,
                    count,
                    unused: [0; 2],
                }),
            );
        }
        self.cursor += count;
        self.pending.push(batch);
        Ok(())
    }

    /// Runs the queued programs in one compute pass, in queue order, and
    /// starts the next frame's queue. `frame_group` is group 0. A frame
    /// with nothing queued records nothing, and draws nothing. A view's
    /// frame calls this at [`Stage::Compute`].
    pub fn encode_compute(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame_group: &wgpu::BindGroup,
    ) -> Result<()> {
        self.encode_compute_timed(encoder, frame_group, None)
    }

    /// [`Particles::encode_compute`] with GPU timestamps around the pass.
    pub fn encode_compute_timed(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame_group: &wgpu::BindGroup,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> Result<()> {
        if self.pending.is_empty() {
            self.shared.borrow_mut().submitted.clear();
            self.cursor = 0;
            if let Some(cpu) = &mut self.cpu {
                cpu.stats = CpuStats::default();
            }
            return Ok(());
        }
        let slots_group = self.shared.borrow().slots_group.clone();
        if self.slots_layout.is_some() && slots_group.is_none() {
            bail!("Call set_slots before the first dispatch: the particles declare group 2");
        }
        if self.cpu.is_some() {
            self.run_on_cpu(encoder);
        } else {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("particle programs"),
                timestamp_writes,
            });
            for (index, batch) in self.pending.iter().enumerate() {
                let program = &self.programs[batch.program.0 as usize];
                let Some((pipeline, group)) = &program.compute else {
                    continue;
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, frame_group, &[]);
                let offset = index as u64 * self.dispatch_stride;
                pass.set_bind_group(1, group, &[offset as u32]);
                if let Some(group) = &slots_group {
                    pass.set_bind_group(2, group, &[]);
                }
                let workgroups = (batch.count * program.slots).div_ceil(WORKGROUP_SIZE);
                let x = workgroups.min(MAX_WORKGROUPS_X);
                let y = workgroups.div_ceil(MAX_WORKGROUPS_X);
                pass.dispatch_workgroups(x, y, 1);
            }
        }
        self.shared.borrow_mut().submitted = std::mem::take(&mut self.pending);
        self.cursor = 0;
        Ok(())
    }

    /// Runs the queued programs' CPU recipes in queue order and writes what
    /// changed to the buffers and, through `encoder`, the data textures.
    /// Leaves in `pending` only the batches that ran.
    fn run_on_cpu(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(cpu) = &mut self.cpu else {
            return;
        };
        let programs = &self.programs;
        self.pending.retain(|batch| {
            let program = &programs[batch.program.0 as usize];
            let missing = program.ranges.iter().find(|r| r.recipe.is_none());
            if let Some(range) = missing
                && !cpu.skipped.contains(&batch.program)
            {
                log::warn!(
                    "Particle program {} is skipped on the CPU path: range `{}` has no CPU \
                     recipe (Particles::set_cpu_recipe)",
                    batch.program.0,
                    range.name
                );
                cpu.skipped.push(batch.program);
            }
            missing.is_none()
        });
        let pending = &self.pending;
        let batches = || {
            pending
                .iter()
                .flat_map(|b| (b.first..b.first + b.count).map(move |i| (b.program, i as usize)))
        };
        cpu.asks.clear();
        cpu.asks.extend(batches().map(|(_, i)| Ask {
            used: cpu.instances[i].slots[1],
            ..cpu.asked[i]
        }));
        cpu::share(
            &cpu.asks,
            cpu.config.max_live_slots,
            &mut cpu.order,
            &mut cpu.grants,
        );
        cpu.stats = CpuStats::default();
        cpu.dirty.clear();
        cpu.runs.clear();
        let axes = self.view_axes.get();
        let mut slots = CpuSlots {
            states: &mut cpu.states,
            axes: [axes.right, axes.up, axes.forward].map(|a| glam::Vec3::new(a[0], a[1], a[2])),
            eye: self.eye.get(),
            hooks: &*cpu.hooks,
        };
        for ((program, index), &grant) in batches().zip(&cpu.grants) {
            let instance = cpu.instances[index];
            let [first, used, ..] = instance.slots;
            cpu.stats.asked_slots += u64::from(used);
            if grant == 0 {
                cpu.dropped.insert(first);
                continue;
            }
            if cpu.dropped.remove(&first) {
                slots.states[first as usize..(first + used) as usize].fill(SbParticle::HIDDEN);
            }
            for range in &programs[program.0 as usize].ranges {
                let Some(recipe) = &range.recipe else {
                    continue;
                };
                for local in range.slots.start..range.slots.end.min(used) {
                    let slot = first + local;
                    if cpu::runs(local, used, grant) {
                        recipe(&mut slots, &instance, local - range.slots.start, slot);
                    } else {
                        slots.hide(slot);
                    }
                }
            }
            cpu.dirty.mark(first, used);
            cpu.stats.live_slots += u64::from(grant);
            let index = index as u32;
            match cpu.runs.last_mut() {
                Some(run) if run.program == program && run.first + run.count == index => {
                    run.count += 1;
                }
                _ => cpu.runs.push(Batch {
                    program,
                    first: index,
                    count: 1,
                }),
            }
        }
        let end = self.pending.iter().map(|b| b.first + b.count).max();
        self.pending.clear();
        self.pending.extend_from_slice(&cpu.runs);
        let Some(queue) = &cpu.queue else {
            return;
        };
        let row_bytes = cpu::SLOTS_PER_ROW * STATE_BYTES as u32;
        let mut from = 0;
        while let Some(rows) = cpu.dirty.run_from(from) {
            from = rows.end;
            let slots = (rows.start * cpu::SLOTS_PER_ROW) as usize
                ..(rows.end * cpu::SLOTS_PER_ROW) as usize;
            let bytes: &[u8] = bytemuck::cast_slice(&cpu.states[slots]);
            let offset = u64::from(rows.start) * u64::from(row_bytes);
            queue.write_buffer(&self.states, offset, bytes);
            copy_rows(encoder, &self.states, &cpu.state_texture, row_bytes, rows);
            cpu.stats.upload_bytes += bytes.len() as u64;
        }
        if let Some(end) = end {
            let rows = end.div_ceil(cpu::INSTANCES_PER_ROW);
            let row_bytes = cpu::INSTANCES_PER_ROW * INSTANCE_BYTES as u32;
            let bytes: &[u8] = bytemuck::cast_slice(&cpu.instances[..end as usize]);
            queue.write_buffer(&self.instances, 0, bytes);
            copy_rows(
                encoder,
                &self.instances,
                &cpu.instance_texture,
                row_bytes,
                0..rows,
            );
            cpu.stats.upload_bytes += bytes.len() as u64;
        }
    }

    /// Draws this frame's particles at `stage` (every draw but smoke, in the
    /// order they were added) into a scene pass, setting group 0 to
    /// `frame_group`. A view's frame does this itself.
    pub fn draw_stage(
        &self,
        stage: Stage,
        pass: &mut wgpu::RenderPass<'_>,
        frame_group: &wgpu::BindGroup,
    ) {
        self.shared
            .borrow()
            .draw(Some(stage), pass, Some(frame_group));
    }

    /// Draws this frame's smoke into the pass from
    /// [`super::WeightedBlend::begin_accumulation`]. [`Particles::smoke_resolve`]
    /// does this in a view's post chain, and is the only way on WebGL2, where
    /// smoke takes two passes.
    pub fn draw_smoke(&self, pass: &mut wgpu::RenderPass<'_>, frame_group: &wgpu::BindGroup) {
        self.shared.borrow().draw(None, pass, Some(frame_group));
    }

    /// Remakes the draws' pipelines for a view whose formats, sample count
    /// or depth direction changed. A view's frame does this in `resize`.
    /// Soft draws are composed again (their scene depth texture depends on
    /// the sample count); they need their depth bound again.
    pub fn retarget(&mut self, key: PipelineKey) -> Result<()> {
        if key == self.key {
            return Ok(());
        }
        self.key = key;
        let draws = std::mem::take(&mut self.shared.borrow_mut().draws);
        let mut remade = Vec::with_capacity(draws.len());
        for mut draw in draws {
            if draw.is_soft() {
                let Draw {
                    program,
                    recipe,
                    mesh,
                    options,
                    ..
                } = draw;
                remade.push(self.make_draw(program, recipe, mesh, options)?);
            } else {
                (draw.pipeline, draw.reveal_pipeline) = draw_pipelines(
                    &self.device,
                    &self.key,
                    &draw.recipe,
                    &draw.shader,
                    &draw.layout,
                    self.shared.borrow().split_smoke,
                );
                remade.push(draw);
            }
        }
        let mut shared = self.shared.borrow_mut();
        shared.draws = remade;
        shared.forget_depth();
        Ok(())
    }
}

impl RenderFeature for Particles {
    /// Keeps the view's frame group for the smoke step and writes the
    /// camera basis.
    fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<()> {
        {
            let mut shared = self.shared.borrow_mut();
            shared.frame_group = Some(ctx.view.frame_group.clone());
            if shared.wants_core_depth() {
                // The same texture type the core uses for its scene depth.
                ensure!(
                    ctx.view.scene_depth_wgsl_type()
                        == if self.float_depth {
                            "texture_2d<f32>"
                        } else {
                            wgsl::soft_depth_type(self.key.samples)
                        }
                        && ctx
                            .view
                            .scene_depth_layout_entry(
                                SOFT_DEPTH_BINDING,
                                wgpu::ShaderStages::FRAGMENT
                            )
                            .ty
                            == soft_depth_layout_entry(self.key.samples, self.float_depth).ty,
                    "The core's scene depth is not the one the soft draws were made for"
                );
                ctx.request_scene_depth();
            }
        }
        let camera = ctx.view.camera;
        self.set_cpu_eye(camera.eye);
        self.set_view(ctx.view.queue, camera.projection * camera.view)
    }

    /// Runs the queued programs at [`Stage::Compute`].
    fn encode(&mut self, stage: Stage, ctx: &mut EncodeCtx<'_>) -> Result<()> {
        if stage == Stage::Compute {
            self.encode_compute(ctx.encoder, ctx.view.frame_group)?;
        }
        Ok(())
    }

    /// Group 0 is already set by the view's frame.
    fn draw(&self, stage: Stage, pass: &mut wgpu::RenderPass<'_>, ctx: &DrawCtx<'_>) {
        if let Some(depth) = ctx.scene_depth {
            let mut shared = self.shared.borrow_mut();
            // Once a frame: pass B's stages share the one copy.
            if shared.depth_frame != Some(ctx.view.input.frame) {
                shared.depth_frame = Some(ctx.view.input.frame);
                if !shared.hand_bound {
                    shared.bind_depth(ctx.view.device, depth, false);
                }
                if shared.cpu {
                    shared.smoke_depth = Some(depth.clone());
                }
            }
        }
        self.shared.borrow().draw(Some(stage), pass, None);
    }

    fn resize(&mut self, ctx: &ViewCtx<'_>) -> Result<()> {
        self.retarget(ctx.pipeline_key())?;
        // The view's targets were remade: a depth bound for the old ones is
        // stale (smoke rebinds its own every frame).
        if self.size.is_some_and(|size| size != ctx.size) {
            self.shared.borrow_mut().forget_depth();
        }
        self.shared.borrow_mut().depth_frame = None;
        self.size = Some(ctx.size);
        Ok(())
    }
}

/// Copies rows `rows` of a data buffer into the same rows of its texture.
fn copy_rows(
    encoder: &mut wgpu::CommandEncoder,
    buffer: &wgpu::Buffer,
    texture: &wgpu::Texture,
    row_bytes: u32,
    rows: Range<u32>,
) {
    encoder.copy_buffer_to_texture(
        wgpu::TexelCopyBufferInfo {
            buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: u64::from(rows.start) * u64::from(row_bytes),
                bytes_per_row: Some(row_bytes),
                rows_per_image: None,
            },
        },
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: 0,
                y: rows.start,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::Extent3d {
            width: texture.width(),
            height: rows.end - rows.start,
            depth_or_array_layers: 1,
        },
    );
}

fn data_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// A draw's pipeline, and the reveal one of a split smoke draw.
fn draw_pipelines(
    device: &wgpu::Device,
    key: &PipelineKey,
    draw: &DrawRecipe,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    split_smoke: bool,
) -> (wgpu::RenderPipeline, Option<wgpu::RenderPipeline>) {
    let split = split_smoke && draw.blend == Blend::Smoke;
    let make = |keep| render_pipeline(device, key, draw, shader, layout, keep);
    (make(split.then_some(0)), split.then(|| make(Some(1))))
}

/// `keep`: the only colour target of the draw's to write, if not all.
fn render_pipeline(
    device: &wgpu::Device,
    key: &PipelineKey,
    draw: &DrawRecipe,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    keep: Option<usize>,
) -> wgpu::RenderPipeline {
    let add = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    let mut colors: Vec<Option<wgpu::ColorTargetState>> = match draw.blend {
        Blend::Opaque => vec![Some(key.color_target(None))],
        Blend::Additive => vec![Some(key.color_target(Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        })))],
        Blend::Alpha => vec![Some(
            key.color_target(Some(wgpu::BlendState::ALPHA_BLENDING)),
        )],
        Blend::Smoke => {
            let reveal = wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            };
            vec![
                Some(key.color_target(Some(wgpu::BlendState {
                    color: add,
                    alpha: add,
                }))),
                Some(wgpu::ColorTargetState {
                    format: super::smoke::REVEAL_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: reveal,
                        alpha: reveal,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ]
        }
    };
    if let Some(keep) = keep {
        for (index, target) in colors.iter_mut().enumerate() {
            if index != keep {
                *target = None;
            }
        }
    }
    let vertex_entry = format!("vs_{}", draw.name);
    let fragment_entry = format!("fs_{}", draw.name);
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(&draw.name),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(&vertex_entry),
            buffers: &draw.vertex_layouts,
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(&fragment_entry),
            targets: &colors,
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: draw.cull,
            ..Default::default()
        },
        depth_stencil: Some(key.depth_stencil(draw.blend == Blend::Opaque)),
        multisample: key.multisample(),
        multiview: None,
        cache: None,
    })
}

fn storage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn axes_entry(visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 4,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(size_of::<GpuViewAxes>() as u64),
        },
        count: None,
    }
}

fn layout_entry(
    binding: &ProgramBinding,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: binding.binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: binding.ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Binding numbers are free from 5, and 2 is for the continuous layer.
fn check_bindings(options: &ProgramOptions, compute: bool) -> Result<()> {
    for (i, ProgramBinding { binding, ty, .. }) in options.bindings.iter().enumerate() {
        ensure!(
            *binding == 2 || *binding >= 5,
            "Group 1 binding {binding} is the base's (0, 1, 3 and 4); use 2 or 5 and up"
        );
        ensure!(
            !options.bindings[..i].iter().any(|b| b.binding == *binding),
            "Group 1 binding {binding} is given twice"
        );
        ensure!(
            compute || !matches!(ty, wgpu::BufferBindingType::Storage { read_only: false }),
            "Draws cannot write storage (binding {binding})"
        );
    }
    Ok(())
}
