//! Particle states, programs and draws on the GPU.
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
use std::cell::RefCell;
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
    /// The pipeline and its group 1; None without compute.
    gpu: Option<(wgpu::ComputePipeline, wgpu::BindGroup)>,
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
    /// Group 1. A soft draw has none until a scene depth is bound to it.
    group: Option<wgpu::BindGroup>,
    group_layout: wgpu::BindGroupLayout,
    /// What group 1 binds besides the scene depth.
    buffers: Vec<(u32, wgpu::Buffer)>,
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
fn soft_depth_layout_entry(samples: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: SOFT_DEPTH_BINDING,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: samples > 1,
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
        !self.hand_bound
            && self
                .draws
                .iter()
                .any(|d| d.is_soft() && d.recipe.blend != Blend::Smoke)
    }

    /// Drops what the soft draws were bound to (the view's targets were
    /// remade): the core's depth is bound again in the next pass B, a hand-bound
    /// one by the host.
    fn forget_depth(&mut self) {
        self.hand_bound = false;
        self.depth_frame = None;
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
                    pass.set_pipeline(&draw.pipeline);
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
    /// Whether the device has compute; without it nothing is drawn.
    supported: bool,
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
        let prelude = Prelude::for_view(
            setup.frame_layout,
            setup.game_slots,
            setup.hooks,
            &slots.modules,
        );
        Self::with_prelude(
            setup.device,
            prelude,
            PipelineKey::for_slots(setup.settings, setup.game_slots),
            config,
            slots,
            hooks,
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
        let supported = Capabilities::from_limits(device).compute;
        let state_bytes = u64::from(config.state_slots) * STATE_BYTES;
        ensure!(
            !supported
                || state_bytes <= u64::from(limits.max_storage_buffer_binding_size)
                    && state_bytes <= limits.max_buffer_size,
            "{} state slots are {state_bytes} bytes, past the device's storage buffer limit of {}",
            config.state_slots,
            limits.max_storage_buffer_binding_size
        );
        let instance_bytes = u64::from(config.max_instances) * INSTANCE_BYTES;
        ensure!(
            !supported || instance_bytes <= u64::from(limits.max_storage_buffer_binding_size),
            "{} instances are past the device's storage buffer limit",
            config.max_instances
        );
        for entry in &slots.entries {
            ensure!(
                entry.binding < 16,
                "Particle slots at group 2 binding {} (the game's resources are at group 2, bindings 0 to 15)",
                entry.binding
            );
        }
        let slots_layout = (supported && !slots.entries.is_empty()).then(|| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("particle slots"),
                entries: &slots.entries,
            })
        });
        let dispatch_stride = u64::from(limits.min_uniform_buffer_offset_alignment)
            .max(size_of::<GpuDispatch>() as u64);
        // Without compute nothing is stored: a few bytes and no storage
        // usage keep the accessors working.
        let buffer = |label, size: u64, mut usage: wgpu::BufferUsages| {
            let size = if supported || usage.contains(wgpu::BufferUsages::UNIFORM) {
                size
            } else {
                usage.remove(wgpu::BufferUsages::STORAGE);
                16
            };
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let shared = Shared {
            slots_declared: slots_layout.is_some(),
            ..Shared::default()
        };
        Ok(Self {
            device: device.clone(),
            prelude,
            key,
            hooks,
            slots,
            slots_layout,
            states: buffer(
                "particle states",
                state_bytes,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            ),
            instances: buffer(
                "particle instances",
                instance_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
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
            supported,
        })
    }

    /// False where the device has no compute or storage buffers (WebGL2).
    /// These particles then take programs, draws and instances and check
    /// them as usual, but create no pipelines or storage buffers and draw
    /// nothing; [`SmokeResolve`] leaves the picture as it is.
    pub fn supported(&self) -> bool {
        self.supported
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
        if !self.supported {
            let id = ProgramId(self.programs.len() as u32);
            self.programs.push(Program {
                slots: layout.slots(),
                gpu: None,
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
        let id = ProgramId(self.programs.len() as u32);
        self.programs.push(Program {
            slots: layout.slots(),
            gpu: Some((pipeline, group)),
        });
        Ok(id)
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
        if !self.supported {
            self.program(program)?;
            return check_bindings(&options, false);
        }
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
        if !self.supported {
            return;
        }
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
        let source = wgsl::compose_draw_for(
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
        let mut entries = vec![
            storage_entry(0, stages, true),
            storage_entry(1, stages, true),
            axes_entry(stages),
        ];
        entries.extend(options.bindings.iter().map(|b| layout_entry(b, stages)));
        if soft {
            entries.push(soft_depth_layout_entry(self.key.samples));
        }
        let group_layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("particle draw"),
                entries: &entries,
            });
        let mut buffers = vec![
            (0, self.states.clone()),
            (1, self.instances.clone()),
            (4, self.axes.clone()),
        ];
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
        let pipeline = render_pipeline(&self.device, &self.key, &draw, &shader, &layout);
        let mut made = Draw {
            program,
            recipe: draw,
            options,
            shader,
            layout,
            pipeline,
            group: None,
            group_layout,
            buffers,
            mesh,
        };
        if !soft {
            made.group = Some(made.make_group(&self.device, None));
        }
        Ok(made)
    }

    /// Swaps the resources behind the game's group 2 (the layout stays).
    pub fn set_slots(&mut self, entries: &[wgpu::BindGroupEntry<'_>]) -> Result<()> {
        if !self.supported && !self.slots.entries.is_empty() {
            return Ok(());
        }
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
        SmokeResolve::new(Rc::clone(&self.shared), self.supported)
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
        queue.write_buffer(
            &self.axes,
            0,
            bytemuck::bytes_of(&GpuViewAxes::new(view_projection)),
        );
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
        if !self.supported {
            return Ok(());
        }
        let batch = Batch {
            program,
            first: self.cursor,
            count,
        };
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
            return Ok(());
        }
        let slots_group = self.shared.borrow().slots_group.clone();
        if self.slots_layout.is_some() && slots_group.is_none() {
            bail!("Call set_slots before the first dispatch: the particles declare group 2");
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("particle programs"),
                timestamp_writes,
            });
            for (index, batch) in self.pending.iter().enumerate() {
                let program = &self.programs[batch.program.0 as usize];
                let (pipeline, group) = program.gpu.as_ref().expect("queued only with compute");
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
    /// does this in a view's post chain.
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
                draw.pipeline = render_pipeline(
                    &self.device,
                    &self.key,
                    &draw.recipe,
                    &draw.shader,
                    &draw.layout,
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
                    ctx.view.scene_depth_wgsl_type() == wgsl::soft_depth_type(self.key.samples)
                        && ctx
                            .view
                            .scene_depth_layout_entry(
                                SOFT_DEPTH_BINDING,
                                wgpu::ShaderStages::FRAGMENT
                            )
                            .ty
                            == soft_depth_layout_entry(self.key.samples).ty,
                    "The core's scene depth is not the one the soft draws were made for"
                );
                ctx.request_scene_depth();
            }
        }
        let camera = ctx.view.camera;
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
            if !shared.hand_bound && shared.depth_frame != Some(ctx.view.input.frame) {
                shared.depth_frame = Some(ctx.view.input.frame);
                shared.bind_depth(ctx.view.device, depth, false);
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

fn render_pipeline(
    device: &wgpu::Device,
    key: &PipelineKey,
    draw: &DrawRecipe,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
) -> wgpu::RenderPipeline {
    let add = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    let colors: Vec<Option<wgpu::ColorTargetState>> = match draw.blend {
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
