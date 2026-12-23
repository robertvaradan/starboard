//! Weighted blended transparency for [`super::Blend::Smoke`] draws.
//!
//! Smoke draws add into two targets, an accumulation of premultiplied
//! colour weighted by `weight(alpha, depth)` and a reveal (product of
//! `1 - alpha`), without sorting. [`WeightedBlend`] owns the targets and the
//! resolve that lays the result over the scene. The pieces are usable on
//! their own; [`SmokeResolve`] is the in-place post step that wires them into
//! a view's chain.
use super::gpu::Shared;
use anyhow::{Context, Result, ensure};
use starboard_render::post::{PostCtx, PostSetup, PostStep};
use std::cell::RefCell;
use std::rc::Rc;

/// The reveal target's format.
pub const REVEAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

const RESOLVE: &str = "\
@group(0) @binding(0) var accumulation: texture_2d<f32>;
@group(0) @binding(1) var reveal: texture_2d<f32>;
@vertex fn vs_fullscreen(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs_resolve(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(position.xy);
    let weighted = textureLoad(accumulation, pixel, 0);
    let transmission = clamp(textureLoad(reveal, pixel, 0).r, 0.0, 1.0);
    let smoke = weighted.rgb / max(weighted.a, 0.0000001);
    // Blended onto the scene as `src + dst * transmission`.
    return vec4(smoke * (1.0 - transmission), transmission);
}
";

/// The WGSL of the resolve pass (for validation and review).
pub fn resolve_wgsl() -> &'static str {
    RESOLVE
}

/// Accumulation targets for [`super::Blend::Smoke`], sized and sampled like
/// the view. Resolved over the scene by [`SmokeResolve`], an in-place post
/// step that needs the view's `store_depth`.
pub struct WeightedBlend {
    size: [u32; 2],
    format: wgpu::TextureFormat,
    accumulation: wgpu::TextureView,
    reveal: wgpu::TextureView,
    accumulation_msaa: Option<wgpu::TextureView>,
    reveal_msaa: Option<wgpu::TextureView>,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}
impl WeightedBlend {
    /// Targets of `size` pixels. `format` is the scene's HDR format (what
    /// accumulation holds and the resolve writes); `samples` the view's
    /// sample count, which the smoke draws' pipelines must share.
    pub fn new(
        device: &wgpu::Device,
        size: [u32; 2],
        format: wgpu::TextureFormat,
        samples: u32,
    ) -> Result<Self> {
        ensure!(size[0] > 0 && size[1] > 0, "Smoke targets need a size");
        ensure!(
            matches!(samples, 1 | 2 | 4 | 8),
            "Smoke needs 1, 2, 4 or 8 samples, not {samples}"
        );
        let texture = |format, sample_count| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("smoke transparency"),
                    size: wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smoke resolve"),
            entries: &(0..2)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                })
                .collect::<Vec<_>>(),
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smoke resolve"),
            source: wgpu::ShaderSource::Wgsl(RESOLVE.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smoke resolve"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smoke resolve"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_resolve"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    // `smoke * (1 - T) + scene * T`; the scene's alpha stays.
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::SrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        Ok(Self {
            size,
            format,
            accumulation: texture(format, 1),
            reveal: texture(REVEAL_FORMAT, 1),
            accumulation_msaa: (samples > 1).then(|| texture(format, samples)),
            reveal_msaa: (samples > 1).then(|| texture(REVEAL_FORMAT, samples)),
            layout,
            pipeline,
        })
    }

    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Opens the accumulation pass: both targets cleared (accumulation to 0,
    /// reveal to 1) and the scene depth attached read-only, so smoke is
    /// hidden behind opaque things. Draw with [`super::Particles::draw_smoke`].
    /// `depth` must have the targets' size and sample count.
    pub fn begin_accumulation<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
    ) -> wgpu::RenderPass<'e> {
        self.begin(encoder, depth, [true; 2])
    }

    /// The accumulation pass with the targets named: WebGL2 cannot blend the
    /// two differently in one pass, so there each has its own.
    fn begin<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        targets: [bool; 2],
    ) -> wgpu::RenderPass<'e> {
        fn attachment<'a>(
            single: &'a wgpu::TextureView,
            msaa: Option<&'a wgpu::TextureView>,
            clear: wgpu::Color,
        ) -> wgpu::RenderPassColorAttachment<'a> {
            wgpu::RenderPassColorAttachment {
                view: msaa.unwrap_or(single),
                resolve_target: msaa.map(|_| single),
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: if msaa.is_some() {
                        wgpu::StoreOp::Discard
                    } else {
                        wgpu::StoreOp::Store
                    },
                },
            }
        }
        // wgpu's GL backend numbers clears as if empty slots were not there, so
        // the reveal, alone in slot 1, is cleared in slot 0 of its own pass.
        let alone = !targets[0];
        if alone {
            let mut clear = attachment(&self.reveal, self.reveal_msaa.as_ref(), wgpu::Color::WHITE);
            // The next pass loads it.
            clear.ops.store = wgpu::StoreOp::Store;
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("weighted smoke reveal clear"),
                color_attachments: &[Some(clear)],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("weighted smoke accumulation"),
            color_attachments: &[
                targets[0].then(|| {
                    attachment(
                        &self.accumulation,
                        self.accumulation_msaa.as_ref(),
                        wgpu::Color::TRANSPARENT,
                    )
                }),
                targets[1].then(|| {
                    let mut reveal =
                        attachment(&self.reveal, self.reveal_msaa.as_ref(), wgpu::Color::WHITE);
                    if alone {
                        reveal.ops.load = wgpu::LoadOp::Load;
                    }
                    reveal
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: None,
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        })
    }

    /// Lays the accumulated smoke over `scene` in place: the smoke is
    /// blended onto what is there (`smoke * (1 - T) + scene * T`).
    pub fn resolve(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        scene: &wgpu::TextureView,
    ) {
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smoke resolve"),
            layout: &self.layout,
            entries: &[&self.accumulation, &self.reveal]
                .iter()
                .enumerate()
                .map(|(i, view)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: wgpu::BindingResource::TextureView(view),
                })
                .collect::<Vec<_>>(),
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("smoke resolve"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: scene,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// The scene format the targets were made for.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }
}

/// The in-place post step that draws the smoke and resolves it over the
/// view's scene (before glow and the rest of the chain). Made by
/// [`super::Particles::smoke_resolve`]; the view needs `store_depth`, and
/// the step draws what the particles' compute stage ran this frame. A frame
/// without smoke records nothing.
pub struct SmokeResolve {
    shared: Rc<RefCell<Shared>>,
    targets: Option<WeightedBlend>,
    /// False without float targets: there is no smoke to accumulate.
    targets_float: bool,
}
impl SmokeResolve {
    pub(crate) fn new(shared: Rc<RefCell<Shared>>, targets_float: bool) -> Self {
        Self {
            shared,
            targets_float,
            targets: None,
        }
    }
}
impl PostStep for SmokeResolve {
    fn in_place(&self) -> bool {
        true
    }
    fn resize(&mut self, setup: &PostSetup<'_>) -> Result<()> {
        if !self.targets_float {
            return Ok(());
        }
        self.targets = Some(WeightedBlend::new(
            setup.device,
            setup.input_size,
            setup.input_format,
            setup.samples,
        )?);
        Ok(())
    }
    fn encode(&mut self, ctx: &mut PostCtx<'_>) -> Result<()> {
        if !self.shared.borrow().has_smoke() {
            return Ok(());
        }
        let depth = ctx
            .depth
            .context("Smoke needs the scene depth: make the view with store_depth")?;
        // Soft smoke reads the stored depth, which this pass attaches
        // read-only: bound anew each frame, as the view may remake it.
        let sampled = self.shared.borrow().smoke_depth();
        self.shared
            .borrow_mut()
            .bind_depth(ctx.device, sampled.as_ref().unwrap_or(depth), true);
        let shared = self.shared.borrow();
        let frame_group = shared
            .frame_group
            .as_ref()
            .context("Smoke draws before the view's first frame prepared the particles")?;
        let targets = self
            .targets
            .as_ref()
            .context("SmokeResolve was not sized (resize)")?;
        ensure!(
            targets.size() == ctx.input_size,
            "Smoke targets are {:?}, the picture {:?}",
            targets.size(),
            ctx.input_size
        );
        if shared.split_smoke {
            for reveal in [false, true] {
                let mut pass = targets.begin(ctx.encoder, depth, [!reveal, reveal]);
                shared.draw_target(None, reveal, &mut pass, Some(frame_group));
            }
        } else {
            let mut pass = targets.begin_accumulation(ctx.encoder, depth);
            shared.draw(None, &mut pass, Some(frame_group));
        }
        targets.resolve(ctx.device, ctx.encoder, ctx.input);
        Ok(())
    }
}
