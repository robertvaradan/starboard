//! Glow, filmic curve and grade in one step.
//!
//! The step writes the finished picture, so it is the one place (besides a
//! game's own steps) that converts colour:
//! 1. `glow` (optional): the input is shrunk through up to four levels (the
//!    first with firefly suppression: bright texels are weighted down), and
//!    the composite adds each level, smoothly (cubic B-spline) interpolated
//!    and scaled by its weight, to the scene.
//! 2. The scene times `exposure` goes through a filmic curve (Narkowicz's fit
//!    of the ACES reference) to 0..1.
//! 3. The game's `sb_grade(linear) -> vec3` (identity when none).
//! 4. For an output format that is not an sRGB format, the sRGB curve is
//!    applied, since its texels are display values; an sRGB format encodes in
//!    hardware.
//!
//! The grade is spliced into the shader; invalid WGSL there is reported by
//! wgpu when the step is resized. This shader is written for starboard; no code is taken from other
//! projects, so no further notice ships with it.
use super::{PostCtx, PostSetup, PostStep};
use anyhow::{Result, ensure};
use wgpu::util::DeviceExt;

#[derive(Clone, Debug, PartialEq)]
pub struct Glow {
    /// Pyramid levels, 1 to 4.
    pub levels: u32,
    /// Weights of levels 1.. in the composite; one per level.
    pub weights: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct CompositeSettings {
    pub glow: Option<Glow>,
    /// Multiplies the scene before the filmic curve.
    pub exposure: f32,
    /// WGSL defining `fn sb_grade(linear: vec3<f32>) -> vec3<f32>`,
    /// applied after the filmic curve. None: no grade.
    pub grade: Option<String>,
}
impl Default for CompositeSettings {
    fn default() -> Self {
        Self {
            glow: None,
            exposure: 1.0,
            grade: None,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    weights: [f32; 4],
    output_exposure: [f32; 4],
    texel: [f32; 4],
}

struct Level {
    view: wgpu::TextureView,
    /// Reads the previous level (none for the first, which reads the input).
    group: Option<wgpu::BindGroup>,
    params: wgpu::Buffer,
}

struct Sized {
    down_first: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    levels: Vec<Level>,
    composite_params: wgpu::Buffer,
    input_size: [u32; 2],
}

pub struct Composite {
    settings: CompositeSettings,
    sampler: wgpu::Sampler,
    state: Option<Sized>,
}
impl Composite {
    /// Checks the settings and makes what does not depend on size; the
    /// targets and pipelines follow at `resize`, which the post chain calls.
    pub fn new(setup: &PostSetup<'_>, settings: CompositeSettings) -> Result<Self> {
        Self::for_device(setup.device, settings)
    }

    /// [`Self::new`] from just the device, for when no [`PostSetup`] exists
    /// yet (the chain makes the real ones).
    pub fn for_device(device: &wgpu::Device, settings: CompositeSettings) -> Result<Self> {
        if let Some(glow) = &settings.glow {
            ensure!(
                (1..=4).contains(&glow.levels),
                "Glow needs 1 to 4 levels, not {}",
                glow.levels
            );
            ensure!(
                glow.weights.len() == glow.levels as usize,
                "Glow has {} levels but {} weights",
                glow.levels,
                glow.weights.len()
            );
        }
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("starboard composite"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Ok(Self {
            settings,
            sampler,
            state: None,
        })
    }

    fn levels(&self) -> usize {
        self.settings
            .glow
            .as_ref()
            .map_or(0, |glow| glow.levels as usize)
    }

    fn source(&self) -> String {
        shader_source(&self.settings)
    }
}

/// The composite's WGSL for these settings (without the uniformity prefix).
pub(crate) fn shader_source(settings: &CompositeSettings) -> String {
    let levels = settings
        .glow
        .as_ref()
        .map_or(0, |glow| glow.levels as usize);
    let bindings: String = (0..levels)
        .map(|i| {
            format!(
                "@group(0) @binding({}) var glow{i}: texture_2d<f32>;\n",
                3 + i
            )
        })
        .collect();
    let add: String = (0..levels)
        .map(|i| format!("    c += params.weights[{i}] * bicubic(glow{i}, uv);\n"))
        .collect();
    let grade = settings
        .grade
        .clone()
        .unwrap_or_else(|| "fn sb_grade(c: vec3<f32>) -> vec3<f32> { return c; }".to_string());
    include_str!("composite.wgsl")
        .replace("{{LEVEL_BINDINGS}}", &bindings)
        .replace("{{GLOW_ADD}}", &add)
        .replace("{{GRADE}}", &grade)
}

fn entry(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}

fn texel(size: [u32; 2]) -> [f32; 2] {
    [1.0 / size[0].max(1) as f32, 1.0 / size[1].max(1) as f32]
}

impl PostStep for Composite {
    fn resize(&mut self, setup: &PostSetup<'_>) -> Result<()> {
        let device = setup.device;
        let source = self.source();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("starboard composite"),
            source: wgpu::ShaderSource::Wgsl(format!("{}{source}", crate::wgsl::UNIFORMITY).into()),
        });
        let pipeline = |entry: &str, format: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        let down_first = pipeline("fs_down_first", setup.input_format);
        let down = pipeline("fs_down", setup.input_format);
        let composite = pipeline("fs_composite", setup.output_format);
        let uniform = |params: Params| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("starboard composite params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let weights = self.settings.glow.as_ref().map_or([0.0; 4], |glow| {
            let mut weights = [0.0; 4];
            weights[..glow.weights.len()].copy_from_slice(&glow.weights);
            weights
        });
        let mut levels: Vec<Level> = Vec::new();
        let mut source_size = setup.input_size;
        for i in 0..self.levels() {
            let size = [(source_size[0] / 2).max(1), (source_size[1] / 2).max(1)];
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("starboard glow"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: setup.input_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            let [ox, oy] = texel(size);
            let [sx, sy] = texel(source_size);
            let params = uniform(Params {
                weights: [0.0; 4],
                output_exposure: [ox, oy, 1.0, 0.0],
                texel: [sx, sy, 0.0, 0.0],
            });
            let group = (i > 0).then(|| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("starboard glow"),
                    layout: &down.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&levels[i - 1].view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: params.as_entire_binding(),
                        },
                    ],
                })
            });
            levels.push(Level {
                view,
                group,
                params,
            });
            source_size = size;
        }
        let [ox, oy] = texel(setup.output_size);
        let composite_params = uniform(Params {
            weights,
            output_exposure: [
                ox,
                oy,
                self.settings.exposure,
                if setup.output_format.is_srgb() {
                    0.0
                } else {
                    1.0
                },
            ],
            texel: [0.0; 4],
        });
        self.state = Some(Sized {
            down_first,
            down,
            composite,
            levels,
            composite_params,
            input_size: setup.input_size,
        });
        Ok(())
    }

    fn encode(&mut self, ctx: &mut PostCtx<'_>) -> Result<()> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Composite was never resized"))?;
        ensure!(
            ctx.input_size == state.input_size,
            "Composite was sized for {:?} but got {:?}",
            state.input_size,
            ctx.input_size
        );
        let device = ctx.device;
        // Glow levels. The first reads this frame's input.
        for level in &state.levels {
            let first_group;
            let (pipeline, group) = match &level.group {
                Some(group) => (&state.down, group),
                None => {
                    first_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("starboard glow first"),
                        layout: &state.down_first.get_bind_group_layout(0),
                        entries: &[
                            entry(0, wgpu::BindingResource::TextureView(ctx.input)),
                            entry(1, wgpu::BindingResource::Sampler(&self.sampler)),
                            entry(2, level.params.as_entire_binding()),
                        ],
                    });
                    (&state.down_first, &first_group)
                }
            };
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("starboard glow"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &level.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        }
        let mut entries = vec![
            entry(0, wgpu::BindingResource::TextureView(ctx.input)),
            entry(1, wgpu::BindingResource::Sampler(&self.sampler)),
            entry(2, state.composite_params.as_entire_binding()),
        ];
        for (i, level) in state.levels.iter().enumerate() {
            entries.push(entry(
                3 + i as u32,
                wgpu::BindingResource::TextureView(&level.view),
            ));
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("starboard composite"),
            layout: &state.composite.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("starboard composite"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: ctx.output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&state.composite);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }
}
