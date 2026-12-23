//! The core on wgpu's GL backend (WGL or EGL natively), with the limits the
//! WebGL2 fallback asks for. Skips with a message where the machine has no
//! GL adapter. This is the desktop driver, not a browser: it compiles the
//! translated GLSL and runs the GL-only paths, but does not enforce every
//! WebGL2 restriction.
#![cfg(not(target_arch = "wasm32"))]

use anyhow::Result;
use eframe::egui_wgpu;
use starboard_render::wgsl::{Hooks, Module, compose};
use starboard_render::{
    Capabilities, DepthConvention, DrawCtx, FrameInput, GameSlots, Output, PrepareCtx,
    RenderFeature, Renderer, Stage, ViewCamera, ViewFrame, ViewId, ViewSettings, ViewSize,
};

struct Gpu {
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    egui: egui_wgpu::Renderer,
}

impl Gpu {
    fn renderer(&self) -> Renderer {
        let caps = Capabilities::from_device(&self.adapter, &self.device);
        Renderer::with_capabilities(&self.device, &self.queue, caps)
    }
}

fn gpu() -> Option<Gpu> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::GL,
        ..Default::default()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: starboard::shell::gl_limits(adapter.limits()),
        ..Default::default()
    }))
    .ok()?;
    let egui = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Rgba8Unorm,
        egui_wgpu::RendererOptions::default(),
    );
    Some(Gpu {
        adapter,
        device,
        queue,
        egui,
    })
}

macro_rules! gpu_or_skip {
    () => {
        match gpu() {
            Some(gpu) => gpu,
            None => {
                eprintln!("skipped: no GL adapter on this machine");
                return;
            }
        }
    };
}

/// Runs `work` and panics with whatever wgpu rejected in it.
fn checked<T>(device: &wgpu::Device, work: impl FnOnce() -> T) -> T {
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = work();
    if let Some(error) = pollster::block_on(device.pop_error_scope()) {
        panic!("{error}");
    }
    value
}

fn settings(samples: u32) -> ViewSettings {
    ViewSettings {
        samples,
        size: ViewSize::lines(None),
        output_format: wgpu::TextureFormat::Rgba16Float,
        output: Output::Texture,
        ..Default::default()
    }
}

fn frame(view: ViewId, clear: [f64; 4]) -> ViewFrame {
    ViewFrame {
        view,
        camera: ViewCamera {
            view: glam::Mat4::IDENTITY,
            projection: glam::Mat4::IDENTITY,
            eye: glam::Vec3::ZERO,
        },
        clear: wgpu::Color {
            r: clear[0],
            g: clear[1],
            b: clear[2],
            a: clear[3],
        },
    }
}

const INPUT: FrameInput = FrameInput {
    time: 0.0,
    frame: 0,
};

fn draw(gpu: &mut Gpu, renderer: &mut Renderer, view: ViewId, clear: [f64; 4]) -> Result<()> {
    renderer.set_shown_size(view, [8, 8]);
    renderer.render(&INPUT, &[frame(view, clear)], &mut gpu.egui)
}

fn readback(gpu: &Gpu, texture: &wgpu::Texture) -> Vec<u8> {
    let texel = texture.format().block_copy_size(None).unwrap();
    let (w, h) = (texture.width(), texture.height());
    let row = (w * texel).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    gpu.queue.submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let mapped = buffer.slice(..).get_mapped_range();
    mapped
        .chunks_exact(row as usize)
        .flat_map(|line| line[..(w * texel) as usize].iter().copied())
        .collect()
}

fn half(bytes: [u8; 2]) -> f32 {
    let half = u16::from_le_bytes(bytes);
    let sign = if half & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((half >> 10) & 0x1f);
    let fraction = f32::from(half & 0x3ff);
    match exponent {
        0 => sign * fraction * 2f32.powi(-24),
        _ => sign * (1.0 + fraction / 1024.0) * 2f32.powi(exponent - 15),
    }
}

/// The first pixel of an Rgba16Float texture.
fn first_pixel(gpu: &Gpu, texture: &wgpu::Texture) -> [f32; 4] {
    let bytes = readback(gpu, texture);
    [0, 1, 2, 3].map(|i| half([bytes[i * 2], bytes[i * 2 + 1]]))
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 0.01
}

#[test]
fn the_fallback_device_reports_gl_capabilities() {
    let gpu = gpu_or_skip!();
    let caps = gpu.renderer().capabilities().to_owned();
    assert_eq!(caps.backend, Some(wgpu::Backend::Gl));
    assert!(!caps.compute && !caps.timestamps);
    assert_eq!(caps.max_uniform_buffers_per_shader_stage, 11);
    // From the device alone the same is found.
    assert_eq!(Capabilities::from_limits(&gpu.device), caps);
    let mut renderer = gpu.renderer();
    assert!(!renderer.set_gpu_timer(4, 1));
}

const FULLSCREEN: &str = r#"
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.25, 1.0);
}
"#;

/// Pass A writes depth 0.25 and red; pass B reads both back: the depth into
/// green, the scene copy's red into blue.
#[derive(Default)]
struct Probe {
    opaque: Option<wgpu::RenderPipeline>,
    read: Option<(wgpu::RenderPipeline, wgpu::BindGroupLayout)>,
}
impl RenderFeature for Probe {
    fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<()> {
        ctx.request_scene_copy();
        ctx.request_scene_depth();
        if self.opaque.is_some() {
            return Ok(());
        }
        let view = ctx.view;
        let device = view.device;
        let key = view.pipeline_key();
        let pipeline =
            |source: String, entry: &str, layout: Option<&wgpu::PipelineLayout>, write: bool| {
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: None,
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
                let depth = wgpu::DepthStencilState {
                    depth_compare: wgpu::CompareFunction::Always,
                    ..key.depth_stencil(write)
                };
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: None,
                    layout,
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some(entry),
                        targets: &[Some(key.color_target(None))],
                        compilation_options: Default::default(),
                    }),
                    primitive: Default::default(),
                    depth_stencil: Some(depth),
                    multisample: key.multisample(),
                    multiview: None,
                    cache: None,
                })
            };
        let opaque_source = view.compose(
            &Hooks::default(),
            &[],
            &format!(
                "{FULLSCREEN}\n@fragment fn red() -> @location(0) vec4<f32> {{ return vec4<f32>(1.0, 0.0, 0.0, 1.0); }}"
            ),
        );
        let slot_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                view.scene_depth_layout_entry(0, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[view.frame_layout, &slot_layout],
            push_constant_ranges: &[],
        });
        let read_source = view.compose(
            &Hooks::default(),
            &[],
            &format!(
                "{FULLSCREEN}{}@group(1) @binding(1) var scene: texture_2d<f32>;
@fragment fn read(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{
    let p = vec2<i32>(at.xy);
    return vec4<f32>(0.0, sb_load_scene_depth(p), textureLoad(scene, p, 0).r, 1.0);
}}",
                view.scene_depth_wgsl(1, 0)
            ),
        );
        self.opaque = Some(pipeline(opaque_source, "red", None, true));
        self.read = Some((
            pipeline(read_source, "read", Some(&layout), false),
            slot_layout,
        ));
        Ok(())
    }

    fn draw(&self, stage: Stage, pass: &mut wgpu::RenderPass<'_>, ctx: &DrawCtx<'_>) {
        match stage {
            Stage::Opaque => {
                pass.set_pipeline(self.opaque.as_ref().unwrap());
                pass.draw(0..3, 0..1);
            }
            Stage::Refract => {
                let (pipeline, layout) = self.read.as_ref().unwrap();
                let group = ctx
                    .view
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(
                                    ctx.scene_depth.unwrap(),
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(
                                    ctx.scene_copy.unwrap(),
                                ),
                            },
                        ],
                    });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(1, &group, &[]);
                pass.draw(0..3, 0..1);
            }
            _ => {}
        }
    }
}

#[test]
fn pass_b_reads_the_copied_colour_and_depth() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = gpu.renderer();
    for depth in [
        DepthConvention::Standard {
            near: 0.1,
            far: 100.0,
        },
        DepthConvention::ReverseZInfinite { near: 0.1 },
    ] {
        let view = checked(&gpu.device, || {
            renderer.create_view(
                ViewSettings {
                    depth,
                    ..settings(1)
                },
                GameSlots::default(),
                &mut gpu.egui,
            )
        })
        .unwrap();
        renderer.add_feature(view, Box::new(Probe::default()), 0);
        draw(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
        let [r, g, b, _] = first_pixel(&gpu, renderer.output(view));
        assert!(near(r, 0.0) && near(g, 0.25) && near(b, 1.0), "{r} {g} {b}");
    }
}

/// WebGL2 cannot read multisampled depth, so a view asked for four samples
/// runs with one, and pass B reads the depth pass A wrote as usual.
#[test]
fn a_view_asked_for_msaa_runs_single_sampled_and_keeps_its_depth() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = gpu.renderer();
    let view = checked(&gpu.device, || {
        renderer.create_view(
            ViewSettings {
                store_depth: true,
                ..settings(4)
            },
            GameSlots::default(),
            &mut gpu.egui,
        )
    })
    .unwrap();
    assert_eq!(renderer.settings(view).samples, 1);
    renderer
        .set_settings(view, renderer.settings(view).clone())
        .unwrap();
    renderer.add_feature(view, Box::new(Probe::default()), 0);
    let device = gpu.device.clone();
    checked(&device, || draw(&mut gpu, &mut renderer, view, [0.0; 4])).unwrap();
    let [_, g, b, _] = first_pixel(&gpu, renderer.output(view));
    assert!(near(g, 0.25) && near(b, 1.0), "{g} {b}");
}

/// A slot every stage sees, and one only compute does.
#[test]
fn compute_visibility_is_taken_off_the_game_slots() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = gpu.renderer();
    let entry = |binding, visibility| wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let slots = GameSlots {
        entries: vec![
            entry(16, wgpu::ShaderStages::all()),
            entry(17, wgpu::ShaderStages::COMPUTE),
        ],
        wgsl: "@group(0) @binding(16) var<uniform> env: vec4<f32>;\n".into(),
    };
    let identity = slots.identity();
    let view = checked(&gpu.device, || {
        renderer.create_view(settings(1), slots, &mut gpu.egui)
    })
    .unwrap();
    assert_eq!(renderer.game_slots(view).identity(), identity);
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(&[0.0f32, 0.5, 0.0, 1.0]));
    checked(&gpu.device, || {
        renderer.set_slots(
            view,
            &[16, 17].map(|binding| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }),
        )
    })
    .unwrap();
    renderer.add_feature(view, Box::new(SlotReader::default()), 0);
    draw(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
    assert!(near(first_pixel(&gpu, renderer.output(view))[1], 0.5));
}

#[derive(Default)]
struct SlotReader(Option<wgpu::RenderPipeline>);
impl RenderFeature for SlotReader {
    fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<()> {
        let view = ctx.view;
        let key = view.pipeline_key();
        let source = view.compose(
            &Hooks::default(),
            &[Module::Noise],
            &format!("{FULLSCREEN}\n@fragment fn fs() -> @location(0) vec4<f32> {{ return env; }}"),
        );
        let module = view
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let layout = view
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[view.frame_layout],
                push_constant_ranges: &[],
            });
        self.0 = Some(
            view.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: None,
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs"),
                        targets: &[Some(key.color_target(None))],
                        compilation_options: Default::default(),
                    }),
                    primitive: Default::default(),
                    depth_stencil: Some(key.depth_stencil_always()),
                    multisample: key.multisample(),
                    multiview: None,
                    cache: None,
                }),
        );
        Ok(())
    }
    fn draw(&self, stage: Stage, pass: &mut wgpu::RenderPass<'_>, _: &DrawCtx<'_>) {
        if stage == Stage::Opaque {
            pass.set_pipeline(self.0.as_ref().unwrap());
            pass.draw(0..3, 0..1);
        }
    }
}

/// Fails on a composed frame whose HDR format the device cannot render, and
/// the standard frame group compiles with every module.
#[test]
fn the_composed_library_compiles_on_the_driver() {
    let gpu = gpu_or_skip!();
    let source = compose(
        &GameSlots::default(),
        &Hooks::default(),
        &[
            Module::Noise,
            Module::Camera,
            Module::Shadow,
            Module::Transform,
        ],
        &format!(
            "{FULLSCREEN}\n@fragment fn fs() -> @location(0) vec4<f32> {{ return vec4<f32>(sb_noise2(vec2<f32>(1.0))); }}"
        ),
    );
    checked(&gpu.device, || {
        gpu.device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
    });
}

#[cfg(feature = "post")]
#[test]
fn glow_and_the_other_srgb_view_keep_the_bytes() {
    use starboard_render::post::composite::{Composite, CompositeSettings, Glow};
    let mut gpu = gpu_or_skip!();
    let mut renderer = gpu.renderer();
    let view = checked(&gpu.device, || {
        renderer.create_view(
            ViewSettings {
                output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
                output: Output::TextureAs {
                    view_format: wgpu::TextureFormat::Rgba8Unorm,
                },
                ..settings(1)
            },
            GameSlots::default(),
            &mut gpu.egui,
        )
    })
    .unwrap();
    let step = Composite::for_device(
        &gpu.device,
        CompositeSettings {
            glow: Some(Glow {
                levels: 2,
                weights: vec![0.1, 0.1],
            }),
            ..Default::default()
        },
    )
    .unwrap();
    renderer.set_post(view, vec![Box::new(step)]);
    draw(&mut gpu, &mut renderer, view, [0.2, 0.5, 0.9, 1.0]).unwrap();
    let stored = readback(&gpu, renderer.output(view));
    assert!(stored[0] > 0 && stored[2] > stored[0], "{:?}", &stored[..4]);
    let alias = renderer.output_view_as(view).unwrap();
    let seen = sample_bytes(&gpu, alias);
    for c in 0..4 {
        assert!(
            seen[c].abs_diff(stored[c]) <= 1,
            "{seen:?} {:?}",
            &stored[..4]
        );
    }
}

/// The first texel of a view as an 8-bit unorm target stores it.
#[cfg(feature = "post")]
fn sample_bytes(gpu: &Gpu, view: &wgpu::TextureView) -> Vec<u8> {
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{FULLSCREEN}
@group(0) @binding(0) var t: texture_2d<f32>;
@fragment fn fs() -> @location(0) vec4<f32> {{ return textureLoad(t, vec2<i32>(0, 0), 0); }}"
                )
                .into(),
            ),
        });
    let pipeline = gpu
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(view),
        }],
    });
    let out = target.create_view(&Default::default());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &out,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
    gpu.queue.submit([encoder.finish()]);
    readback(gpu, &target)
}

#[cfg(feature = "shadows")]
mod shadows {
    use super::*;
    use starboard_render::shadows::*;

    const DESC_BIAS: DepthBias = DepthBias {
        constant: 0,
        slope: 0.0,
        clamp: 0.0,
    };
    const RULE: RedrawRule = RedrawRule {
        eye_distance: None,
        light_angle: None,
    };

    /// Draws a triangle over one layer at depth `z`.
    fn caster(gpu: &Gpu, views: &DepthViews, z: f32) -> wgpu::RenderPipeline {
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(
                    format!(
                        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, {z}, 1.0);
}}"
                    )
                    .into(),
                ),
            });
        gpu.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: None,
                primitive: Default::default(),
                depth_stencil: Some(views.depth_stencil()),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
    }

    /// Compares the live map against 0.5: 1.0 (lit) where the stored depth
    /// is at or past it. The result is read back from an Rgba16Float pixel.
    fn lit(gpu: &Gpu, views: &DepthViews, shape: Shape, lookup: &str) -> f32 {
        let ty = match shape {
            Shape::D2 => "texture_depth_2d",
            Shape::D2Array => "texture_depth_2d_array",
            Shape::Cube => "texture_depth_cube",
        };
        let source = format!(
            "{FULLSCREEN}
@group(0) @binding(0) var map: {ty};
@group(0) @binding(1) var compare: sampler_comparison;
@fragment fn fs() -> @location(0) vec4<f32> {{ return vec4<f32>({lookup}); }}"
        );
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let group_layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[
                    DepthViews::texture_entry(0, wgpu::ShaderStages::FRAGMENT, shape),
                    comparison_sampler_entry(1, wgpu::ShaderStages::FRAGMENT),
                ],
            });
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[&group_layout],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    targets: &[Some(wgpu::TextureFormat::Rgba16Float.into())],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            });
        let sampler = comparison_sampler(&gpu.device, wgpu::FilterMode::Nearest);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(views.live_view(shape).unwrap()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out = target.create_view(&Default::default());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
        first_pixel(gpu, &target)[0]
    }

    /// Draws each layer of the cache at its own depth, copies to the live
    /// map and draws nothing over it.
    fn drawn(gpu: &Gpu, desc: DepthViewsDesc, depths: &[f32]) -> DepthViews {
        let mut views = DepthViews::new(&gpu.device, desc, RULE);
        let pipelines: Vec<_> = depths.iter().map(|&z| caster(gpu, &views, z)).collect();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        for (layer, pipeline) in pipelines.iter().enumerate() {
            views.encode_layer(&mut encoder, layer as u32, |pass| {
                pass.set_pipeline(pipeline);
                pass.draw(0..3, 0..1);
            });
        }
        views.copy_to_live(&mut encoder);
        gpu.queue.submit([encoder.finish()]);
        views.mark_drawn(CacheState {
            key: CacheKey(1),
            eye: glam::Vec3::ZERO,
            light: glam::Vec3::Y,
        });
        views
    }

    #[test]
    fn a_single_map_is_copied_and_compared() {
        let gpu = gpu_or_skip!();
        let lookup = "textureSampleCompareLevel(map, compare, vec2<f32>(0.5), 0.5)";
        for (depth, expected) in [(0.75, 1.0), (0.25, 0.0)] {
            let views = checked(&gpu.device, || {
                let desc = DepthViewsDesc {
                    live: true,
                    ..DepthViewsDesc::ortho("sun", 16, 1, DESC_BIAS)
                };
                drawn(&gpu, desc, &[depth])
            });
            assert!(views.supports(Shape::D2) && !views.supports(Shape::D2Array));
            let got = checked(&gpu.device, || lit(&gpu, &views, Shape::D2, lookup));
            assert!(near(got, expected), "{depth}: {got}");
        }
    }

    #[test]
    fn every_layer_of_an_array_is_copied_and_compared() {
        let gpu = gpu_or_skip!();
        // Six layers would look like a cube to GL without the spare one.
        for count in [3, 6] {
            let depths: Vec<f32> = (0..count)
                .map(|i| if i % 2 == 0 { 0.75 } else { 0.25 })
                .collect();
            let views = checked(&gpu.device, || {
                let desc = DepthViewsDesc {
                    live: true,
                    ..DepthViewsDesc::ortho("cascades", 16, count, DESC_BIAS)
                };
                drawn(&gpu, desc, &depths)
            });
            for (layer, depth) in depths.iter().enumerate() {
                let lookup = format!(
                    "textureSampleCompareLevel(map, compare, vec2<f32>(0.5), {layer}, 0.5)"
                );
                let got = checked(&gpu.device, || lit(&gpu, &views, Shape::D2Array, &lookup));
                let expected = if *depth > 0.5 { 1.0 } else { 0.0 };
                assert!(near(got, expected), "{count} layers, {layer}: {got}");
            }
        }
    }

    #[test]
    fn every_face_of_a_cube_is_copied_and_compared() {
        let gpu = gpu_or_skip!();
        let depths = [0.75, 0.25, 0.75, 0.25, 0.25, 0.75];
        let views = checked(&gpu.device, || {
            let desc = DepthViewsDesc {
                live: true,
                ..DepthViewsDesc::cube("point", 16, DESC_BIAS)
            };
            drawn(&gpu, desc, &depths)
        });
        assert!(views.supports(Shape::Cube) && !views.supports(Shape::D2Array));
        let directions = [
            "1.0, 0.1, 0.1",
            "-1.0, 0.1, 0.1",
            "0.1, 1.0, 0.1",
            "0.1, -1.0, 0.1",
            "0.1, 0.1, 1.0",
            "0.1, 0.1, -1.0",
        ];
        for (direction, depth) in directions.iter().zip(depths) {
            let lookup =
                format!("textureSampleCompareLevel(map, compare, vec3<f32>({direction}), 0.5)");
            let got = checked(&gpu.device, || lit(&gpu, &views, Shape::Cube, &lookup));
            let expected = if depth > 0.5 { 1.0 } else { 0.0 };
            assert!(near(got, expected), "({direction}): {got}");
        }
    }

    /// A pattern, not a flat colour, through the cube copy: face by face the
    /// live map holds the cache's texels where they were.
    #[test]
    fn the_cube_copy_keeps_each_texel_in_place() {
        let gpu = gpu_or_skip!();
        let mut views = DepthViews::new(
            &gpu.device,
            DepthViewsDesc {
                live: true,
                ..DepthViewsDesc::cube("point", 4, DESC_BIAS)
            },
            RULE,
        );
        // Depth varies across the face: left to right and top to bottom.
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(
                    "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return vec4<f32>(p, 0.5 + p.x * 0.2 + p.y * 0.1, 1.0);
}"
                    .into(),
                ),
            });
        let pipeline = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: None,
                primitive: Default::default(),
                depth_stencil: Some(views.depth_stencil()),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        for face in 0..6 {
            views.encode_layer(&mut encoder, face, |pass| {
                pass.set_pipeline(&pipeline);
                pass.draw(0..3, 0..1);
            });
        }
        gpu.queue.submit([encoder.finish()]);
        views.mark_drawn(CacheState {
            key: CacheKey(1),
            eye: glam::Vec3::ZERO,
            light: glam::Vec3::Y,
        });
        let cache: Vec<f32> = faces(&gpu, &views, false);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        views.copy_to_live(&mut encoder);
        gpu.queue.submit([encoder.finish()]);
        let live: Vec<f32> = faces(&gpu, &views, true);
        assert_eq!(cache.len(), live.len());
        assert!(cache.iter().any(|&d| d < 0.45) && cache.iter().any(|&d| d > 0.55));
        for (i, (a, b)) in cache.iter().zip(&live).enumerate() {
            assert!((a - b).abs() < 1e-4, "texel {i}: {a} became {b}");
        }
    }

    /// One comparison against several values for every face and a grid of
    /// directions, which pins each texel's depth.
    fn faces(gpu: &Gpu, views: &DepthViews, live: bool) -> Vec<f32> {
        let view = if live {
            views.live_view(Shape::Cube).unwrap()
        } else {
            views.view(Shape::Cube)
        };
        let source = format!(
            "{FULLSCREEN}
@group(0) @binding(0) var map: texture_cube<f32>;
@group(0) @binding(1) var nearest: sampler;
@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{
    // 24 columns: face = x / 4, texel column = x % 4; 4 rows.
    let face = u32(at.x) / 4u;
    let st = (vec2<f32>(f32(u32(at.x) % 4u), floor(at.y)) + 0.5) / 4.0 * 2.0 - 1.0;
    var d = vec3<f32>(1.0, -st.y, -st.x);
    switch face {{
        case 1u: {{ d = vec3<f32>(-1.0, -st.y, st.x); }}
        case 2u: {{ d = vec3<f32>(st.x, 1.0, st.y); }}
        case 3u: {{ d = vec3<f32>(st.x, -1.0, -st.y); }}
        case 4u: {{ d = vec3<f32>(st.x, -st.y, 1.0); }}
        case 5u: {{ d = vec3<f32>(-st.x, -st.y, -1.0); }}
        default: {{}}
    }}
    return vec4<f32>(textureSampleLevel(map, nearest, d, 0.0).x);
}}"
        );
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let group_layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::Cube,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                        count: None,
                    },
                ],
            });
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[&group_layout],
                push_constant_ranges: &[],
            });
        let pipeline = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    targets: &[Some(wgpu::TextureFormat::Rgba16Float.into())],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            });
        let sampler = plain_sampler(&gpu.device);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 24,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out = target.create_view(&Default::default());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
        readback(gpu, &target)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|p| half([p[0], p[1]]))
            .collect()
    }
}
