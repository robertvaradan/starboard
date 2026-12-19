//! Headless GPU tests of the render core. Each test skips with a message
//! when the machine has no adapter, so CI without a GPU stays green.
#![cfg(not(target_arch = "wasm32"))]

use anyhow::Result;
use eframe::egui_wgpu;
use starboard_render::pipeline::PipelineCache;
use starboard_render::wgsl::{Hooks, Module, compose};
use starboard_render::{
    DepthConvention, DrawCtx, FrameInput, GameSlots, Output, PrepareCtx, RenderFeature, Renderer,
    Stage, ViewCamera, ViewFrame, ViewId, ViewSettings, ViewSize,
};
use std::sync::{Arc, Mutex};

struct Gpu {
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    egui: egui_wgpu::Renderer,
}

fn gpu() -> Option<Gpu> {
    gpu_with(wgpu::Features::empty())
}

/// A device with these features, or None where the machine lacks them.
fn gpu_with(features: wgpu::Features) -> Option<Gpu> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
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
                eprintln!("skipped: no GPU adapter on this machine");
                return;
            }
        }
    };
}

fn half_to_f32(half: u16) -> f32 {
    let sign = if half & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((half >> 10) & 0x1f);
    let fraction = f32::from(half & 0x3ff);
    match exponent {
        0 => sign * fraction * 2f32.powi(-24),
        _ => sign * (1.0 + fraction / 1024.0) * 2f32.powi(exponent - 15),
    }
}

/// The texture's bytes as stored, rows tightly packed.
fn read_raw(gpu: &Gpu, texture: &wgpu::Texture) -> Vec<u8> {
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

/// Every pixel of an Rgba16Float texture as floats.
fn read_f16(gpu: &Gpu, texture: &wgpu::Texture) -> Vec<[f32; 4]> {
    assert_eq!(texture.format(), wgpu::TextureFormat::Rgba16Float);
    read_raw(gpu, texture)
        .as_chunks::<8>()
        .0
        .iter()
        .map(|p| {
            let c = |i: usize| half_to_f32(u16::from_le_bytes([p[i * 2], p[i * 2 + 1]]));
            [c(0), c(1), c(2), c(3)]
        })
        .collect()
}

fn hdr_settings(samples: u32) -> ViewSettings {
    ViewSettings {
        samples,
        output_format: wgpu::TextureFormat::Rgba16Float,
        output: Output::Texture,
        ..Default::default()
    }
}

fn identity_camera() -> ViewCamera {
    ViewCamera {
        view: glam::Mat4::IDENTITY,
        projection: glam::Mat4::IDENTITY,
        eye: glam::Vec3::ZERO,
    }
}

fn frame(view: ViewId, clear: [f64; 4]) -> ViewFrame {
    ViewFrame {
        view,
        camera: identity_camera(),
        clear: wgpu::Color {
            r: clear[0],
            g: clear[1],
            b: clear[2],
            a: clear[3],
        },
    }
}

fn input(frame: u64) -> FrameInput {
    FrameInput { time: 0.0, frame }
}

const VERTEX: &str = r#"
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
"#;

/// Draws one triangle over the view at a stage, with `expr` as the colour.
struct Fullscreen {
    stage: Stage,
    expr: String,
    /// Declarations before the shader (extra groups).
    decls: String,
    slots: GameSlots,
    hooks: Hooks,
    /// Group 1 holds the scene copy, read with `textureLoad`.
    reads_copy: bool,
    wants_copy: bool,
    made: Arc<Mutex<u32>>,
    cache: PipelineCache<wgpu::RenderPipeline>,
}
impl Fullscreen {
    fn new(stage: Stage, expr: &str) -> Self {
        Self {
            stage,
            expr: expr.into(),
            decls: String::new(),
            slots: GameSlots::default(),
            hooks: Hooks::default(),
            reads_copy: false,
            wants_copy: false,
            made: Arc::default(),
            cache: PipelineCache::new(),
        }
    }
}
impl RenderFeature for Fullscreen {
    fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<()> {
        if self.wants_copy {
            ctx.request_scene_copy();
        }
        let device = ctx.view.device;
        let frame_layout = ctx.view.frame_layout;
        self.cache.get_or_insert_with(&ctx.view, |key| {
            *self.made.lock().unwrap() += 1;
            let source = format!(
                "{}{VERTEX}\n@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{ return {}; }}",
                self.decls, self.expr
            );
            let wgsl = compose(
                &self.slots,
                &self.hooks,
                &[Module::Camera, Module::Noise],
                &source,
            );
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("test"),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let copy_layout = self.reads_copy.then(|| {
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    }],
                })
            });
            let mut layouts = vec![frame_layout];
            layouts.extend(copy_layout.as_ref());
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &layouts,
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("test"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(key.color_target(None))],
                }),
                primitive: Default::default(),
                depth_stencil: Some(key.depth_stencil_always()),
                multisample: key.multisample(),
                multiview: None,
                cache: None,
            })
        });
        Ok(())
    }
    fn draw(&self, stage: Stage, pass: &mut wgpu::RenderPass<'_>, ctx: &DrawCtx<'_>) {
        if stage != self.stage {
            return;
        }
        pass.set_pipeline(self.cache.get(&ctx.view).expect("prepared"));
        if self.reads_copy {
            let layout = self.cache.get(&ctx.view).unwrap().get_bind_group_layout(1);
            let group = ctx
                .view
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(
                            ctx.scene_copy.expect("pass B has the copy"),
                        ),
                    }],
                });
            pass.set_bind_group(1, &group, &[]);
        }
        pass.draw(0..3, 0..1);
    }
}

fn render_one(gpu: &mut Gpu, renderer: &mut Renderer, view: ViewId, clear: [f64; 4]) -> Result<()> {
    renderer.render(&input(1), &[frame(view, clear)], &mut gpu.egui)
}

fn centre(gpu: &Gpu, renderer: &Renderer, view: ViewId) -> [f32; 4] {
    let pixels = read_f16(gpu, renderer.output(view));
    let [w, h] = renderer.output_size(view);
    pixels[(h / 2 * w + w / 2) as usize]
}

#[test]
fn no_post_steps_leave_the_picture_unchanged() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let view = renderer
        .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
        .unwrap();
    renderer.set_shown_size(view, [8, 6]);
    // A value above 1 passes untouched: nothing tone-maps or converts.
    render_one(&mut gpu, &mut renderer, view, [0.25, 0.5, 2.0, 1.0]).unwrap();
    let pixels = read_f16(&gpu, renderer.output(view));
    assert_eq!(pixels.len(), 8 * 6);
    assert!(pixels.iter().all(|p| *p == [0.25, 0.5, 2.0, 1.0]));
    // A feature that draws nothing changes nothing either.
    struct Nothing;
    impl RenderFeature for Nothing {}
    renderer.add_feature(view, Box::new(Nothing), 0);
    render_one(&mut gpu, &mut renderer, view, [0.25, 0.5, 2.0, 1.0]).unwrap();
    let pixels = read_f16(&gpu, renderer.output(view));
    assert!(pixels.iter().all(|p| *p == [0.25, 0.5, 2.0, 1.0]));
}

#[test]
fn an_empty_chain_will_not_convert_or_resize() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let converting = ViewSettings {
        output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
        ..hdr_settings(1)
    };
    let view = renderer
        .create_view(converting, GameSlots::default(), &mut gpu.egui)
        .unwrap();
    renderer.set_shown_size(view, [8, 8]);
    let error = render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap_err();
    assert!(
        error.to_string().contains("converts and resizes nothing"),
        "{error}"
    );
    // Scaled targets cannot be copied to the output either.
    let scaled = ViewSettings {
        size: ViewSize {
            scale: 0.5,
            max_lines: None,
            max: [u32::MAX; 2],
        },
        ..hdr_settings(1)
    };
    let view = renderer
        .create_view(scaled, GameSlots::default(), &mut gpu.egui)
        .unwrap();
    renderer.set_shown_size(view, [8, 8]);
    assert!(render_one(&mut gpu, &mut renderer, view, [0.0; 4]).is_err());
}

#[test]
fn group_zero_holds_the_frame_and_swappable_game_slots() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let slots = GameSlots {
        entries: vec![wgpu::BindGroupLayoutEntry {
            binding: 16,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
        wgsl: "struct Env { v: vec4<f32> };\n@group(0) @binding(16) var<uniform> env: Env;\n"
            .into(),
    };
    let view = renderer
        .create_view(hdr_settings(1), slots.clone(), &mut gpu.egui)
        .unwrap();
    renderer.set_shown_size(view, [4, 4]);
    let mut feature = Fullscreen::new(
        Stage::Opaque,
        "vec4<f32>(env.v.x, sb_frame.eye_time.x, sb_frame.depth.z, f32(sb_frame.frame.x))",
    );
    feature.slots = slots;
    let made = feature.made.clone();
    renderer.add_feature(view, Box::new(feature), 0);
    // Slots declared but not given: refuses to render.
    assert!(render_one(&mut gpu, &mut renderer, view, [0.0; 4]).is_err());
    let buffer = |value: f32| {
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(&[value, 0.0, 0.0, 0.0]));
        buffer
    };
    let (a, b) = (buffer(0.5), buffer(0.25));
    // Wrong bindings are refused.
    assert!(renderer.set_slots(view, &[]).is_err());
    renderer
        .set_slots(
            view,
            &[wgpu::BindGroupEntry {
                binding: 16,
                resource: a.as_entire_binding(),
            }],
        )
        .unwrap();
    let mut camera = identity_camera();
    camera.eye = glam::Vec3::new(1.0, 0.0, 0.0);
    let frame = ViewFrame {
        camera,
        ..frame(view, [0.0; 4])
    };
    renderer.render(&input(7), &[frame], &mut gpu.egui).unwrap();
    assert_eq!(centre(&gpu, &renderer, view), [0.5, 1.0, 1.0, 7.0]);
    // Another resource in the same slot: no rebuild, the shader sees it.
    renderer
        .set_slots(
            view,
            &[wgpu::BindGroupEntry {
                binding: 16,
                resource: b.as_entire_binding(),
            }],
        )
        .unwrap();
    renderer.render(&input(8), &[frame], &mut gpu.egui).unwrap();
    assert_eq!(centre(&gpu, &renderer, view), [0.25, 1.0, 1.0, 8.0]);
    assert_eq!(*made.lock().unwrap(), 1, "the pipeline was kept");
}

#[test]
fn stages_run_in_order_and_the_scene_copy_splits_the_pass() {
    struct Log(Arc<Mutex<Vec<String>>>, bool);
    impl RenderFeature for Log {
        fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<()> {
            self.0.lock().unwrap().push("prepare".into());
            if self.1 {
                ctx.request_scene_copy();
            }
            Ok(())
        }
        fn encode(&mut self, stage: Stage, _: &mut starboard_render::EncodeCtx<'_>) -> Result<()> {
            self.0.lock().unwrap().push(format!("encode {stage:?}"));
            Ok(())
        }
        fn draw(&self, stage: Stage, _: &mut wgpu::RenderPass<'_>, ctx: &DrawCtx<'_>) {
            self.0
                .lock()
                .unwrap()
                .push(format!("draw {stage:?} copy={}", ctx.scene_copy.is_some()));
        }
        fn resize(&mut self, ctx: &starboard_render::ViewCtx<'_>) -> Result<()> {
            self.0
                .lock()
                .unwrap()
                .push(format!("resize {:?}", ctx.size));
            Ok(())
        }
    }
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let view = renderer
        .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
        .unwrap();
    renderer.set_shown_size(view, [4, 4]);
    let log = Arc::new(Mutex::new(Vec::new()));
    let id = renderer.add_feature(view, Box::new(Log(log.clone(), false)), 0);
    render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
    let plain = std::mem::take(&mut *log.lock().unwrap());
    assert_eq!(
        plain,
        [
            "resize [4, 4]",
            "prepare",
            "encode Shadow",
            "encode Compute",
            "draw Background copy=false",
            "draw Opaque copy=false",
            "draw Sky copy=false",
            "draw Transparent copy=false",
            "encode Resolved",
        ]
    );
    // The same feature, asking for a copy this time.
    renderer.feature_mut::<Log>(id).unwrap().1 = true;
    render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
    let split = std::mem::take(&mut *log.lock().unwrap());
    assert_eq!(
        split,
        [
            "prepare",
            "encode Shadow",
            "encode Compute",
            "draw Background copy=false",
            "draw Opaque copy=false",
            "draw Sky copy=false",
            "draw Refract copy=true",
            "draw Transparent copy=true",
            "encode Resolved",
        ]
    );
    // Higher priority numbers run later within a stage.
    let other = Arc::new(Mutex::new(Vec::new()));
    renderer.add_feature(view, Box::new(Log(other.clone(), false)), -1);
    render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
    assert!(
        other
            .lock()
            .unwrap()
            .iter()
            .any(|line| line == "draw Opaque copy=false")
    );
    // A resize remakes targets and tells the features.
    log.lock().unwrap().clear();
    renderer.set_shown_size(view, [6, 2]);
    render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
    assert_eq!(log.lock().unwrap()[0], "resize [6, 2]");
}

#[test]
fn pass_b_sees_pass_a_with_and_without_samples() {
    let mut gpu = gpu_or_skip!();
    let supported = starboard_render::view::supported_samples(
        &gpu.adapter,
        &gpu.device,
        &[
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Depth32Float,
        ],
    );
    assert_eq!(supported[0], 1);
    for samples in [1, 4].into_iter().filter(|s| supported.contains(s)) {
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
        let view = renderer
            .create_view(hdr_settings(samples), GameSlots::default(), &mut gpu.egui)
            .unwrap();
        renderer.set_shown_size(view, [4, 4]);
        renderer.add_feature(
            view,
            Box::new(Fullscreen::new(
                Stage::Opaque,
                "vec4<f32>(0.5, 0.25, 0.0, 1.0)",
            )),
            0,
        );
        let mut refract = Fullscreen::new(
            Stage::Refract,
            "textureLoad(scene, vec2<i32>(at.xy), 0) * 2.0",
        );
        refract.decls = "@group(1) @binding(0) var scene: texture_2d<f32>;\n".into();
        refract.reads_copy = true;
        refract.wants_copy = true;
        renderer.add_feature(view, Box::new(refract), 1);
        render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
        assert_eq!(
            centre(&gpu, &renderer, view),
            [1.0, 0.5, 0.0, 2.0],
            "{samples} samples"
        );
    }
}

#[test]
fn views_with_different_settings_render_together() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let main = renderer
        .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
        .unwrap();
    let feed = renderer
        .create_view(
            ViewSettings {
                depth: DepthConvention::ReverseZInfinite { near: 0.1 },
                ..hdr_settings(1)
            },
            GameSlots::default(),
            &mut gpu.egui,
        )
        .unwrap();
    renderer.set_shown_size(main, [64, 36]);
    renderer.set_shown_size(feed, [32, 24]);
    // The feed's depth direction reaches its shader; the main view's too.
    for view in [main, feed] {
        renderer.add_feature(
            view,
            Box::new(Fullscreen::new(
                Stage::Opaque,
                "vec4<f32>(sb_frame.depth.z, sb_frame.viewport.xy, 1.0)",
            )),
            0,
        );
    }
    renderer
        .render(
            &input(1),
            &[frame(main, [0.0; 4]), frame(feed, [0.0; 4])],
            &mut gpu.egui,
        )
        .unwrap();
    assert_eq!(centre(&gpu, &renderer, main), [1.0, 64.0, 36.0, 1.0]);
    assert_eq!(centre(&gpu, &renderer, feed), [0.0, 32.0, 24.0, 1.0]);
    assert_eq!(renderer.size(feed), [32, 24]);
    // A line cap shrinks the targets, not the shown picture.
    let capped = renderer
        .create_view(
            ViewSettings {
                size: ViewSize {
                    scale: 1.0,
                    max_lines: Some(720),
                    max: [u32::MAX; 2],
                },
                ..hdr_settings(1)
            },
            GameSlots::default(),
            &mut gpu.egui,
        )
        .unwrap();
    renderer.set_shown_size(capped, [1920, 1080]);
    assert_eq!(renderer.size(capped), [1280, 720]);
    assert_eq!(renderer.output_size(capped), [1920, 1080]);
    // Egui views get a texture id, texture views don't.
    assert!(renderer.texture_id(main).is_none());
    let shown = renderer
        .create_view(
            ViewSettings {
                output_format: wgpu::TextureFormat::Rgba16Float,
                ..Default::default()
            },
            GameSlots::default(),
            &mut gpu.egui,
        )
        .unwrap();
    assert!(renderer.texture_id(shown).is_some());
    renderer.remove_view(shown, &mut gpu.egui);
}

#[cfg(feature = "fog")]
mod fog {
    use super::*;
    use glam::Vec3;
    use starboard_render::fog::StandardFog;
    use starboard_render::wgsl::HookSource;

    fn fogged(kind: &str, hook: Option<HookSource>, fog: Option<StandardFog>) -> [f32; 4] {
        let mut gpu = gpu_or_skip_value();
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
        let view = renderer
            .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
            .unwrap();
        renderer.set_shown_size(view, [4, 4]);
        let mut feature = Fullscreen::new(
            Stage::Opaque,
            &format!(
                "vec4<f32>(sb_fog(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, -10.0), {kind}), 1.0)"
            ),
        );
        feature.hooks = Hooks {
            fog: hook,
            ..Default::default()
        };
        renderer.add_feature(view, Box::new(feature), 0);
        if let Some(fog) = fog {
            renderer.set_fog(view, &fog);
        }
        render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
        centre(&gpu, &renderer, view)
    }

    fn gpu_or_skip_value() -> Gpu {
        gpu().expect("no GPU adapter")
    }

    #[test]
    fn default_fog_is_a_no_op_and_standard_fog_is_opt_in() {
        if gpu().is_none() {
            eprintln!("skipped: no GPU adapter on this machine");
            return;
        }
        let blue = Vec3::new(0.0, 0.0, 1.0);
        // The default hook returns the colour unchanged, whatever is set.
        assert_eq!(
            fogged(
                "SB_SURFACE",
                None,
                Some(StandardFog::linear(blue, 0.0, 20.0))
            ),
            [1.0, 0.0, 0.0, 1.0]
        );
        // Standard fog on: distance 10 of 0..20 is half way.
        let on = Some(HookSource::Standard);
        let fog = StandardFog::linear(blue, 0.0, 20.0)
            .with_kind(starboard_render::wgsl::SB_PARTICLE, 0.0);
        assert_eq!(
            fogged("SB_SURFACE", on.clone(), Some(fog)),
            [0.5, 0.0, 0.5, 1.0]
        );
        // Kinds are per-kind strengths: this one is never fogged, and a
        // game kind past the table is fogged fully.
        assert_eq!(
            fogged("SB_PARTICLE", on.clone(), Some(fog)),
            [1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(fogged("40u", on.clone(), Some(fog)), [0.5, 0.0, 0.5, 1.0]);
        // Before any set_fog the standard hook fogs nothing.
        assert_eq!(fogged("SB_SURFACE", on, None), [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn a_game_supplied_scale_shapes_the_standard_fog_per_fragment() {
        if gpu().is_none() {
            eprintln!("skipped: no GPU adapter on this machine");
            return;
        }
        let blue = Vec3::new(0.0, 0.0, 1.0);
        let fog = StandardFog::linear(blue, 0.0, 20.0);
        // Half of the half-way fog (0.5 * 0.5), and none for kind 40.
        let scaled = Some(HookSource::StandardScaled(
            "fn sb_fog_scale(world: vec3<f32>, kind: u32) -> f32 {\n\
             if (kind == 40u) { return 0.0; }\n\
             return 0.5;\n}\n"
                .into(),
        ));
        assert_eq!(
            fogged("SB_SURFACE", scaled.clone(), Some(fog)),
            [0.75, 0.0, 0.25, 1.0]
        );
        assert_eq!(
            fogged("40u", scaled.clone(), Some(fog)),
            [1.0, 0.0, 0.0, 1.0]
        );
        // A scale of one is the plain standard fog.
        let one = Some(HookSource::StandardScaled(
            "fn sb_fog_scale(world: vec3<f32>, kind: u32) -> f32 { return 1.0; }".into(),
        ));
        assert_eq!(
            fogged("SB_SURFACE", one, Some(fog)),
            fogged("SB_SURFACE", Some(HookSource::Standard), Some(fog))
        );
        // The per-kind table still applies, then the scale on top.
        let fog = fog.with_kind(starboard_render::wgsl::SB_PARTICLE, 0.5);
        assert_eq!(
            fogged("SB_PARTICLE", scaled, Some(fog)),
            [0.875, 0.0, 0.125, 1.0]
        );
    }
}

mod post_chain {
    use super::*;
    use starboard_render::post::{PostCtx, PostSetup, PostStep};

    /// Samples its input (or, in place, adds a constant onto it).
    struct Blit {
        factor: f32,
        /// Output texels per input texel, each way.
        scale: i32,
        out: Option<wgpu::TextureFormat>,
        in_place: bool,
        pipeline: Option<wgpu::RenderPipeline>,
        log: Arc<Mutex<Vec<String>>>,
    }
    impl Blit {
        fn new(factor: f32, scale: i32, log: &Arc<Mutex<Vec<String>>>) -> Self {
            Self {
                factor,
                scale,
                out: None,
                in_place: false,
                pipeline: None,
                log: log.clone(),
            }
        }
    }
    impl PostStep for Blit {
        fn output_format(&self, setup: &PostSetup<'_>) -> wgpu::TextureFormat {
            self.out.unwrap_or(setup.output_format)
        }
        fn in_place(&self) -> bool {
            self.in_place
        }
        fn resize(&mut self, setup: &PostSetup<'_>) -> Result<()> {
            self.log.lock().unwrap().push(format!(
                "resize {:?}{:?} -> {:?}{:?}",
                setup.input_format, setup.input_size, setup.output_format, setup.output_size
            ));
            let body = if self.in_place {
                "return vec4<f32>(0.25, 0.0, 0.0, 0.0);".to_string()
            } else {
                format!(
                    "return textureLoad(src, vec2<i32>(at.xy) / {}, 0) * {:?};",
                    self.scale, self.factor
                )
            };
            let source = format!(
                "@group(0) @binding(0) var src: texture_2d<f32>;{VERTEX}\n\
                 @fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{ {body} }}"
            );
            let module = setup
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("blit"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
            self.pipeline = Some(setup.device.create_render_pipeline(
                &wgpu::RenderPipelineDescriptor {
                    label: Some("blit"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: setup.output_format,
                            blend: self.in_place.then_some(wgpu::BlendState {
                                color: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::One,
                                    dst_factor: wgpu::BlendFactor::One,
                                    operation: wgpu::BlendOperation::Add,
                                },
                                alpha: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::One,
                                    dst_factor: wgpu::BlendFactor::One,
                                    operation: wgpu::BlendOperation::Add,
                                },
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview: None,
                    cache: None,
                },
            ));
            Ok(())
        }
        fn encode(&mut self, ctx: &mut PostCtx<'_>) -> Result<()> {
            self.log.lock().unwrap().push(format!(
                "encode in {:?} out {:?}{:?} frame {}",
                ctx.input_size, ctx.output_format, ctx.output_size, ctx.frame
            ));
            let pipeline = self.pipeline.as_ref().unwrap();
            let group = (!self.in_place).then(|| {
                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(ctx.input),
                    }],
                })
            });
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: ctx.output,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if self.in_place {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipeline);
            if let Some(group) = &group {
                pass.set_bind_group(0, group, &[]);
            }
            pass.draw(0..3, 0..1);
            Ok(())
        }
    }

    #[test]
    fn steps_chain_resize_and_upscale_into_the_output() {
        let mut gpu = gpu_or_skip!();
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
        let view = renderer
            .create_view(
                ViewSettings {
                    size: ViewSize::scaled(0.5, [u32::MAX; 2]),
                    output_format: wgpu::TextureFormat::Rgba8Unorm,
                    output: Output::Texture,
                    ..Default::default()
                },
                GameSlots::default(),
                &mut gpu.egui,
            )
            .unwrap();
        renderer.set_shown_size(view, [8, 8]);
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut double = Blit::new(2.0, 1, &log);
        double.out = Some(wgpu::TextureFormat::Rgba16Float);
        let upscale = Blit::new(1.0, 2, &log);
        renderer.set_post(view, vec![Box::new(double), Box::new(upscale)]);
        renderer
            .render(
                &input(5),
                &[frame(view, [0.125, 0.1875, 0.5, 1.0])],
                &mut gpu.egui,
            )
            .unwrap();
        let bytes = read_raw(&gpu, renderer.output(view));
        assert_eq!(bytes.len(), 8 * 8 * 4);
        for px in bytes.as_chunks::<4>().0 {
            for (got, want) in px.iter().zip([64u8, 96, 255, 255]) {
                assert!(got.abs_diff(want) <= 1, "{px:?}");
            }
        }
        assert_eq!(
            *log.lock().unwrap(),
            [
                "resize Rgba16Float[4, 4] -> Rgba16Float[4, 4]",
                "resize Rgba16Float[4, 4] -> Rgba8Unorm[8, 8]",
                "encode in [4, 4] out Rgba16Float[4, 4] frame 5",
                "encode in [4, 4] out Rgba8Unorm[8, 8] frame 5",
            ]
        );
    }

    /// Builds everything, bind group included, in `resize` from
    /// `setup.input`, and at encode never looks at `ctx.input`. In place, it
    /// draws onto the view it was given at setup instead of `ctx.output`.
    struct Early {
        factor: f32,
        in_place: bool,
        pipeline: Option<wgpu::RenderPipeline>,
        group: Option<wgpu::BindGroup>,
        target: Option<wgpu::TextureView>,
        resizes: Arc<Mutex<u32>>,
    }
    impl Early {
        fn new(factor: f32, in_place: bool, resizes: &Arc<Mutex<u32>>) -> Self {
            Self {
                factor,
                in_place,
                pipeline: None,
                group: None,
                target: None,
                resizes: resizes.clone(),
            }
        }
    }
    impl PostStep for Early {
        fn in_place(&self) -> bool {
            self.in_place
        }
        fn resize(&mut self, setup: &PostSetup<'_>) -> Result<()> {
            *self.resizes.lock().unwrap() += 1;
            let body = if self.in_place {
                "return vec4<f32>(0.25, 0.0, 0.0, 0.0);".to_string()
            } else {
                format!(
                    "return textureLoad(src, vec2<i32>(at.xy), 0) * {:?};",
                    self.factor
                )
            };
            let source = format!(
                "@group(0) @binding(0) var src: texture_2d<f32>;{VERTEX}\n\
                 @fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{ {body} }}"
            );
            let module = setup
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("early"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
            let add = wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            };
            let pipeline = setup
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("early"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: setup.output_format,
                            blend: self.in_place.then_some(wgpu::BlendState {
                                color: add,
                                alpha: add,
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview: None,
                    cache: None,
                });
            // The point: the input view is at hand now.
            self.group = (!self.in_place).then(|| {
                setup.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(setup.input),
                    }],
                })
            });
            self.target = self.in_place.then(|| setup.input.clone());
            self.pipeline = Some(pipeline);
            Ok(())
        }
        fn encode(&mut self, ctx: &mut PostCtx<'_>) -> Result<()> {
            let view = self.target.as_ref().unwrap_or(ctx.output);
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("early"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if self.in_place {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(self.pipeline.as_ref().unwrap());
            if let Some(group) = &self.group {
                pass.set_bind_group(0, group, &[]);
            }
            pass.draw(0..3, 0..1);
            Ok(())
        }
    }

    #[test]
    fn steps_may_build_bind_groups_on_the_input_given_at_setup() {
        let mut gpu = gpu_or_skip!();
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
        let view = renderer
            .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
            .unwrap();
        renderer.set_shown_size(view, [4, 4]);
        let resizes = Arc::new(Mutex::new(0));
        let step = |factor: f32, in_place: bool| -> Box<dyn PostStep> {
            Box::new(Early::new(factor, in_place, &resizes))
        };
        let clear = [0.25, 0.0, 0.0, 1.0];
        // One step.
        renderer.set_post(view, vec![step(2.0, false)]);
        render_one(&mut gpu, &mut renderer, view, clear).unwrap();
        assert_eq!(centre(&gpu, &renderer, view), [0.5, 0.0, 0.0, 2.0]);
        // Two steps: the second's input is the first's target.
        renderer.set_post(view, vec![step(2.0, false), step(2.0, false)]);
        render_one(&mut gpu, &mut renderer, view, clear).unwrap();
        assert_eq!(centre(&gpu, &renderer, view), [1.0, 0.0, 0.0, 4.0]);
        // An in-place step alone, drawing on the view it was given at setup.
        renderer.set_post(view, vec![step(1.0, true)]);
        render_one(&mut gpu, &mut renderer, view, clear).unwrap();
        assert_eq!(centre(&gpu, &renderer, view), [0.5, 0.0, 0.0, 1.0]);
        // In place, then one reading what it left; then one reading that,
        // in place again.
        renderer.set_post(
            view,
            vec![step(1.0, true), step(2.0, false), step(1.0, true)],
        );
        render_one(&mut gpu, &mut renderer, view, clear).unwrap();
        // 0.25 +0.25 = 0.5, doubled to 1.0, +0.25 = 1.25 (alpha 1, 2, 2).
        assert_eq!(centre(&gpu, &renderer, view), [1.25, 0.0, 0.0, 2.0]);
        // New targets mean fresh setups: still right after a resize, with
        // every step told again.
        let before = *resizes.lock().unwrap();
        renderer.set_shown_size(view, [6, 6]);
        render_one(&mut gpu, &mut renderer, view, clear).unwrap();
        assert_eq!(*resizes.lock().unwrap(), before + 3);
        assert_eq!(centre(&gpu, &renderer, view), [1.25, 0.0, 0.0, 2.0]);
        // And no resize without a reason.
        render_one(&mut gpu, &mut renderer, view, clear).unwrap();
        assert_eq!(*resizes.lock().unwrap(), before + 3);
    }

    #[test]
    fn an_in_place_step_draws_onto_the_picture() {
        let mut gpu = gpu_or_skip!();
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
        let view = renderer
            .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
            .unwrap();
        renderer.set_shown_size(view, [4, 4]);
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut add = Blit::new(1.0, 1, &log);
        add.in_place = true;
        renderer.set_post(view, vec![Box::new(add)]);
        render_one(&mut gpu, &mut renderer, view, [0.5, 0.0, 0.0, 1.0]).unwrap();
        // The in-place step's result is what reaches the output.
        assert_eq!(centre(&gpu, &renderer, view), [0.75, 0.0, 0.0, 1.0]);
        // And an empty chain is the picture itself again.
        renderer.set_post(view, Vec::new());
        render_one(&mut gpu, &mut renderer, view, [0.5, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(centre(&gpu, &renderer, view), [0.5, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn a_last_step_writing_the_wrong_format_is_refused() {
        let mut gpu = gpu_or_skip!();
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
        let view = renderer
            .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
            .unwrap();
        renderer.set_shown_size(view, [4, 4]);
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut step = Blit::new(1.0, 1, &log);
        step.out = Some(wgpu::TextureFormat::Rgba8Unorm);
        renderer.set_post(view, vec![Box::new(step)]);
        let error = render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap_err();
        assert!(error.to_string().contains("last post step"), "{error}");
    }
}

#[cfg(feature = "post")]
mod composite {
    use super::*;
    use starboard_render::post::composite::{Composite, CompositeSettings, Glow};

    fn aces(x: f32) -> f32 {
        ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
    }
    fn srgb(c: f32) -> f32 {
        if c <= 0.0031308 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    }

    /// The centre texel (RGBA bytes) of a 16x16 view run through Composite.
    fn run(
        scene: [f64; 4],
        output_format: wgpu::TextureFormat,
        settings: CompositeSettings,
    ) -> Option<[u8; 4]> {
        let mut gpu = gpu()?;
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
        let view = renderer
            .create_view(
                ViewSettings {
                    output_format,
                    output: Output::Texture,
                    ..Default::default()
                },
                GameSlots::default(),
                &mut gpu.egui,
            )
            .unwrap();
        renderer.set_shown_size(view, [16, 16]);
        let step = Composite::for_device(&gpu.device, settings).unwrap();
        renderer.set_post(view, vec![Box::new(step)]);
        renderer
            .render(&input(1), &[frame(view, scene)], &mut gpu.egui)
            .unwrap();
        let bytes = read_raw(&gpu, renderer.output(view));
        let at = (8 * 16 + 8) * 4;
        Some(bytes[at..at + 4].try_into().unwrap())
    }

    fn near(got: [u8; 4], want: [f32; 3]) {
        for (g, w) in got.iter().zip(want) {
            let w = (w * 255.0).round() as i32;
            assert!((i32::from(*g) - w).abs() <= 2, "{got:?} vs {want:?}");
        }
        assert_eq!(got[3], 255);
    }

    #[test]
    fn filmic_curve_in_srgb_hardware_and_in_a_plain_format() {
        let want = [0.5, 0.25, 2.0].map(|x| srgb(aces(x)));
        let scene = [0.5, 0.25, 2.0, 1.0];
        for format in [
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Rgba8Unorm,
        ] {
            let Some(got) = run(scene, format, CompositeSettings::default()) else {
                eprintln!("skipped: no GPU adapter on this machine");
                return;
            };
            near(got, want);
        }
        // Exposure scales before the curve.
        let got = run(
            [0.25, 0.25, 0.25, 1.0],
            wgpu::TextureFormat::Rgba8Unorm,
            CompositeSettings {
                exposure: 2.0,
                ..Default::default()
            },
        )
        .unwrap();
        near(got, [srgb(aces(0.5)); 3]);
    }

    #[test]
    fn the_grade_hook_runs_after_the_curve() {
        let settings = CompositeSettings {
            grade: Some(
                "fn sb_grade(c: vec3<f32>) -> vec3<f32> { return vec3<f32>(c.r, 0.0, 1.0 - c.r); }"
                    .into(),
            ),
            ..Default::default()
        };
        let Some(got) = run([0.5; 4], wgpu::TextureFormat::Rgba8Unorm, settings) else {
            eprintln!("skipped: no GPU adapter on this machine");
            return;
        };
        let r = aces(0.5);
        near(got, [srgb(r), 0.0, srgb(1.0 - r)]);
    }

    #[test]
    fn glow_adds_the_weighted_levels() {
        let settings = CompositeSettings {
            glow: Some(Glow {
                levels: 2,
                weights: vec![0.5, 0.25],
            }),
            ..Default::default()
        };
        let Some(got) = run(
            [0.25, 0.25, 0.25, 1.0],
            wgpu::TextureFormat::Rgba8Unorm,
            settings,
        ) else {
            eprintln!("skipped: no GPU adapter on this machine");
            return;
        };
        // A flat picture is its own glow at every level.
        near(got, [srgb(aces(0.25 * 1.75)); 3]);
    }

    #[test]
    fn glow_spreads_a_bright_spot_evenly() {
        let mut gpu = gpu_or_skip!();
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
        let view = renderer
            .create_view(
                ViewSettings {
                    output_format: wgpu::TextureFormat::Rgba8Unorm,
                    output: Output::Texture,
                    ..Default::default()
                },
                GameSlots::default(),
                &mut gpu.egui,
            )
            .unwrap();
        renderer.set_shown_size(view, [16, 16]);
        renderer.add_feature(
            view,
            Box::new(Fullscreen::new(
                Stage::Opaque,
                "select(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec4<f32>(20.0, 20.0, 20.0, 1.0), abs(at.x - 8.0) < 1.0 && abs(at.y - 8.0) < 1.0)",
            )),
            0,
        );
        let glow = Glow {
            levels: 2,
            weights: vec![0.5, 0.5],
        };
        let step = Composite::for_device(
            &gpu.device,
            CompositeSettings {
                glow: Some(glow),
                ..Default::default()
            },
        )
        .unwrap();
        renderer.set_post(view, vec![Box::new(step)]);
        render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
        let bytes = read_raw(&gpu, renderer.output(view));
        let green = |x: usize, y: usize| i32::from(bytes[(y * 16 + x) * 4 + 1]);
        // The spot's own pixels are white; its neighbours glow, the same on
        // both sides; far corners stay dark.
        assert_eq!(green(8, 8), 255);
        assert!(green(10, 8) > 20, "{}", green(10, 8));
        assert!(
            (green(10, 8) - green(5, 8)).abs() <= 2,
            "{} {}",
            green(10, 8),
            green(5, 8)
        );
        assert!((green(8, 10) - green(8, 5)).abs() <= 2);
        assert!(green(0, 0) < green(10, 8));
    }

    #[test]
    fn bad_glow_settings_are_refused() {
        let Some(gpu) = gpu() else {
            eprintln!("skipped: no GPU adapter on this machine");
            return;
        };
        for glow in [
            Glow {
                levels: 5,
                weights: vec![0.0; 5],
            },
            Glow {
                levels: 2,
                weights: vec![0.0],
            },
        ] {
            let settings = CompositeSettings {
                glow: Some(glow),
                ..Default::default()
            };
            assert!(Composite::for_device(&gpu.device, settings).is_err());
        }
    }
}

#[test]
fn a_view_is_captured_to_png_and_its_egui_texture_follows_resizes() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let view = renderer
        .create_view(
            ViewSettings {
                hdr_format: wgpu::TextureFormat::Rgba8Unorm,
                output_format: wgpu::TextureFormat::Rgba8Unorm,
                ..Default::default()
            },
            GameSlots::default(),
            &mut gpu.egui,
        )
        .unwrap();
    let id = renderer.texture_id(view).expect("an egui view");
    renderer.set_shown_size(view, [6, 4]);
    render_one(&mut gpu, &mut renderer, view, [1.0, 0.0, 0.0, 1.0]).unwrap();
    let rgba = renderer.capture_rgba8(view).unwrap();
    assert_eq!(rgba.len(), 6 * 4 * 4);
    assert!(
        rgba.as_chunks::<4>()
            .0
            .iter()
            .all(|p| *p == [255, 0, 0, 255])
    );
    let path = std::env::temp_dir().join(format!(
        "starboard-render-capture-{}.png",
        std::process::id()
    ));
    renderer.capture_png(view, &path).unwrap();
    let file = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(&file[..8], b"\x89PNG\r\n\x1a\n");
    // The same texture id keeps working after the output is remade.
    renderer.set_shown_size(view, [9, 5]);
    render_one(&mut gpu, &mut renderer, view, [0.0, 1.0, 0.0, 1.0]).unwrap();
    assert_eq!(renderer.texture_id(view), Some(id));
    assert_eq!(renderer.output_size(view), [9, 5]);
    assert_eq!(renderer.capture_rgba8(view).unwrap().len(), 9 * 5 * 4);
}

#[test]
fn gpu_timing_is_off_by_default_and_without_the_feature_writes_nothing() {
    // No TIMESTAMP_QUERY on this device: any timestamp write would be a
    // validation error, so a clean error scope proves none was made.
    let mut gpu = gpu_or_skip!();
    assert!(
        !gpu.device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
    );
    gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let view = renderer
        .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
        .unwrap();
    renderer.set_shown_size(view, [4, 4]);
    // Off by default.
    render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
    // Asked for, the device cannot: it says so and quietly times nothing.
    assert!(!renderer.set_gpu_timer(4, 1));
    for frame in 2..5 {
        renderer
            .render(&input(frame), &[frame_for(view)], &mut gpu.egui)
            .unwrap();
    }
    assert_eq!(renderer.view_gpu_ms(view), None);
    assert!(pollster::block_on(gpu.device.pop_error_scope()).is_none());
}

fn frame_for(view: ViewId) -> ViewFrame {
    frame(view, [0.0; 4])
}

#[test]
fn views_are_timed_every_nth_frame() {
    let Some(mut gpu) = gpu_with(wgpu::Features::TIMESTAMP_QUERY) else {
        eprintln!("skipped: no GPU adapter with timestamp queries");
        return;
    };
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let views = [8u32, 16].map(|side| {
        let view = renderer
            .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
            .unwrap();
        renderer.set_shown_size(view, [side, side]);
        view
    });
    let both = views.map(frame_for);
    assert!(renderer.set_gpu_timer(2, 3));
    // Frames 1 and 2 are off the schedule: nothing measured.
    for n in 1..3 {
        renderer.render(&input(n), &both, &mut gpu.egui).unwrap();
    }
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    renderer.render(&input(3), &both, &mut gpu.egui).unwrap();
    assert!(views.iter().all(|v| renderer.view_gpu_ms(*v).is_none()));
    // Frame 3 was measured; its reading shows at the next render once the
    // GPU is done.
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    renderer.render(&input(4), &both, &mut gpu.egui).unwrap();
    for view in views {
        let ms = renderer.view_gpu_ms(view).expect("a reading");
        assert!(ms.is_finite() && ms >= 0.0, "{ms}");
    }
    // Turning it off forgets the readings and stops measuring.
    assert!(!renderer.set_gpu_timer(0, 1));
    assert!(views.iter().all(|v| renderer.view_gpu_ms(*v).is_none()));
}

#[test]
fn a_feature_reads_the_views_game_slots_from_its_context() {
    /// Bindings, slot WGSL and the view's composed text, per prepare.
    type Seen = Vec<(Vec<u32>, String, String)>;
    struct Reads(Arc<Mutex<Seen>>);
    impl RenderFeature for Reads {
        fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<()> {
            let slots = ctx.view.game_slots;
            let composed = ctx.view.compose(&Hooks::default(), &[Module::Noise], "");
            self.0.lock().unwrap().push((
                slots.entries.iter().map(|e| e.binding).collect(),
                slots.wgsl.clone(),
                composed,
            ));
            Ok(())
        }
    }
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let buffer_entry = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let slots = GameSlots {
        entries: vec![buffer_entry(16), buffer_entry(18)],
        wgsl: "struct Env { v: vec4<f32> };\n@group(0) @binding(16) var<uniform> a: Env;\n\
               @group(0) @binding(18) var<uniform> b: Env;\n"
            .into(),
    };
    let view = renderer
        .create_view(hdr_settings(1), slots.clone(), &mut gpu.egui)
        .unwrap();
    renderer.set_shown_size(view, [4, 4]);
    let seen = Arc::new(Mutex::new(Vec::new()));
    renderer.add_feature(view, Box::new(Reads(seen.clone())), 0);
    // The renderer hands out the same declaration before any frame.
    let declared = renderer.game_slots(view);
    assert_eq!(declared.wgsl, slots.wgsl);
    assert_eq!(declared.entries.len(), 2);
    let buffers: Vec<wgpu::Buffer> = (0..2)
        .map(|_| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM,
                mapped_at_creation: false,
            })
        })
        .collect();
    renderer
        .set_slots(
            view,
            &[
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: buffers[0].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: buffers[1].as_entire_binding(),
                },
            ],
        )
        .unwrap();
    render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
    let seen = seen.lock().unwrap();
    let (bindings, wgsl, composed) = &seen[0];
    assert_eq!(bindings, &[16, 18]);
    assert_eq!(wgsl, &slots.wgsl);
    // What the view composes is what a game composing it by hand gets.
    assert_eq!(
        composed,
        &compose(&slots, &Hooks::default(), &[Module::Noise], "")
    );
    assert!(composed.contains("@binding(18) var<uniform> b: Env;"));
}

/// Draws `view` into a 1x1 Rgba8Unorm target and returns its bytes: what a
/// shader sampling it gets, times 255.
fn sample_bytes(gpu: &Gpu, view: &wgpu::TextureView) -> [u8; 4] {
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
    let source = format!(
        "@group(0) @binding(0) var src: texture_2d<f32>;{VERTEX}\n\
         @fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{ return textureLoad(src, vec2<i32>(0, 0), 0); }}"
    );
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipeline = gpu
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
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
    let target_view = target.create_view(&Default::default());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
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
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
    gpu.queue.submit([encoder.finish()]);
    read_raw(gpu, &target)[..4].try_into().unwrap()
}

#[test]
fn egui_reads_the_output_in_the_format_the_view_asked_for() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let srgb_output = |output| ViewSettings {
        hdr_format: wgpu::TextureFormat::Rgba8UnormSrgb,
        output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
        output,
        ..Default::default()
    };
    let filter = wgpu::FilterMode::Nearest;
    let plain = renderer
        .create_view(
            srgb_output(Output::Egui { filter }),
            GameSlots::default(),
            &mut gpu.egui,
        )
        .unwrap();
    let raw = renderer
        .create_view(
            srgb_output(Output::EguiAs {
                filter,
                view_format: wgpu::TextureFormat::Rgba8Unorm,
            }),
            GameSlots::default(),
            &mut gpu.egui,
        )
        .unwrap();
    for view in [plain, raw] {
        renderer.set_shown_size(view, [2, 2]);
        // 0.5 in linear light is stored as byte 188 in an sRGB texture.
        render_one(&mut gpu, &mut renderer, view, [0.5, 0.5, 0.5, 1.0]).unwrap();
        assert!(renderer.texture_id(view).is_some());
    }
    assert_ne!(renderer.texture_id(plain), renderer.texture_id(raw));
    // The default: egui's view decodes the curve, as before (0.5 -> 128).
    let decoded = sample_bytes(&gpu, renderer.egui_view(plain).unwrap());
    assert!(decoded[0].abs_diff(128) <= 1, "{decoded:?}");
    // The asked-for format: the raw bytes (188), nothing decoded twice.
    let bytes = sample_bytes(&gpu, renderer.egui_view(raw).unwrap());
    assert!(bytes[0].abs_diff(188) <= 1, "{bytes:?}");
    // The output texture itself is the same either way.
    assert_eq!(renderer.capture_rgba8(raw).unwrap()[0], bytes[0]);
    // It survives a resize with the same id, still raw.
    let id = renderer.texture_id(raw);
    renderer.set_shown_size(raw, [3, 3]);
    render_one(&mut gpu, &mut renderer, raw, [0.5, 0.5, 0.5, 1.0]).unwrap();
    assert_eq!(renderer.texture_id(raw), id);
    let bytes = sample_bytes(&gpu, renderer.egui_view(raw).unwrap());
    assert!(bytes[0].abs_diff(188) <= 1, "{bytes:?}");
    // A format that is not the output's pair is refused.
    let wrong = renderer.create_view(
        srgb_output(Output::EguiAs {
            filter,
            view_format: wgpu::TextureFormat::Rgba16Float,
        }),
        GameSlots::default(),
        &mut gpu.egui,
    );
    assert!(wrong.is_err());
    // Texture outputs have no egui view.
    let texture = renderer
        .create_view(
            srgb_output(Output::Texture),
            GameSlots::default(),
            &mut gpu.egui,
        )
        .unwrap();
    assert!(renderer.egui_view(texture).is_none());
}

/// What a [`DepthProbe`] saw in its draw calls.
#[derive(Default)]
struct Seen {
    /// `(stage, scene_depth.is_some(), scene_copy.is_some(), multisampled)`.
    draws: Vec<(Stage, bool, bool, bool)>,
}

/// Scene depth tests. As a writer it draws over the view in pass A with
/// depth writes on, at the clip depth `z`. As a reader (`stage` is Refract
/// or Transparent) it writes the red channel only, with the depth it reads
/// from `ctx.scene_depth` (sample 0); other channels are left as they were.
struct DepthProbe {
    stage: Stage,
    /// Clip depth the writer draws at.
    z: f32,
    reads: bool,
    wants_depth: bool,
    wants_copy: bool,
    seen: Arc<Mutex<Seen>>,
    cache: PipelineCache<wgpu::RenderPipeline>,
}
impl DepthProbe {
    fn writer(z: f32) -> Self {
        Self {
            stage: Stage::Opaque,
            z,
            reads: false,
            wants_depth: false,
            wants_copy: false,
            seen: Arc::default(),
            cache: PipelineCache::new(),
        }
    }
    fn reader(stage: Stage) -> Self {
        Self {
            stage,
            reads: true,
            wants_depth: true,
            ..Self::writer(0.0)
        }
    }
}
impl RenderFeature for DepthProbe {
    fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<()> {
        if self.wants_depth {
            ctx.request_scene_depth();
        }
        if self.wants_copy {
            ctx.request_scene_copy();
        }
        let view = ctx.view;
        let (reads, z) = (self.reads, self.z);
        self.cache.get_or_insert_with(&view, |key| {
            let source = if reads {
                format!(
                    "@group(1) @binding(0) var depth: {};\n{VERTEX}\n\
                     @fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{ \
                     return vec4<f32>(textureLoad(depth, vec2<i32>(at.xy), 0), 0.0, 0.0, 1.0); }}",
                    view.scene_depth_wgsl_type()
                )
            } else {
                format!(
                    "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{ \
                     let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)); \
                     return vec4<f32>(p * 2.0 - 1.0, {z:?}, 1.0); }}\n\
                     @fragment fn fs() -> @location(0) vec4<f32> {{ return vec4<f32>(0.5, 0.25, 0.0, 1.0); }}"
                )
            };
            let wgsl = compose(
                &GameSlots::default(),
                &Hooks::default(),
                &[Module::Camera],
                &source,
            );
            let module = view.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("depth probe"),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let depth_layout = reads.then(|| {
                view.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: None,
                        entries: &[view.scene_depth_layout_entry(0, wgpu::ShaderStages::FRAGMENT)],
                    })
            });
            let mut layouts = vec![view.frame_layout];
            layouts.extend(depth_layout.as_ref());
            let layout = view
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &layouts,
                    push_constant_ranges: &[],
                });
            let mut target = key.color_target(None);
            if reads {
                target.write_mask = wgpu::ColorWrites::RED;
            }
            view.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("depth probe"),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs"),
                        compilation_options: Default::default(),
                        targets: &[Some(target)],
                    }),
                    primitive: Default::default(),
                    depth_stencil: Some(if reads {
                        key.depth_stencil_always()
                    } else {
                        key.depth_stencil(true)
                    }),
                    multisample: key.multisample(),
                    multiview: None,
                    cache: None,
                })
        });
        Ok(())
    }
    fn draw(&self, stage: Stage, pass: &mut wgpu::RenderPass<'_>, ctx: &DrawCtx<'_>) {
        // Every call is noted, so a test can see where the depth is offered.
        self.seen.lock().unwrap().draws.push((
            stage,
            ctx.scene_depth.is_some(),
            ctx.scene_copy.is_some(),
            ctx.scene_depth_multisampled(),
        ));
        if stage != self.stage {
            return;
        }
        pass.set_pipeline(self.cache.get(&ctx.view).expect("prepared"));
        if self.reads {
            let layout = self.cache.get(&ctx.view).unwrap().get_bind_group_layout(1);
            let group = ctx
                .view
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(
                            ctx.scene_depth.expect("pass B has the depth"),
                        ),
                    }],
                });
            pass.set_bind_group(1, &group, &[]);
        }
        pass.draw(0..3, 0..1);
    }
}

fn depth_conventions() -> [DepthConvention; 2] {
    [
        DepthConvention::Standard {
            near: 0.1,
            far: 100.0,
        },
        DepthConvention::ReverseZInfinite { near: 0.1 },
    ]
}

#[test]
fn pass_b_reads_the_depth_pass_a_wrote() {
    let mut gpu = gpu_or_skip!();
    let supported = starboard_render::view::supported_samples(
        &gpu.adapter,
        &gpu.device,
        &[
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Depth32Float,
        ],
    );
    for samples in [1, 4].into_iter().filter(|s| supported.contains(s)) {
        for depth in depth_conventions() {
            // The depth alone, then together with the colour copy.
            for with_copy in [false, true] {
                let label = format!("{samples} samples, {depth:?}, copy {with_copy}");
                let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
                let view = renderer
                    .create_view(
                        ViewSettings {
                            depth,
                            ..hdr_settings(samples)
                        },
                        GameSlots::default(),
                        &mut gpu.egui,
                    )
                    .unwrap();
                renderer.set_shown_size(view, [5, 3]);
                renderer.add_feature(view, Box::new(DepthProbe::writer(0.25)), 0);
                if with_copy {
                    // Doubles the colour copy (0.5, 0.25, 0, 1) in pass B,
                    // before the reader overwrites the red channel.
                    let mut refract = Fullscreen::new(
                        Stage::Refract,
                        "textureLoad(scene, vec2<i32>(at.xy), 0) * 2.0",
                    );
                    refract.decls = "@group(1) @binding(0) var scene: texture_2d<f32>;\n".into();
                    refract.reads_copy = true;
                    refract.wants_copy = true;
                    renderer.add_feature(view, Box::new(refract), 1);
                }
                let reader = DepthProbe::reader(Stage::Transparent);
                let seen = reader.seen.clone();
                renderer.add_feature(view, Box::new(reader), 2);
                assert!(!renderer.has_scene_depth(view), "{label}");
                render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
                assert!(renderer.has_scene_depth(view), "{label}");
                // Every pixel: red is the depth pass A wrote.
                let [w, h] = renderer.output_size(view);
                assert_eq!([w, h], [5, 3], "{label}");
                let want = if with_copy {
                    [0.25, 0.5, 0.0, 2.0]
                } else {
                    [0.25, 0.25, 0.0, 1.0]
                };
                for (i, pixel) in read_f16(&gpu, renderer.output(view)).iter().enumerate() {
                    assert_eq!(*pixel, want, "pixel {i}, {label}");
                }
                // Offered in pass B only, with the colour copy as asked.
                let draws = seen.lock().unwrap().draws.clone();
                assert_eq!(
                    draws,
                    [
                        (Stage::Background, false, false, samples > 1),
                        (Stage::Opaque, false, false, samples > 1),
                        (Stage::Sky, false, false, samples > 1),
                        (Stage::Refract, true, with_copy, samples > 1),
                        (Stage::Transparent, true, with_copy, samples > 1),
                    ],
                    "{label}"
                );
            }
        }
    }
}

#[test]
fn the_depth_copy_follows_each_frame_and_a_resize() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let view = renderer
        .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
        .unwrap();
    renderer.set_shown_size(view, [4, 4]);
    renderer.add_feature(view, Box::new(DepthProbe::writer(0.75)), 0);
    renderer.add_feature(view, Box::new(DepthProbe::reader(Stage::Refract)), 1);
    render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
    assert_eq!(centre(&gpu, &renderer, view)[0], 0.75);
    // Kept across frames.
    render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
    assert!(renderer.has_scene_depth(view));
    assert_eq!(centre(&gpu, &renderer, view)[0], 0.75);
    // Remade at the new size, and reads the whole of it.
    renderer.set_shown_size(view, [7, 2]);
    render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
    assert_eq!(renderer.output_size(view), [7, 2]);
    for pixel in read_f16(&gpu, renderer.output(view)) {
        assert_eq!(pixel[0], 0.75);
    }
}

#[test]
fn without_a_request_there_is_no_depth_texture_and_no_split() {
    let mut gpu = gpu_or_skip!();
    for store_depth in [false, true] {
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
        let view = renderer
            .create_view(
                ViewSettings {
                    store_depth,
                    ..hdr_settings(1)
                },
                GameSlots::default(),
                &mut gpu.egui,
            )
            .unwrap();
        renderer.set_shown_size(view, [4, 4]);
        renderer.add_feature(view, Box::new(DepthProbe::writer(0.25)), 0);
        let mut idle = DepthProbe::reader(Stage::Transparent);
        idle.wants_depth = false;
        // A reader that was not given the depth would panic when drawing, so
        // it only observes by drawing nothing at Transparent.
        idle.stage = Stage::Sky;
        idle.reads = false;
        let seen = idle.seen.clone();
        renderer.add_feature(view, Box::new(idle), 1);
        render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
        assert!(!renderer.has_scene_depth(view), "store_depth {store_depth}");
        // One pass A, with Transparent in it, and nothing offered.
        let draws = seen.lock().unwrap().draws.clone();
        assert_eq!(
            draws,
            [
                (Stage::Background, false, false, false),
                (Stage::Opaque, false, false, false),
                (Stage::Sky, false, false, false),
                (Stage::Transparent, false, false, false),
            ],
            "store_depth {store_depth}"
        );
    }
}

/// What a [`Counted`] feature was asked to do.
#[derive(Default)]
struct Counts {
    prepares: u32,
    draws: u32,
    encodes: u32,
    resizes: u32,
}

/// Wraps a feature and counts what the renderer asks of it.
struct Counted<F> {
    inner: F,
    counts: Arc<Mutex<Counts>>,
}
impl<F: RenderFeature> Counted<F> {
    fn new(inner: F) -> (Self, Arc<Mutex<Counts>>) {
        let counts = Arc::new(Mutex::new(Counts::default()));
        (
            Self {
                inner,
                counts: counts.clone(),
            },
            counts,
        )
    }
}
impl<F: RenderFeature> RenderFeature for Counted<F> {
    fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<()> {
        self.counts.lock().unwrap().prepares += 1;
        self.inner.prepare(ctx)
    }
    fn encode(&mut self, stage: Stage, ctx: &mut starboard_render::EncodeCtx<'_>) -> Result<()> {
        self.counts.lock().unwrap().encodes += 1;
        self.inner.encode(stage, ctx)
    }
    fn draw(&self, stage: Stage, pass: &mut wgpu::RenderPass<'_>, ctx: &DrawCtx<'_>) {
        if stage == Stage::Opaque {
            self.counts.lock().unwrap().draws += 1;
        }
        self.inner.draw(stage, pass, ctx);
    }
    fn resize(&mut self, ctx: &starboard_render::ViewCtx<'_>) -> Result<()> {
        self.counts.lock().unwrap().resizes += 1;
        self.inner.resize(ctx)
    }
}

mod frame_steps {
    use super::*;
    use starboard_render::post::{PostCtx, PostSetup, PostStep};

    /// Writes its input plus `0.125 * frame` in red: a picture that changes
    /// with the frame number alone.
    pub struct AddFrame {
        pub pipeline: Option<wgpu::RenderPipeline>,
        pub encodes: Arc<Mutex<u32>>,
        /// Fails its encodes (or its resize) on demand.
        pub fail: Arc<Mutex<bool>>,
        pub format: Option<wgpu::TextureFormat>,
        /// Makes a pipeline that does not fit the pass it draws into.
        pub bad_target: bool,
    }
    impl AddFrame {
        pub fn new() -> (Self, Arc<Mutex<u32>>, Arc<Mutex<bool>>) {
            let encodes = Arc::new(Mutex::new(0));
            let fail = Arc::new(Mutex::new(false));
            (
                Self {
                    pipeline: None,
                    encodes: encodes.clone(),
                    fail: fail.clone(),
                    format: None,
                    bad_target: false,
                },
                encodes,
                fail,
            )
        }
    }
    impl PostStep for AddFrame {
        fn output_format(&self, setup: &PostSetup<'_>) -> wgpu::TextureFormat {
            self.format.unwrap_or(setup.output_format)
        }
        fn resize(&mut self, setup: &PostSetup<'_>) -> Result<()> {
            let source = format!(
                "@group(0) @binding(0) var src: texture_2d<f32>;{VERTEX}\n\
                 @fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{ return textureLoad(src, vec2<i32>(at.xy), 0); }}"
            );
            let module = setup
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("add frame"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
            let add = wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            };
            self.pipeline = Some(setup.device.create_render_pipeline(
                &wgpu::RenderPipelineDescriptor {
                    label: Some("add frame"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: if self.bad_target {
                                wgpu::TextureFormat::Rgba8Unorm
                            } else {
                                self.output_format(setup)
                            },
                            blend: Some(wgpu::BlendState {
                                color: add,
                                alpha: add,
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview: None,
                    cache: None,
                },
            ));
            Ok(())
        }
        fn encode(&mut self, ctx: &mut PostCtx<'_>) -> Result<()> {
            *self.encodes.lock().unwrap() += 1;
            anyhow::ensure!(!*self.fail.lock().unwrap(), "the step was told to fail");
            let pipeline = self.pipeline.as_ref().unwrap();
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(ctx.input),
                }],
            });
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("add frame"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: ctx.output,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: ctx.frame as f64 * 0.125,
                            g: 0.0,
                            b: 0.0,
                            a: 0.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
            Ok(())
        }
    }
}

fn frame_input(frame: u64) -> FrameInput {
    FrameInput {
        time: frame as f32,
        frame,
    }
}

#[test]
fn a_view_can_run_only_its_post_chain_on_the_held_scene() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let feed = renderer
        .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
        .unwrap();
    let other = renderer
        .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
        .unwrap();
    for view in [feed, other] {
        renderer.set_shown_size(view, [4, 4]);
    }
    let (scene, feed_counts) = Counted::new(Fullscreen::new(
        Stage::Opaque,
        "vec4<f32>(0.5, 0.25, 0.0, 1.0)",
    ));
    renderer.add_feature(feed, Box::new(scene), 0);
    let (scene, other_counts) = Counted::new(Fullscreen::new(
        Stage::Opaque,
        "vec4<f32>(0.0, 0.0, 0.5, 1.0)",
    ));
    renderer.add_feature(other, Box::new(scene), 0);
    let (step, step_encodes, _) = frame_steps::AddFrame::new();
    renderer.set_post(feed, vec![Box::new(step)]);
    let frames = |view: &[ViewId]| -> Vec<ViewFrame> {
        view.iter().map(|&view| frame(view, [0.0; 4])).collect()
    };
    let run = |gpu: &mut Gpu, renderer: &mut Renderer, n: u64, reuse: &[ViewId]| {
        renderer
            .render_with(
                &frame_input(n),
                &frames(&[feed, other]),
                reuse,
                &mut gpu.egui,
            )
            .unwrap();
    };
    let red = |gpu: &Gpu, renderer: &Renderer| centre(gpu, renderer, feed);
    let counts = |c: &Arc<Mutex<Counts>>| {
        let c = c.lock().unwrap();
        (c.prepares, c.draws, c.encodes)
    };

    // Nothing was rendered yet: the scene is drawn after all.
    assert!(!renderer.scene_held(feed));
    run(&mut gpu, &mut renderer, 1, &[feed]);
    assert!(renderer.scene_held(feed));
    assert_eq!(red(&gpu, &renderer), [0.625, 0.25, 0.0, 1.0]);
    assert_eq!(counts(&feed_counts), (1, 1, 3));
    // Post alone: no prepare, no draw, no encode of any stage, but the
    // step runs with this frame's number; the other view is drawn in full.
    run(&mut gpu, &mut renderer, 2, &[feed]);
    assert_eq!(red(&gpu, &renderer), [0.75, 0.25, 0.0, 1.0]);
    assert_eq!(counts(&feed_counts), (1, 1, 3));
    assert_eq!(counts(&other_counts), (2, 2, 6));
    assert_eq!(*step_encodes.lock().unwrap(), 2);
    assert_eq!(centre(&gpu, &renderer, other), [0.0, 0.0, 0.5, 1.0]);
    // Without the request, a normal frame.
    run(&mut gpu, &mut renderer, 3, &[]);
    assert_eq!(red(&gpu, &renderer), [0.875, 0.25, 0.0, 1.0]);
    assert_eq!(counts(&feed_counts), (2, 2, 6));
    run(&mut gpu, &mut renderer, 4, &[feed]);
    assert_eq!(red(&gpu, &renderer), [1.0, 0.25, 0.0, 1.0]);
    assert_eq!(counts(&feed_counts), (2, 2, 6));
    assert_eq!(*step_encodes.lock().unwrap(), 4);
    // A new size drops the held scene: it is drawn again, and the
    // features hear of the size.
    let resizes = feed_counts.lock().unwrap().resizes;
    renderer.set_shown_size(feed, [6, 2]);
    run(&mut gpu, &mut renderer, 5, &[feed]);
    assert_eq!(counts(&feed_counts), (3, 3, 9));
    assert_eq!(feed_counts.lock().unwrap().resizes, resizes + 1);
    assert_eq!(renderer.output_size(feed), [6, 2]);
    assert!(renderer.scene_held(feed));
    run(&mut gpu, &mut renderer, 6, &[feed]);
    assert_eq!(counts(&feed_counts), (3, 3, 9));
    assert_eq!(red(&gpu, &renderer), [0.5 + 0.75, 0.25, 0.0, 1.0]);
    // So do new settings.
    renderer
        .set_settings(
            feed,
            ViewSettings {
                store_depth: true,
                ..hdr_settings(1)
            },
        )
        .unwrap();
    run(&mut gpu, &mut renderer, 7, &[feed]);
    assert_eq!(counts(&feed_counts).0, 4);
}

#[test]
fn a_chain_with_an_in_place_step_cannot_reuse_the_scene() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let view = renderer
        .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
        .unwrap();
    renderer.set_shown_size(view, [2, 2]);
    let (scene, counts) = Counted::new(Fullscreen::new(Stage::Opaque, "vec4<f32>(0.5)"));
    renderer.add_feature(view, Box::new(scene), 0);
    renderer.set_post(view, vec![Box::new(InPlaceNoop)]);
    for n in 1..=3 {
        renderer
            .render_with(
                &frame_input(n),
                &[frame(view, [0.0; 4])],
                &[view],
                &mut gpu.egui,
            )
            .unwrap();
    }
    // Drawn every time: reusing would apply the in-place step again.
    assert_eq!(counts.lock().unwrap().draws, 3);
}

struct InPlaceNoop;
impl starboard_render::post::PostStep for InPlaceNoop {
    fn in_place(&self) -> bool {
        true
    }
    fn resize(&mut self, _: &starboard_render::post::PostSetup<'_>) -> Result<()> {
        Ok(())
    }
    fn encode(&mut self, _: &mut starboard_render::post::PostCtx<'_>) -> Result<()> {
        Ok(())
    }
}

#[test]
fn the_output_can_be_bound_in_the_other_srgb_format() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let srgb_output = |output| ViewSettings {
        hdr_format: wgpu::TextureFormat::Rgba8UnormSrgb,
        output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
        output,
        ..Default::default()
    };
    let plain = renderer
        .create_view(
            srgb_output(Output::Texture),
            GameSlots::default(),
            &mut gpu.egui,
        )
        .unwrap();
    let raw = renderer
        .create_view(
            srgb_output(Output::TextureAs {
                view_format: wgpu::TextureFormat::Rgba8Unorm,
            }),
            GameSlots::default(),
            &mut gpu.egui,
        )
        .unwrap();
    for view in [plain, raw] {
        renderer.set_shown_size(view, [2, 2]);
        // 0.5 in linear light is stored as byte 188 in an sRGB texture.
        render_one(&mut gpu, &mut renderer, view, [0.5, 0.5, 0.5, 1.0]).unwrap();
        // Texture outputs have no egui registration.
        assert!(renderer.texture_id(view).is_none());
        assert!(renderer.egui_view(view).is_none());
    }
    assert!(renderer.output_view_as(plain).is_none());
    // output_view stays as it was: the sRGB view decodes (0.5 -> 128).
    for view in [plain, raw] {
        let decoded = sample_bytes(&gpu, renderer.output_view(view));
        assert!(decoded[0].abs_diff(128) <= 1, "{decoded:?}");
    }
    // The alternate view gives the stored bytes.
    let bytes = sample_bytes(&gpu, renderer.output_view_as(raw).unwrap());
    assert!(bytes[0].abs_diff(188) <= 1, "{bytes:?}");
    assert_eq!(renderer.capture_rgba8(raw).unwrap()[0], bytes[0]);
    // It follows a resize, still raw.
    renderer.set_shown_size(raw, [3, 3]);
    render_one(&mut gpu, &mut renderer, raw, [0.5, 0.5, 0.5, 1.0]).unwrap();
    let bytes = sample_bytes(&gpu, renderer.output_view_as(raw).unwrap());
    assert!(bytes[0].abs_diff(188) <= 1, "{bytes:?}");
    // A format that is not the output's pair is refused, and so is a
    // settings change to one.
    let wrong = srgb_output(Output::TextureAs {
        view_format: wgpu::TextureFormat::Rgba16Float,
    });
    assert!(
        renderer
            .create_view(wrong.clone(), GameSlots::default(), &mut gpu.egui)
            .is_err()
    );
    assert!(renderer.set_settings(plain, wrong).is_err());
}

#[test]
fn sync_applies_the_size_before_the_first_render() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let view = renderer
        .create_view(
            ViewSettings {
                output: Output::Egui {
                    filter: wgpu::FilterMode::Nearest,
                },
                ..hdr_settings(1)
            },
            GameSlots::default(),
            &mut gpu.egui,
        )
        .unwrap();
    let (scene, counts) = Counted::new(Fullscreen::new(Stage::Opaque, "vec4<f32>(0.5)"));
    renderer.add_feature(view, Box::new(scene), 0);
    // 1x1 until told.
    assert_eq!(renderer.output(view).size().width, 1);
    renderer.set_shown_size(view, [6, 3]);
    renderer.sync(view, &mut gpu.egui).unwrap();
    let texture = renderer.output(view);
    assert_eq!((texture.width(), texture.height()), (6, 3));
    assert_eq!(renderer.output_size(view), [6, 3]);
    let id = renderer.texture_id(view).unwrap();
    // Nothing is drawn by it, and nothing changes the second time.
    assert_eq!(counts.lock().unwrap().draws, 0);
    renderer.sync(view, &mut gpu.egui).unwrap();
    // The first render keeps the texture and its egui id, and the
    // feature hears of the size once.
    render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
    assert_eq!(renderer.texture_id(view), Some(id));
    assert_eq!(renderer.output(view).size().width, 6);
    assert_eq!(counts.lock().unwrap().resizes, 1);
    assert_eq!(centre(&gpu, &renderer, view), [0.5; 4]);
    // A synced resize reaches the features too, with the same id.
    renderer.set_shown_size(view, [2, 5]);
    renderer.sync(view, &mut gpu.egui).unwrap();
    assert_eq!(renderer.output(view).size().height, 5);
    render_one(&mut gpu, &mut renderer, view, [0.0; 4]).unwrap();
    assert_eq!(counts.lock().unwrap().resizes, 2);
    assert_eq!(renderer.texture_id(view), Some(id));
}

#[test]
fn glam_is_reexported_so_a_game_can_match_the_version() {
    let v: starboard_render::glam::Vec3 = glam::Vec3::new(1.0, 2.0, 3.0);
    let camera = ViewCamera {
        view: starboard_render::glam::Mat4::IDENTITY,
        projection: glam::Mat4::IDENTITY,
        eye: v,
    };
    assert_eq!(camera.eye.y, 2.0);
}

#[test]
fn pipeline_keys_tell_views_with_different_slots_apart() {
    use starboard_render::pipeline::PipelineKey;
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let entry = wgpu::BindGroupLayoutEntry {
        binding: 16,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let slots = |name: &str| GameSlots {
        entries: vec![entry],
        wgsl: format!(
            "struct Env {{ v: vec4<f32> }};\n@group(0) @binding(16) var<uniform> {name}: Env;\n"
        ),
    };
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    let make = |gpu: &mut Gpu, renderer: &mut Renderer, slots: GameSlots| {
        let given = !slots.entries.is_empty();
        let view = renderer
            .create_view(hdr_settings(1), slots, &mut gpu.egui)
            .unwrap();
        renderer.set_shown_size(view, [2, 2]);
        if given {
            renderer
                .set_slots(
                    view,
                    &[wgpu::BindGroupEntry {
                        binding: 16,
                        resource: buffer.as_entire_binding(),
                    }],
                )
                .unwrap();
        }
        let key = Arc::new(Mutex::new(None));
        renderer.add_feature(view, Box::new(KeyProbe(key.clone())), 0);
        render_one(gpu, renderer, view, [0.0; 4]).unwrap();
        let key = key.lock().unwrap().expect("prepared");
        (view, key)
    };
    let (_, a) = make(&mut gpu, &mut renderer, slots("env"));
    let (_, b) = make(&mut gpu, &mut renderer, slots("other"));
    let (_, c) = make(&mut gpu, &mut renderer, slots("env"));
    let (none, plain) = make(&mut gpu, &mut renderer, GameSlots::default());
    // Same slots, same key; different slots, different keys.
    assert_eq!(a, c);
    assert_ne!(a, b);
    assert_ne!(a, plain);
    // The rest of the key is the settings'; a view without slots keeps the
    // key `PipelineKey::new` always gave.
    assert_eq!(plain, PipelineKey::new(&hdr_settings(1)));
    assert_eq!(
        a,
        PipelineKey::for_slots(&hdr_settings(1), &slots("env")),
        "for_slots matches what the view reports"
    );
    assert_eq!(
        plain,
        PipelineKey::for_slots(&hdr_settings(1), renderer.game_slots(none))
    );
    // Entries count as well as text.
    let mut wider = slots("env");
    wider.entries[0].visibility = wgpu::ShaderStages::VERTEX_FRAGMENT;
    assert_ne!(wider.identity(), slots("env").identity());
    assert_eq!(slots("env").identity(), slots("env").identity());
}

/// Notes the pipeline key of the view it is prepared on.
struct KeyProbe(Arc<Mutex<Option<starboard_render::pipeline::PipelineKey>>>);
impl RenderFeature for KeyProbe {
    fn prepare(&mut self, ctx: &mut PrepareCtx<'_>) -> Result<()> {
        *self.0.lock().unwrap() = Some(ctx.view.pipeline_key());
        Ok(())
    }
}

#[test]
fn a_failing_step_is_an_error_and_a_later_frame_works() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let view = renderer
        .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
        .unwrap();
    renderer.set_shown_size(view, [2, 2]);
    renderer.add_feature(
        view,
        Box::new(Fullscreen::new(
            Stage::Opaque,
            "vec4<f32>(0.5, 0.25, 0.0, 1.0)",
        )),
        0,
    );
    let (step, _, fail) = frame_steps::AddFrame::new();
    renderer.set_post(view, vec![Box::new(step)]);
    let go = |gpu: &mut Gpu, renderer: &mut Renderer, n: u64| {
        renderer.render(&frame_input(n), &[frame(view, [0.0; 4])], &mut gpu.egui)
    };
    go(&mut gpu, &mut renderer, 1).unwrap();
    assert_eq!(centre(&gpu, &renderer, view)[0], 0.625);
    // The step fails: the call says so, every frame it does.
    *fail.lock().unwrap() = true;
    for n in 2..4 {
        let error = go(&mut gpu, &mut renderer, n).unwrap_err();
        assert!(format!("{error:#}").contains("told to fail"), "{error:#}");
    }
    // Nothing was drawn for the failed frames; the next good one is right.
    assert_eq!(centre(&gpu, &renderer, view)[0], 0.625);
    *fail.lock().unwrap() = false;
    go(&mut gpu, &mut renderer, 4).unwrap();
    assert_eq!(centre(&gpu, &renderer, view)[0], 1.0);
}

#[test]
fn a_chain_that_cannot_be_built_stays_an_error_until_it_is_replaced() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let view = renderer
        .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
        .unwrap();
    renderer.set_shown_size(view, [2, 2]);
    renderer.add_feature(
        view,
        Box::new(Fullscreen::new(
            Stage::Opaque,
            "vec4<f32>(0.5, 0.25, 0.0, 1.0)",
        )),
        0,
    );
    let go = |gpu: &mut Gpu, renderer: &mut Renderer, n: u64| {
        renderer.render(&frame_input(n), &[frame(view, [0.0; 4])], &mut gpu.egui)
    };
    // A last step writing the wrong format: refused when the chain is built,
    // and refused again, not skipped, on every frame after.
    let (mut wrong, _, _) = frame_steps::AddFrame::new();
    wrong.format = Some(wgpu::TextureFormat::Rgba8Unorm);
    renderer.set_post(view, vec![Box::new(wrong)]);
    for n in 1..4 {
        let error = go(&mut gpu, &mut renderer, n).unwrap_err();
        assert!(format!("{error:#}").contains("last post step"), "{error:#}");
    }
    let (good, _, _) = frame_steps::AddFrame::new();
    renderer.set_post(view, vec![Box::new(good)]);
    go(&mut gpu, &mut renderer, 4).unwrap();
    assert_eq!(centre(&gpu, &renderer, view)[0], 0.5 + 0.5);
    // `sync` reports the same failure before any frame.
    let (mut wrong, _, _) = frame_steps::AddFrame::new();
    wrong.format = Some(wgpu::TextureFormat::Rgba8Unorm);
    renderer.set_post(view, vec![Box::new(wrong)]);
    assert!(renderer.sync(view, &mut gpu.egui).is_err());
    assert!(go(&mut gpu, &mut renderer, 5).is_err());
}

#[test]
fn a_wgpu_validation_error_in_a_step_is_an_error_not_a_stale_frame() {
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let view = renderer
        .create_view(hdr_settings(1), GameSlots::default(), &mut gpu.egui)
        .unwrap();
    renderer.set_shown_size(view, [2, 2]);
    renderer.add_feature(
        view,
        Box::new(Fullscreen::new(
            Stage::Opaque,
            "vec4<f32>(0.5, 0.25, 0.0, 1.0)",
        )),
        0,
    );
    let go = |gpu: &mut Gpu, renderer: &mut Renderer, n: u64| {
        renderer.render(&frame_input(n), &[frame(view, [0.0; 4])], &mut gpu.egui)
    };
    let (good, _, _) = frame_steps::AddFrame::new();
    renderer.set_post(view, vec![Box::new(good)]);
    go(&mut gpu, &mut renderer, 1).unwrap();
    // A pipeline whose target does not match the pass it draws into.
    let (mut broken, _, _) = frame_steps::AddFrame::new();
    broken.bad_target = true;
    renderer.set_post(view, vec![Box::new(broken)]);
    let error = go(&mut gpu, &mut renderer, 2).unwrap_err();
    assert!(format!("{error:#}").contains("wgpu"), "{error:#}");
    // The renderer is fine afterwards, with a good chain.
    let (good, _, _) = frame_steps::AddFrame::new();
    renderer.set_post(view, vec![Box::new(good)]);
    go(&mut gpu, &mut renderer, 3).unwrap();
    assert_eq!(centre(&gpu, &renderer, view)[0], 0.5 + 0.375);
    // A game's own error scope around render still sees nothing extra.
    gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    go(&mut gpu, &mut renderer, 4).unwrap();
    assert!(pollster::block_on(gpu.device.pop_error_scope()).is_none());
}

#[cfg(feature = "post")]
#[test]
fn a_composite_shader_that_does_not_compile_is_an_error() {
    use starboard_render::post::composite::{Composite, CompositeSettings};
    let mut gpu = gpu_or_skip!();
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let view = renderer
        .create_view(
            ViewSettings {
                output_format: wgpu::TextureFormat::Rgba8Unorm,
                output: Output::Texture,
                ..Default::default()
            },
            GameSlots::default(),
            &mut gpu.egui,
        )
        .unwrap();
    renderer.set_shown_size(view, [4, 4]);
    let broken = Composite::for_device(
        &gpu.device,
        CompositeSettings {
            grade: Some("fn sb_grade(c: vec3<f32>) -> vec3<f32> { return not_defined(c); }".into()),
            ..Default::default()
        },
    )
    .unwrap();
    renderer.set_post(view, vec![Box::new(broken)]);
    let go = |gpu: &mut Gpu, renderer: &mut Renderer, n: u64| {
        renderer.render(&frame_input(n), &[frame(view, [0.5; 4])], &mut gpu.egui)
    };
    let error = go(&mut gpu, &mut renderer, 1).unwrap_err();
    assert!(format!("{error:#}").contains("wgpu"), "{error:#}");
    // Still an error on the next frame, then fixed by a good grade.
    assert!(go(&mut gpu, &mut renderer, 2).is_err());
    let good = Composite::for_device(&gpu.device, CompositeSettings::default()).unwrap();
    renderer.set_post(view, vec![Box::new(good)]);
    go(&mut gpu, &mut renderer, 3).unwrap();
}
