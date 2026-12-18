//! Checks against a real adapter. Each test skips (passes, with a note on
//! stderr) when the machine has none, as CI runners usually don't. Tests
//! block on the GPU, which library code never does.
use super::{cube_directions, hardware_cube};
use crate::shadows::*;
use glam::{Vec2, Vec4};
use std::time::Duration;
use wgpu::util::DeviceExt;

const TIMEOUT: Duration = Duration::from_secs(30);

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

/// A device with WebGPU's default limits, or None without an adapter.
fn gpu() -> Option<Gpu> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("depth views test"),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .ok()?;
    let info = adapter.get_info();
    eprintln!("adapter: {} ({:?})", info.name, info.backend);
    Some(Gpu { device, queue })
}

macro_rules! gpu_or_skip {
    () => {
        match gpu() {
            Some(gpu) => gpu,
            None => {
                eprintln!("skipped: no GPU adapter");
                return;
            }
        }
    };
}

const NO_BIAS: DepthBias = DepthBias {
    constant: 0,
    slope: 0.0,
    clamp: 0.0,
};

const RULE: RedrawRule = RedrawRule {
    eye_distance: None,
    light_angle: None,
};

/// A triangle over the whole target.
const FULLSCREEN: &str = r#"
fn fullscreen(i: u32, z: f32) -> vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, z, 1.0);
}
"#;

impl Gpu {
    fn module(&self, source: &str) -> wgpu::ShaderModule {
        super::validate(source);
        self.device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
    }

    /// A composed shader: the uniformity prefix, the Shadow module, then
    /// the test's source, as `compose` orders them.
    fn shadow_module(&self, source: &str) -> wgpu::ShaderModule {
        self.module(&format!(
            "{}{}{source}",
            crate::wgsl::UNIFORMITY,
            crate::shadows::WGSL
        ))
    }

    fn layout(&self, entries: &[wgpu::BindGroupLayoutEntry]) -> wgpu::BindGroupLayout {
        self.device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries,
            })
    }

    fn group(
        &self,
        layout: &wgpu::BindGroupLayout,
        resources: &[wgpu::BindingResource<'_>],
    ) -> wgpu::BindGroup {
        let entries: Vec<_> = resources
            .iter()
            .enumerate()
            .map(|(i, resource)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: resource.clone(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &entries,
        })
    }

    fn pipeline_layout(&self, layout: &wgpu::BindGroupLayout) -> wgpu::PipelineLayout {
        self.device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[layout],
                push_constant_ranges: &[],
            })
    }

    /// A pipeline drawing into `views`, as a game's would: its depth state,
    /// one sample, no colour targets.
    fn depth_pipeline(
        &self,
        views: &DepthViews,
        module: &wgpu::ShaderModule,
        layout: Option<&wgpu::PipelineLayout>,
        fragment: bool,
    ) -> wgpu::RenderPipeline {
        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout,
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(views.depth_stencil()),
                multisample: wgpu::MultisampleState::default(),
                fragment: fragment.then_some(wgpu::FragmentState {
                    module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                multiview: None,
                cache: None,
            })
    }

    fn compute_pipeline(
        &self,
        module: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
    ) -> wgpu::ComputePipeline {
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(layout),
                module,
                entry_point: Some("cs"),
                compilation_options: Default::default(),
                cache: None,
            })
    }

    fn buffer(&self, data: &[f32], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(data),
                usage,
            })
    }

    fn output(&self, floats: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (floats * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&Default::default())
    }

    /// Submits `encoder` with a copy into a mappable buffer, then waits.
    fn read(
        &self,
        mut encoder: wgpu::CommandEncoder,
        size: u64,
        copy: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer),
    ) -> Vec<u8> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        copy(&mut encoder, &staging);
        let submission = self.queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(TIMEOUT),
            })
            .expect("GPU wait");
        receiver
            .recv_timeout(TIMEOUT)
            .expect("map callback")
            .expect("map");
        staging.slice(..).get_mapped_range().to_vec()
    }

    fn read_buffer(&self, encoder: wgpu::CommandEncoder, buffer: &wgpu::Buffer) -> Vec<f32> {
        let bytes = self.read(encoder, buffer.size(), |encoder, staging| {
            encoder.copy_buffer_to_buffer(buffer, 0, staging, 0, buffer.size());
        });
        bytemuck::cast_slice(&bytes).to_vec()
    }

    /// Every layer of a depth texture, row-major.
    fn read_depth(&self, encoder: wgpu::CommandEncoder, texture: &wgpu::Texture) -> Vec<Vec<f32>> {
        let size = texture.size();
        let row = (size.width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let layer_bytes = row as usize * size.height as usize;
        let bytes = self.read(
            encoder,
            (layer_bytes * size.depth_or_array_layers as usize) as u64,
            |encoder, staging| {
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::DepthOnly,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(row),
                            rows_per_image: Some(size.height),
                        },
                    },
                    size,
                );
            },
        );
        bytes
            .chunks_exact(layer_bytes)
            .map(|layer| {
                layer
                    .chunks_exact(row as usize)
                    .flat_map(|r| bytemuck::cast_slice::<u8, f32>(&r[..size.width as usize * 4]))
                    .copied()
                    .collect()
            })
            .collect()
    }
}

/// The depth each cube face writes for a direction: the same function on
/// both sides, differing between a direction and its mirror on any face.
fn face_depth(d: Vec3) -> f32 {
    0.5 + d.dot(Vec3::new(0.13, 0.17, 0.19))
}

/// Each face, drawn with its matrix, writes `face_depth` of the direction
/// its matrix gives every texel. Sampling the Cube view by direction, and
/// the D2Array view through `sb_cube_face` and `sb_shadow_coord`, must give
/// `face_depth` of that direction back: a wrong face order or flip reads a
/// mirrored texel instead.
#[test]
fn cube_faces_match_hardware_sampling() {
    let gpu = gpu_or_skip!();
    let size = 64;
    let (at, near, far) = (Vec3::new(0.3, -0.2, 0.5), 0.05, 40.0);
    let views = DepthViews::new(
        &gpu.device,
        DepthViewsDesc::cube("cube test", size, NO_BIAS),
        RULE,
    );
    let faces = cube_face_view_projections(at, near, far);

    let face_layout = gpu.layout(&[wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }]);
    let draw = gpu.module(&format!(
        "{FULLSCREEN}{}",
        r#"
struct Face { inv: mat4x4<f32>, at_size: vec4<f32> };
@group(0) @binding(0) var<uniform> face: Face;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return fullscreen(i, 0.5);
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    let n = pos.xy / face.at_size.w;
    let w = face.inv * vec4<f32>(n.x * 2.0 - 1.0, 1.0 - n.y * 2.0, 0.5, 1.0);
    let d = normalize(w.xyz / w.w - face.at_size.xyz);
    return 0.5 + dot(d, vec3<f32>(0.13, 0.17, 0.19));
}
"#
    ));
    let pipeline = gpu.depth_pipeline(
        &views,
        &draw,
        Some(&gpu.pipeline_layout(&face_layout)),
        true,
    );
    let groups: Vec<_> = faces
        .iter()
        .map(|m| {
            let mut data = m.inverse().to_cols_array().to_vec();
            data.extend([at.x, at.y, at.z, size as f32]);
            let buffer = gpu.buffer(&data, wgpu::BufferUsages::UNIFORM);
            gpu.group(&face_layout, &[buffer.as_entire_binding()])
        })
        .collect();

    let sample_layout = gpu.layout(&[
        DepthViews::texture_entry(0, wgpu::ShaderStages::COMPUTE, Shape::Cube),
        DepthViews::texture_entry(1, wgpu::ShaderStages::COMPUTE, Shape::D2Array),
        plain_sampler_entry(2, wgpu::ShaderStages::COMPUTE),
        storage_entry(3, true),
        storage_entry(4, false),
        wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
    ]);
    let sample = gpu.shadow_module(&format!(
        r#"
@group(0) @binding(0) var cube: texture_depth_cube;
@group(0) @binding(1) var layers: texture_depth_2d_array;
@group(0) @binding(2) var plain: sampler;
@group(0) @binding(3) var<storage, read> dirs: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> faces: array<mat4x4<f32>, 6>;
const AT = vec3<f32>({}, {}, {});
@compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {{
    let d = dirs[id.x].xyz;
    let k = sb_cube_face(d);
    let c = sb_shadow_coord(faces[k] * vec4<f32>(AT + d * 3.0, 1.0));
    out[id.x] = vec4<f32>(
        textureSampleLevel(cube, plain, d, 0),
        textureSampleLevel(layers, plain, c.xy, k, 0),
        f32(k),
        c.z,
    );
}}
"#,
        at.x, at.y, at.z
    ));
    let compute = gpu.compute_pipeline(&sample, &gpu.pipeline_layout(&sample_layout));

    let dirs = cube_directions();
    let dir_data: Vec<f32> = dirs.iter().flat_map(|d| d.extend(0.0).to_array()).collect();
    let dir_buffer = gpu.buffer(&dir_data, wgpu::BufferUsages::STORAGE);
    let out = gpu.output(dirs.len() * 4);
    let matrices: Vec<f32> = faces.iter().flat_map(|m| m.to_cols_array()).collect();
    let matrix_buffer = gpu.buffer(&matrices, wgpu::BufferUsages::UNIFORM);
    let sampler = plain_sampler(&gpu.device);
    let sample_group = gpu.group(
        &sample_layout,
        &[
            wgpu::BindingResource::TextureView(views.view(Shape::Cube)),
            wgpu::BindingResource::TextureView(views.view(Shape::D2Array)),
            wgpu::BindingResource::Sampler(&sampler),
            dir_buffer.as_entire_binding(),
            out.as_entire_binding(),
            matrix_buffer.as_entire_binding(),
        ],
    );

    let mut encoder = gpu.encoder();
    for (k, group) in groups.iter().enumerate() {
        views.encode_layer(&mut encoder, k as u32, |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        });
    }
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&compute);
        pass.set_bind_group(0, &sample_group, &[]);
        pass.dispatch_workgroups(dirs.len() as u32, 1, 1);
    }
    let out = gpu.read_buffer(encoder, &out);

    // Half a texel of direction moves face_depth by well under this.
    let tolerance = 0.012;
    for (d, &[cube, array, k, z]) in dirs.iter().zip(out.as_chunks::<4>().0) {
        let (face, _) = hardware_cube(*d);
        let want = face_depth(*d);
        assert_eq!(k as usize, face, "{d}: sb_cube_face");
        assert!(z > 0.0 && z < 1.0, "{d}: depth {z}");
        assert!(
            (cube - want).abs() < tolerance,
            "{d}: cube {cube}, want {want}"
        );
        assert!(
            (array - want).abs() < tolerance,
            "{d}: array {array}, want {want}"
        );
        // The check means something: each in-face mirror reads differently.
        let (forward, up) = CUBE_FACES[face];
        let side = forward.cross(up);
        for axis in [side, up] {
            let along = d.dot(axis);
            if along.abs() > 0.1 {
                let mirror = face_depth(*d - axis * 2.0 * along);
                assert!((mirror - want).abs() > 3.0 * tolerance, "{d}: weak check");
            }
        }
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// CPU PCF on a `size`² map: nearest taps, clamped to edge, `LessEqual`.
fn cpu_pcf(map: &[f32], size: u32, coord: Vec3, side: u32, spread: f32, layer: bool) -> f32 {
    let uv = coord.truncate();
    let off_map = uv.min_element() < 0.0 || uv.max_element() > 1.0;
    if coord.z > 1.0 || (off_map && !layer) {
        return 1.0;
    }
    let n = side.max(1);
    let first = -0.5 * (n - 1) as f32;
    let step = spread / size as f32;
    let mut sum = 0.0;
    for j in 0..n {
        for i in 0..n {
            let mut tap = uv + (Vec2::new(i as f32, j as f32) + first) * step;
            if layer {
                tap = tap.clamp(Vec2::ZERO, Vec2::ONE);
            }
            let texel = |t: f32| ((t * size as f32).floor() as i32).clamp(0, size as i32 - 1);
            let stored = map[(texel(tap.y) * size as i32 + texel(tap.x)) as usize];
            if coord.z <= stored {
                sum += 1.0;
            }
        }
    }
    sum / (n * n) as f32
}

/// `sb_shadow_pcf` (2×2 and 3×3) and `sb_shadow_pcf_layer` (2×2) against a
/// CPU PCF over the same map read back, on and off the map.
#[test]
fn pcf_matches_cpu_reference() {
    let gpu = gpu_or_skip!();
    let size = 16;
    let views = DepthViews::new(
        &gpu.device,
        DepthViewsDesc::ortho("pcf test", size, 1, NO_BIAS),
        RULE,
    );
    let fill = gpu.module(&format!(
        "{FULLSCREEN}{}",
        r#"
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return fullscreen(i, 0.5);
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    let h = fract(sin(dot(floor(pos.xy), vec2<f32>(12.9898, 78.233))) * 43758.5453);
    return 0.2 + 0.6 * h;
}
"#
    ));
    let pipeline = gpu.depth_pipeline(&views, &fill, None, true);
    let mut encoder = gpu.encoder();
    views.encode_layer(&mut encoder, 0, |pass| {
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    });
    let map = gpu.read_depth(encoder, views.texture()).remove(0);

    // Taps land a fraction of a texel from any texel edge.
    let mut queries = Vec::new();
    for j in -2i32..18 {
        for i in -2..18 {
            let uv = Vec2::new(i as f32 + 0.8, j as f32 + 0.3) / size as f32;
            let h = ((i * 7 + j * 13).rem_euclid(29)) as f32 / 29.0;
            let depth = if (i + j) % 11 == 0 {
                1.2
            } else {
                0.15 + 0.7 * h
            };
            queries.push(uv.extend(depth));
        }
    }
    let layout = gpu.layout(&[
        DepthViews::texture_entry(0, wgpu::ShaderStages::COMPUTE, Shape::D2),
        DepthViews::texture_entry(1, wgpu::ShaderStages::COMPUTE, Shape::D2Array),
        comparison_sampler_entry(2, wgpu::ShaderStages::COMPUTE),
        storage_entry(3, true),
        storage_entry(4, false),
    ]);
    let module = gpu.shadow_module(
        r#"
@group(0) @binding(0) var map: texture_depth_2d;
@group(0) @binding(1) var layers: texture_depth_2d_array;
@group(0) @binding(2) var cmp: sampler_comparison;
@group(0) @binding(3) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;
@compute @workgroup_size(1) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = queries[id.x].xyz;
    out[id.x] = vec4<f32>(
        sb_shadow_pcf(map, cmp, c, 2u, 1.0),
        sb_shadow_pcf(map, cmp, c, 3u, 1.0),
        sb_shadow_pcf_layer(layers, cmp, c, 0u, 2u, 1.0),
        sb_shadow_pcf(map, cmp, c, 0u, 1.0),
    );
}
"#,
    );
    let compute = gpu.compute_pipeline(&module, &gpu.pipeline_layout(&layout));
    let query_data: Vec<f32> = queries
        .iter()
        .flat_map(|q| q.extend(0.0).to_array())
        .collect();
    let query_buffer = gpu.buffer(&query_data, wgpu::BufferUsages::STORAGE);
    let out = gpu.output(queries.len() * 4);
    let sampler = comparison_sampler(&gpu.device, wgpu::FilterMode::Nearest);
    let group = gpu.group(
        &layout,
        &[
            wgpu::BindingResource::TextureView(views.view(Shape::D2)),
            wgpu::BindingResource::TextureView(views.view(Shape::D2Array)),
            wgpu::BindingResource::Sampler(&sampler),
            query_buffer.as_entire_binding(),
            out.as_entire_binding(),
        ],
    );
    let mut encoder = gpu.encoder();
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&compute);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(queries.len() as u32, 1, 1);
    }
    let out = gpu.read_buffer(encoder, &out);

    let (mut partly, mut clamped) = (0, 0);
    for (q, got) in queries.iter().zip(out.as_chunks::<4>().0) {
        let want = Vec4::new(
            cpu_pcf(&map, size, *q, 2, 1.0, false),
            cpu_pcf(&map, size, *q, 3, 1.0, false),
            cpu_pcf(&map, size, *q, 2, 1.0, true),
            cpu_pcf(&map, size, *q, 1, 1.0, false),
        );
        let got = Vec4::from_array(*got);
        assert!(
            (got - want).abs().max_element() <= 1.0 / 255.0,
            "{q}: got {got}, want {want}"
        );
        partly += usize::from(want.x > 0.0 && want.x < 1.0);
        clamped += usize::from(want.x != want.z);
    }
    // The queries reach partial shadow and off-map clamping.
    assert!(
        partly > 50 && clamped > 10,
        "{partly} partial, {clamped} clamped"
    );
}

/// `copy_to_live` copies every layer; `encode_live_layer` draws over the
/// copy; layers never drawn read 1 from the first encode on.
#[test]
fn live_copy_covers_every_layer() {
    let gpu = gpu_or_skip!();
    let module = gpu.module(&format!(
        "{FULLSCREEN}{}",
        r#"
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32)
    -> @builtin(position) vec4<f32> {
    return fullscreen(i, 0.1 + 0.1 * f32(k));
}
"#
    ));
    let depth = |k: u32| 0.1 + 0.1 * k as f32;
    let size = 8;
    let near = |a: f32, b: f32| (a - b).abs() < 1e-6;

    // Ortho, three layers: draw 0 and 2 only.
    let mut desc = DepthViewsDesc::ortho("live test", size, 3, NO_BIAS);
    desc.live = true;
    let views = DepthViews::new(&gpu.device, desc, RULE);
    assert!(views.live_view(Shape::D2Array).is_some());
    let pipeline = gpu.depth_pipeline(&views, &module, None, false);
    let mut encoder = gpu.encoder();
    for layer in [0, 2] {
        views.encode_layer(&mut encoder, layer, |pass| {
            pass.set_pipeline(&pipeline);
            pass.draw(0..3, layer + 1..layer + 2);
        });
    }
    views.copy_to_live(&mut encoder);
    // Behind what was copied: nothing changes.
    views.encode_live_layer(&mut encoder, 0, |pass| {
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 8..9);
    });
    // In front, on the left half only.
    views.encode_live_layer(&mut encoder, 1, |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_scissor_rect(0, 0, size / 2, size);
        pass.draw(0..3, 0..1);
    });
    let cache = gpu.read_depth(encoder, views.texture());
    let live = gpu.read_depth(gpu.encoder(), &views.live.as_ref().unwrap().texture);
    for (layer, want) in [(0, depth(1)), (1, 1.0), (2, depth(3))] {
        assert!(cache[layer].iter().all(|&d| near(d, want)), "cache {layer}");
    }
    assert!(live[0].iter().all(|&d| near(d, depth(1))), "live 0");
    assert!(live[2].iter().all(|&d| near(d, depth(3))), "live 2");
    for (i, &d) in live[1].iter().enumerate() {
        let want = if i as u32 % size < size / 2 {
            depth(0)
        } else {
            1.0
        };
        assert!(near(d, want), "live 1 texel {i}: {d}, want {want}");
    }

    // Cube: all six faces reach the live map.
    let mut desc = DepthViewsDesc::cube("live cube test", size, NO_BIAS);
    desc.live = true;
    let views = DepthViews::new(&gpu.device, desc, RULE);
    assert!(views.live_view(Shape::Cube).is_some());
    let mut encoder = gpu.encoder();
    for layer in 0..6 {
        views.encode_layer(&mut encoder, layer, |pass| {
            pass.set_pipeline(&pipeline);
            pass.draw(0..3, layer + 1..layer + 2);
        });
    }
    views.copy_to_live(&mut encoder);
    let live = gpu.read_depth(encoder, &views.live.as_ref().unwrap().texture);
    for (layer, texels) in live.iter().enumerate() {
        let want = depth(layer as u32 + 1);
        assert!(texels.iter().all(|&d| near(d, want)), "live face {layer}");
    }
}

#[test]
fn views_follow_kind_and_layers() {
    let gpu = gpu_or_skip!();
    let one = DepthViews::new(
        &gpu.device,
        DepthViewsDesc::ortho("one", 4, 1, NO_BIAS),
        RULE,
    );
    one.view(Shape::D2);
    one.view(Shape::D2Array);
    assert!(one.live_view(Shape::D2).is_none());
    let cube = DepthViews::new(&gpu.device, DepthViewsDesc::cube("cube", 4, NO_BIAS), RULE);
    cube.view(Shape::Cube);
    cube.view(Shape::D2Array);
    let state = cube.depth_stencil();
    assert_eq!(state.format, DEPTH_FORMAT);
    assert_eq!(state.depth_compare, wgpu::CompareFunction::Less);
    assert!(state.depth_write_enabled);
    for (views, shape) in [(&one, Shape::Cube), (&cube, Shape::D2)] {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            views.view(shape);
        }));
        assert!(result.is_err(), "{shape:?} should panic");
    }
}

/// The cache state kept by `DepthViews` itself: stale until drawn and
/// marked, then following the rule; `encode_layer` always replaces a layer
/// (an uncached view drawn every frame); a layer past the last panics.
#[test]
fn cache_state_and_redraws() {
    let gpu = gpu_or_skip!();
    let rule = RedrawRule {
        eye_distance: Some(3.0),
        light_angle: Some(0.2),
    };
    let mut views = DepthViews::new(
        &gpu.device,
        DepthViewsDesc::ortho("cache test", 8, 2, NO_BIAS),
        rule,
    );
    let at = |key, x| CacheState {
        key: CacheKey(key),
        eye: Vec3::new(x, 0.0, 0.0),
        light: Vec3::Y,
    };
    assert!(views.stale(&at(1, 0.0)) && views.drawn().is_none());
    views.mark_drawn(at(1, 0.0));
    assert_eq!(views.drawn(), Some(&at(1, 0.0)));
    assert!(!views.stale(&at(1, 2.9)));
    assert!(views.stale(&at(1, 3.1)));
    assert!(views.stale(&at(2, 0.0)));
    views.set_rule(RedrawRule {
        eye_distance: None,
        ..rule
    });
    assert!(!views.stale(&at(1, 1e6)));
    views.invalidate();
    assert!(views.stale(&at(1, 0.0)));
    views.mark_drawn(at(1, 0.0));
    assert!(!views.stale(&at(1, 0.0)));

    // Redrawing a layer replaces it: nearer first, then farther only.
    let module = gpu.module(&format!(
        "{FULLSCREEN}{}",
        r#"
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32)
    -> @builtin(position) vec4<f32> {
    return fullscreen(i, 0.1 * f32(k));
}
"#
    ));
    let pipeline = gpu.depth_pipeline(&views, &module, None, false);
    let mut encoder = gpu.encoder();
    for instance in [3, 7] {
        views.encode_layer(&mut encoder, 1, |pass| {
            pass.set_pipeline(&pipeline);
            pass.draw(0..3, instance..instance + 1);
        });
    }
    let layers = gpu.read_depth(encoder, views.texture());
    assert!(layers[0].iter().all(|&d| d == 1.0), "layer 0 stays cleared");
    assert!(layers[1].iter().all(|&d| (d - 0.7).abs() < 1e-6), "layer 1");

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        views.encode_layer(&mut gpu.encoder(), 2, |_| {});
    }));
    assert!(result.is_err(), "layer 2 of 2 should panic");
}
