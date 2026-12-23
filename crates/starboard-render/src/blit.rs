//! Fullscreen-draw copies for the GL backend only, where
//! `copy_texture_to_texture` can copy neither depth nor between sRGB and
//! plain views. WebGPU and the native APIs never use these.
//!
//! Depth is read as an unfilterable float texture (naga cannot translate
//! `textureLoad` on a depth texture to GLSL), and always through a nearest
//! sampler: WebGL2 takes a depth texture without one for incomplete and reads
//! 0 from it, which `textureLoad` (no sampler) would run into. Desktop GL
//! does not, so only a browser shows it.

/// The scene depth's format on GL.
pub(crate) const SCENE_DEPTH_GL: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// A triangle over the whole target. Vertex `3 * layer + corner`, so one
/// draw per layer needs no uniform and no instance offset.
const VERTEX: &str = r#"
struct Out {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat, either) layer: u32,
};
@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
    let corner = i % 3u;
    let p = vec2<f32>(f32((corner << 1u) & 2u), f32(corner & 2u));
    var out: Out;
    out.position = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    out.layer = i / 3u;
    return out;
}
"#;

#[cfg(feature = "shadows")]
const DEPTH_2D: &str = r#"
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var nearest: sampler;
@fragment
fn fs(at: Out) -> @builtin(frag_depth) f32 {
    let uv = at.position.xy / vec2<f32>(textureDimensions(source));
    return textureSampleLevel(source, nearest, uv, 0.0).x;
}
"#;

/// [`DEPTH_2D`] into a colour target: the scene depth as GL hands it out.
const DEPTH_2D_COLOR: &str = r#"
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var nearest: sampler;
@fragment
fn fs(at: Out) -> @location(0) vec4<f32> {
    let uv = at.position.xy / vec2<f32>(textureDimensions(source));
    return vec4<f32>(textureSampleLevel(source, nearest, uv, 0.0).x, 0.0, 0.0, 1.0);
}
"#;

#[cfg(feature = "shadows")]
const DEPTH_ARRAY: &str = r#"
@group(0) @binding(0) var source: texture_2d_array<f32>;
@group(0) @binding(1) var nearest: sampler;
@fragment
fn fs(at: Out) -> @builtin(frag_depth) f32 {
    let uv = at.position.xy / vec2<f32>(textureDimensions(source));
    return textureSampleLevel(source, nearest, uv, i32(at.layer), 0.0).x;
}
"#;

/// A cube cannot be read with `textureLoad`, so each texel of face `layer`
/// is sampled at its own centre (nearest), along the direction the cube
/// lookup maps to it.
#[cfg(feature = "shadows")]
const DEPTH_CUBE: &str = r#"
@group(0) @binding(0) var source: texture_cube<f32>;
@group(0) @binding(1) var nearest: sampler;
@fragment
fn fs(at: Out) -> @builtin(frag_depth) f32 {
    let size = vec2<f32>(textureDimensions(source));
    let st = at.position.xy / size * 2.0 - 1.0;
    var d = vec3<f32>(1.0, -st.y, -st.x);
    switch at.layer {
        case 1u: { d = vec3<f32>(-1.0, -st.y, st.x); }
        case 2u: { d = vec3<f32>(st.x, 1.0, st.y); }
        case 3u: { d = vec3<f32>(st.x, -1.0, -st.y); }
        case 4u: { d = vec3<f32>(st.x, -st.y, 1.0); }
        case 5u: { d = vec3<f32>(-st.x, -st.y, -1.0); }
        default: {}
    }
    return textureSampleLevel(source, nearest, d, 0.0).x;
}
"#;

/// The source is an sRGB view (read as linear); the target stores the bytes
/// as they are, so the curve is applied again.
const COLOR_ENCODE: &str = r#"
@group(0) @binding(0) var source: texture_2d<f32>;
@fragment
fn fs(at: Out) -> @location(0) vec4<f32> {
    let c = textureLoad(source, vec2<i32>(at.position.xy), 0);
    let low = c.rgb * 12.92;
    let high = 1.055 * pow(c.rgb, vec3<f32>(1.0 / 2.4)) - 0.055;
    return vec4<f32>(select(high, low, c.rgb <= vec3<f32>(0.0031308)), c.a);
}
"#;

/// The source holds display bytes; the sRGB target encodes what it is given,
/// so the curve is undone first.
const COLOR_DECODE: &str = r#"
@group(0) @binding(0) var source: texture_2d<f32>;
@fragment
fn fs(at: Out) -> @location(0) vec4<f32> {
    let c = textureLoad(source, vec2<i32>(at.position.xy), 0);
    let low = c.rgb / 12.92;
    let high = pow((c.rgb + 0.055) / 1.055, vec3<f32>(2.4));
    return vec4<f32>(select(high, low, c.rgb <= vec3<f32>(0.04045)), c.a);
}
"#;

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) fn shader_sources() -> Vec<(&'static str, String)> {
    [
        #[cfg(feature = "shadows")]
        ("depth 2d", DEPTH_2D),
        ("scene depth", DEPTH_2D_COLOR),
        #[cfg(feature = "shadows")]
        ("depth array", DEPTH_ARRAY),
        #[cfg(feature = "shadows")]
        ("depth cube", DEPTH_CUBE),
        ("color encode", COLOR_ENCODE),
        ("color decode", COLOR_DECODE),
    ]
    .map(|(name, fragment)| (name, format!("{VERTEX}{fragment}")))
    .into()
}

fn texture_entry(
    binding: u32,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

/// One pipeline that reads a texture (group 0 binding 0) and draws it.
pub(crate) struct Blit {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    /// The depth variants' non-filtering sampler (binding 1).
    sampler: Option<wgpu::Sampler>,
}

/// What a [`Blit`] writes.
enum Target {
    Color(wgpu::TextureFormat),
    #[cfg(feature = "shadows")]
    Depth(wgpu::TextureFormat),
}

impl Blit {
    fn new(
        device: &wgpu::Device,
        label: &str,
        fragment: &str,
        dimension: wgpu::TextureViewDimension,
        target: Target,
    ) -> Self {
        let sampled = fragment.contains("var nearest");
        let mut entries = vec![texture_entry(0, dimension)];
        if sampled {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                count: None,
            });
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &entries,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(format!("{VERTEX}{fragment}").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let color;
        let (targets, depth_stencil): (&[_], _) = match target {
            Target::Color(format) => {
                color = [Some(format.into())];
                (&color, None)
            }
            #[cfg(feature = "shadows")]
            Target::Depth(format) => (
                &[],
                Some(wgpu::DepthStencilState {
                    format,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Always,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
            ),
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                targets,
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let sampler = sampled.then(|| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                ..Default::default()
            })
        });
        Self {
            pipeline,
            layout,
            sampler,
        }
    }

    /// Copies a single-sample depth texture into a depth attachment.
    #[cfg(feature = "shadows")]
    pub fn depth(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        Self::new(
            device,
            "starboard depth copy",
            DEPTH_2D,
            wgpu::TextureViewDimension::D2,
            Target::Depth(format),
        )
    }

    /// Writes a single-sample depth texture into the `R32Float` texture GL
    /// hands out as the scene depth.
    pub fn scene_depth(device: &wgpu::Device) -> Self {
        Self::new(
            device,
            "starboard scene depth copy",
            DEPTH_2D_COLOR,
            wgpu::TextureViewDimension::D2,
            Target::Color(SCENE_DEPTH_GL),
        )
    }

    /// Copies layers of a depth array, or faces of a depth cube.
    #[cfg(feature = "shadows")]
    pub fn depth_layers(device: &wgpu::Device, format: wgpu::TextureFormat, cube: bool) -> Self {
        let (fragment, dimension) = if cube {
            (DEPTH_CUBE, wgpu::TextureViewDimension::Cube)
        } else {
            (DEPTH_ARRAY, wgpu::TextureViewDimension::D2Array)
        };
        Self::new(
            device,
            "starboard depth layer copy",
            fragment,
            dimension,
            Target::Depth(format),
        )
    }

    /// Copies a picture into a view of the other sRGB-ness, keeping the
    /// stored bytes.
    pub fn color(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let fragment = if format.is_srgb() {
            COLOR_DECODE
        } else {
            COLOR_ENCODE
        };
        Self::new(
            device,
            "starboard colour copy",
            fragment,
            wgpu::TextureViewDimension::D2,
            Target::Color(format),
        )
    }

    pub fn bind(&self, device: &wgpu::Device, source: &wgpu::TextureView) -> wgpu::BindGroup {
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(source),
        }];
        if let Some(sampler) = &self.sampler {
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            });
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("starboard copy"),
            layout: &self.layout,
            entries: &entries,
        })
    }

    /// Draws `group`'s source (layer `layer` of it) over all of `target`.
    pub fn run(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        group: &wgpu::BindGroup,
        layer: u32,
        target: &wgpu::TextureView,
        depth: bool,
    ) {
        let color = [(!depth).then_some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })];
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("starboard copy"),
            color_attachments: if depth { &[] } else { &color },
            depth_stencil_attachment: depth.then_some(wgpu::RenderPassDepthStencilAttachment {
                view: target,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(3 * layer..3 * layer + 3, 0..1);
    }
}
