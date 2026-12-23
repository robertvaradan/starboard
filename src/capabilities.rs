//! What the running device can do, for code that must pick a path: the
//! render crates and games. On the web starboard uses WebGPU where the
//! browser has it and WebGL2 otherwise; WebGL2 has no compute, no storage
//! buffers, no timestamps and fewer shader bindings.
//!
//! ```ignore
//! // With the adapter (eframe's render state has it): exact everywhere.
//! let caps = Capabilities::from_device(&state.adapter, &state.device);
//! // From the device alone: exact in browsers, see `from_limits`.
//! let caps = Capabilities::from_limits(&device);
//! if !caps.compute { /* draw without particles */ }
//! ```

/// What a device can do. Fields may be added; a value can be changed (to
/// test a fallback path) but not built from scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Capabilities {
    /// The API the device draws through: `BrowserWebGpu`, `Gl` (WebGL2 in a
    /// browser), `Vulkan`, `Metal` or `Dx12`. `None` only when a native
    /// device was looked at without its adapter and does not look like GL.
    pub backend: Option<wgpu::Backend>,
    /// Compute pipelines and storage buffers are available.
    pub compute: bool,
    /// Timestamp queries are available (the device was made with
    /// `Features::TIMESTAMP_QUERY`), so GPU timers work. Never on GL.
    pub timestamps: bool,
    /// `Rgba16Float` can be rendered to and sampled with filtering. WebGPU
    /// guarantees it; WebGL2 needs `EXT_color_buffer_float` (or the
    /// half-float variant).
    pub float_targets: bool,
    /// Sampled textures one shader stage may bind (16 on WebGL2).
    pub max_sampled_textures_per_shader_stage: u32,
    /// Samplers one shader stage may bind (16 on WebGL2).
    pub max_samplers_per_shader_stage: u32,
    /// Uniform buffers one shader stage may bind (11 on WebGL2).
    pub max_uniform_buffers_per_shader_stage: u32,
}

impl Capabilities {
    /// What `device`, made from `adapter`, can do. Exact on every backend.
    pub fn from_device(adapter: &wgpu::Adapter, device: &wgpu::Device) -> Self {
        let backend = adapter.get_info().backend;
        let rgba16f = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba16Float);
        let float_targets = rgba16f
            .allowed_usages
            .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
            && rgba16f
                .flags
                .contains(wgpu::TextureFormatFeatureFlags::FILTERABLE);
        Self::new(device, Some(backend), float_targets)
    }

    /// What can be told from the device alone. A device without storage
    /// buffers is taken to be GL: WebGPU always has them, so in a browser
    /// this is exact. A native GL device is recognised only when it was made
    /// with `wgpu::Limits::downlevel_webgl2_defaults` (or other limits
    /// without storage buffers); use [`Self::from_device`] otherwise.
    pub fn from_limits(device: &wgpu::Device) -> Self {
        let gl = device.limits().max_storage_buffers_per_shader_stage == 0;
        let backend = if gl {
            Some(wgpu::Backend::Gl)
        } else if cfg!(target_arch = "wasm32") {
            Some(wgpu::Backend::BrowserWebGpu)
        } else {
            None
        };
        // On GL wgpu checks formats against the adapter as the texture is
        // made, and reports at once.
        let float_targets = !gl || renders_rgba16f(device);
        Self::new(device, backend, float_targets)
    }

    fn new(device: &wgpu::Device, backend: Option<wgpu::Backend>, float_targets: bool) -> Self {
        let limits = device.limits();
        Self {
            backend,
            compute: limits.max_storage_buffers_per_shader_stage > 0
                && limits.max_compute_invocations_per_workgroup > 0,
            timestamps: backend != Some(wgpu::Backend::Gl)
                && device.features().contains(wgpu::Features::TIMESTAMP_QUERY),
            float_targets,
            max_sampled_textures_per_shader_stage: limits.max_sampled_textures_per_shader_stage,
            max_samplers_per_shader_stage: limits.max_samplers_per_shader_stage,
            max_uniform_buffers_per_shader_stage: limits.max_uniform_buffers_per_shader_stage,
        }
    }

    /// Drawing through OpenGL, which in a browser is WebGL2.
    pub fn is_gl(&self) -> bool {
        self.backend == Some(wgpu::Backend::Gl)
    }
}

fn renders_rgba16f(device: &wgpu::Device) -> bool {
    use std::future::Future;
    use std::task::{Context, Poll, Waker};
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("starboard Rgba16Float probe"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let mut scope = std::pin::pin!(device.pop_error_scope());
    !matches!(
        scope.as_mut().poll(&mut Context::from_waker(Waker::noop())),
        Poll::Ready(Some(_))
    )
}
