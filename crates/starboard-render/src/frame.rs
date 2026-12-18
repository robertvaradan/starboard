//! Group 0 of a view: starboard's uniform blocks, in the layout the WGSL in
//! [`crate::wgsl`] declares, plus the layout entries the view builds its
//! bind group layout from.
use crate::view::{DepthConvention, FrameInput, ViewCamera};
use crate::wgsl::FrameLighting;
use bytemuck::{Pod, Zeroable};

/// Binding of `sb_frame`.
pub const BINDING_FRAME: u32 = 0;
/// Binding of `sb_lighting`.
pub const BINDING_LIGHTING: u32 = 1;
/// Binding of `sb_fog_params` (`fog` feature only).
pub const BINDING_FOG: u32 = 2;

/// `SbFrame` as WGSL lays it out (uniform, 320 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SbFrame {
    pub view: [[f32; 4]; 4],
    pub projection: [[f32; 4]; 4],
    pub view_projection: [[f32; 4]; 4],
    pub inverse_view_projection: [[f32; 4]; 4],
    /// Eye xyz, time in seconds.
    pub eye_time: [f32; 4],
    /// Width, height, 1/width, 1/height of the view's targets.
    pub viewport: [f32; 4],
    /// Near, far (0 when infinite), [`DepthConvention::wgsl_id`], 0.
    pub depth: [f32; 4],
    /// Frame number (low 32 bits), sample count, 0, 0.
    pub frame: [u32; 4],
}
impl SbFrame {
    pub fn new(
        camera: &ViewCamera,
        convention: DepthConvention,
        size: [u32; 2],
        samples: u32,
        input: &FrameInput,
    ) -> Self {
        let view_projection = camera.projection * camera.view;
        let (near, far) = match convention {
            DepthConvention::ReverseZInfinite { near } => (near, 0.0),
            DepthConvention::Standard { near, far } => (near, far),
        };
        let (w, h) = (size[0].max(1) as f32, size[1].max(1) as f32);
        Self {
            view: camera.view.to_cols_array_2d(),
            projection: camera.projection.to_cols_array_2d(),
            view_projection: view_projection.to_cols_array_2d(),
            inverse_view_projection: view_projection.inverse().to_cols_array_2d(),
            eye_time: [camera.eye.x, camera.eye.y, camera.eye.z, input.time],
            viewport: [w, h, 1.0 / w, 1.0 / h],
            depth: [near, far, convention.wgsl_id() as f32, 0.0],
            frame: [input.frame as u32, samples, 0, 0],
        }
    }
}

/// `SbLighting` as WGSL lays it out (uniform, 48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SbLighting {
    pub sun_direction: [f32; 4],
    pub sun_color: [f32; 4],
    pub ambient: [f32; 4],
}
impl From<&FrameLighting> for SbLighting {
    fn from(l: &FrameLighting) -> Self {
        let direction = l.sun_direction.normalize_or_zero();
        Self {
            sun_direction: direction.extend(0.0).into(),
            sun_color: l.sun_color.extend(0.0).into(),
            ambient: l.ambient.extend(0.0).into(),
        }
    }
}

fn uniform<T>(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX
            | wgpu::ShaderStages::FRAGMENT
            | wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size_of::<T>() as u64),
        },
        count: None,
    }
}

/// Starboard's entries of group 0 (bindings 0..16 in use).
pub(crate) fn starboard_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    #[allow(unused_mut)] // the fog entry is optional
    let mut entries = vec![
        uniform::<SbFrame>(BINDING_FRAME),
        uniform::<SbLighting>(BINDING_LIGHTING),
    ];
    #[cfg(feature = "fog")]
    entries.push(uniform::<crate::fog::SbFog>(BINDING_FOG));
    entries
}
