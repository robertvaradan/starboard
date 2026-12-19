//! Group 0 of particle shaders, and the camera basis the base keeps itself.
//!
//! Particle WGSL is written against the render core's group 0 (`sb_frame`,
//! `sb_lighting`, the view's game slots) and its hooks, and calls
//! `sb_fog(color, world, SB_PARTICLE)` and `sb_light(...)`. A [`Prelude`] is
//! the group-0 layout of a view and the WGSL its core composes for it (the
//! uniformity prefix, group 0, the view's game slots and the hooks): every
//! particle shader starts with that text.
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use starboard_render::{
    GameSlots,
    wgsl::{Hooks, Module, compose},
};

/// Group 0 as particle shaders see it: the layout of the view's frame bind
/// group and the WGSL composed before the particle library.
#[derive(Clone, Debug)]
pub struct Prelude {
    pub layout: wgpu::BindGroupLayout,
    /// What `starboard_render::wgsl::compose` gives for the view, with the
    /// library modules the particles ask for and no game source.
    pub wgsl: String,
    /// The same with the core's `Camera` module included (`sb_linear_depth`,
    /// `sb_depth_is_far`), for the draws that ask to be soft. A view's game
    /// slots and hooks are the same; only the module list differs, so
    /// draws that do not ask for it are untouched.
    pub camera_wgsl: String,
}
impl Prelude {
    /// The core's group 0 for a view: its frame layout and the composed text
    /// for the view's game slots, hooks and these library modules.
    pub fn for_view(
        frame_layout: &wgpu::BindGroupLayout,
        view_slots: &GameSlots,
        hooks: &Hooks,
        modules: &[Module],
    ) -> Self {
        let mut with_camera = modules.to_vec();
        with_camera.push(Module::Camera);
        Self {
            layout: frame_layout.clone(),
            wgsl: compose(view_slots, hooks, modules, ""),
            camera_wgsl: compose(view_slots, hooks, &with_camera, ""),
        }
    }
}

/// The camera's right, up and forward in world space: the first two
/// columns of the inverse view-projection, normalised, and their cross
/// product. Formulas and float order are those of the first explosion
/// renderer's frame block, so recipes that billboard can stay bit-identical
/// to it. `view_projection` is `projection * view`.
pub fn view_axes(view_projection: Mat4) -> [Vec3; 3] {
    let inverse = view_projection.inverse();
    let right = inverse.x_axis.truncate().normalize();
    let up = inverse.y_axis.truncate().normalize();
    [right, up, right.cross(up)]
}

/// `SbViewAxes` as WGSL lays it out (uniform, 48 bytes), at group 1
/// binding 4: what `sb_view_right()`, `sb_view_up()` and `sb_view_forward()`
/// read.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuViewAxes {
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub forward: [f32; 4],
}
impl GpuViewAxes {
    pub fn new(view_projection: Mat4) -> Self {
        let [right, up, forward] = view_axes(view_projection);
        Self {
            right: right.extend(0.0).to_array(),
            up: up.extend(0.0).to_array(),
            forward: forward.extend(0.0).to_array(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_axes_block_is_the_size_the_wgsl_declares() {
        assert_eq!(size_of::<GpuViewAxes>(), 48);
    }

    #[test]
    fn camera_axes_follow_the_view() {
        // A camera at the origin looking down -Z with +Y up: right is +X.
        let view = Mat4::look_to_rh(Vec3::ZERO, -Vec3::Z, Vec3::Y);
        let projection = Mat4::perspective_infinite_reverse_rh(1.0, 1.5, 0.1);
        let [right, up, forward] = view_axes(projection * view);
        assert!((right - Vec3::X).length() < 1e-5, "{right}");
        assert!((up - Vec3::Y).length() < 1e-5, "{up}");
        assert!((forward - Vec3::Z).length() < 1e-5, "{forward}");
    }
}
