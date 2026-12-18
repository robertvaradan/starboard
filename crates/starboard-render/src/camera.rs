//! Camera maths for either depth convention. No camera controller: orbit,
//! fly and first-person cameras stay in the games until both share one.
use crate::DepthConvention;
use glam::{Mat4, Vec2, Vec3, Vec4};

/// Right-handed view looking from `eye` along `forward`.
pub fn look_to(eye: Vec3, forward: Vec3, up: Vec3) -> Mat4 {
    Mat4::look_to_rh(eye, forward, up)
}

/// Vertical field of view giving `horizontal` (radians) at this aspect.
pub fn vertical_fov(horizontal: f32, aspect: f32) -> f32 {
    2.0 * ((horizontal * 0.5).tan() / aspect).atan()
}

/// World point to screen uv in [0, 1] (y down); None behind the eye.
pub fn project(view_projection: Mat4, world: Vec3) -> Option<Vec2> {
    let clip = view_projection * world.extend(1.0);
    if clip.w <= 0.0 {
        return None;
    }
    let ndc = clip.truncate().truncate() / clip.w;
    Some(Vec2::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5))
}

/// World-space ray through screen uv (y down): origin and unit direction.
pub fn ray(view_projection: Mat4, depth: DepthConvention, uv: Vec2) -> (Vec3, Vec3) {
    let inverse = view_projection.inverse();
    let unproject = |z: f32| {
        let p = inverse * Vec4::new(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
        p.truncate() / p.w
    };
    // The near plane, and depth 0.5, which is finite in either convention
    // (an infinite far plane has no finite point at the far end).
    let near = match depth {
        DepthConvention::ReverseZInfinite { .. } => 1.0,
        DepthConvention::Standard { .. } => 0.0,
    };
    let origin = unproject(near);
    (origin, (unproject(0.5) - origin).normalize())
}

/// Double-sided ray–triangle hit: distance and barycentric weights.
pub fn ray_triangle(origin: Vec3, direction: Vec3, triangle: [Vec3; 3]) -> Option<(f32, Vec3)> {
    // Moeller-Trumbore.
    let edge1 = triangle[1] - triangle[0];
    let edge2 = triangle[2] - triangle[0];
    let p = direction.cross(edge2);
    let det = edge1.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let from = origin - triangle[0];
    let u = from.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = from.cross(edge1);
    let v = direction.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = edge2.dot(q) * inv;
    (t >= 0.0).then_some((t, Vec3::new(1.0 - u - v, u, v)))
}
