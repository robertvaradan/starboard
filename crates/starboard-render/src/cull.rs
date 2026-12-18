//! Culling over data the game supplies. There is no scene graph.
use crate::DepthConvention;
use glam::{Mat4, Vec3, Vec4};

/// The six planes of a view, inward-facing; with an infinite far plane the
/// far plane accepts everything.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frustum {
    pub planes: [Vec4; 6],
}
impl Frustum {
    pub fn new(view_projection: Mat4, depth: DepthConvention) -> Self {
        // Gribb-Hartmann on the rows of the matrix; clip depth is 0..1.
        let (r0, r1, r2, r3) = (
            view_projection.row(0),
            view_projection.row(1),
            view_projection.row(2),
            view_projection.row(3),
        );
        let (near, far) = match depth {
            DepthConvention::Standard { .. } => (r2, r3 - r2),
            // Depth 1 is the near plane; the infinite far plane is `r2`,
            // whose normal is zero and whose offset is positive: it passes
            // everything.
            DepthConvention::ReverseZInfinite { .. } => (r3 - r2, r2),
        };
        let planes = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, near, far].map(|plane| {
            let length = plane.truncate().length();
            if length > 1e-12 {
                plane / length
            } else {
                plane
            }
        });
        Self { planes }
    }
    /// True when any part of the sphere may be inside.
    pub fn sphere(&self, center: Vec3, radius: f32) -> bool {
        self.planes
            .iter()
            .all(|plane| plane.truncate().dot(center) + plane.w >= -radius)
    }
    /// True when any part of the box may be inside.
    pub fn aabb(&self, min: Vec3, max: Vec3) -> bool {
        self.planes.iter().all(|plane| {
            let normal = plane.truncate();
            let corner = Vec3::select(normal.cmpge(Vec3::ZERO), max, min);
            normal.dot(corner) + plane.w >= 0.0
        })
    }
}

/// Within `reach` of `eye`, counting the sphere's radius.
pub fn within(eye: Vec3, center: Vec3, radius: f32, reach: f32) -> bool {
    center.distance(eye) - radius <= reach
}

/// Indices of the spheres to draw: in the frustum, and within `reach`
/// unless `exempt` (e.g. glows seen through fog). Appends to `out`.
pub fn visible_spheres(
    frustum: &Frustum,
    eye: Vec3,
    reach: f32,
    spheres: &[(Vec3, f32)],
    exempt: impl Fn(usize) -> bool,
    out: &mut Vec<u32>,
) {
    for (i, &(center, radius)) in spheres.iter().enumerate() {
        if frustum.sphere(center, radius) && (exempt(i) || within(eye, center, radius, reach)) {
            out.push(i as u32);
        }
    }
}
