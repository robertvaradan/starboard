//! A CPU mirror of the trajectory functions in `sb_drift`, `sb_landing` and
//! `sb_flight`, with the same expressions in the same order.
//!
//! It exists for tests: a game proving its recipes against this base, or
//! this crate proving the WGSL. Operations that are exact in IEEE `f32`
//! (add, subtract, multiply, divide, `min`, `max`) agree with the GPU bit
//! for bit as long as the compiler does not fuse a multiply and an add;
//! `exp`, `log` and `sqrt` are implemented by the GPU's own maths library
//! and can differ from this machine's in the last bits.
use glam::Vec3;

pub const GRAVITY: f32 = 9.8;
/// `SB_NO_GROUND` in WGSL: a ground at or below this is free flight.
pub const NO_GROUND: f32 = -3.0e38;

/// Linear air drag.
pub fn drift(p0: Vec3, v0: Vec3, drag: f32, t: f32) -> Vec3 {
    let terminal = Vec3::new(0.0, -GRAVITY / drag, 0.0);
    p0 + terminal * t + (v0 - terminal) * (1.0 - (-drag * t).exp()) / drag
}

pub fn drift_velocity(v0: Vec3, drag: f32, t: f32) -> Vec3 {
    let terminal = Vec3::new(0.0, -GRAVITY / drag, 0.0);
    terminal + (v0 - terminal) * (-drag * t).exp()
}

/// When the falling arc reaches `ground` (Newton's method from past the apex).
pub fn landing(p0: Vec3, v0: Vec3, drag: f32, ground: f32) -> f32 {
    let g = GRAVITY / drag;
    // WGSL `select` evaluates both sides; so does this.
    let apex_if_rising = ((v0.y + g) / g).ln() / drag;
    let apex = if v0.y > 0.0 { apex_if_rising } else { 0.0 };
    let vy = v0.y.max(0.0);
    let mut t = ((vy + (vy * vy + 2.0 * GRAVITY * (p0.y - ground).max(0.0)).sqrt()) / GRAVITY)
        .max(apex + 0.001);
    for _ in 0..10 {
        t -= (drift(p0, v0, drag, t).y - ground) / drift_velocity(v0, drag, t).y.min(-1e-3);
    }
    t.max(0.0)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flight {
    pub p: Vec3,
    /// Seconds since coming to rest, or -1 while airborne.
    pub landed: f32,
}

/// A thrown particle: one damped bounce off `ground`, then rest.
pub fn flight(p0: Vec3, v0: Vec3, drag: f32, restitution: f32, ground: f32, t: f32) -> Flight {
    let mut f = Flight {
        p: Vec3::ZERO,
        landed: -1.0,
    };
    let time = t.max(0.0);
    if ground <= NO_GROUND {
        f.p = drift(p0, v0, drag, time);
        return f;
    }
    let start = Vec3::new(p0.x, p0.y.max(ground), p0.z);
    let first = landing(start, v0, drag, ground);
    if time < first {
        f.p = drift(start, v0, drag, time);
        return f;
    }
    let hit = drift(start, v0, drag, first);
    let impact = drift_velocity(v0, drag, first);
    let bounce = Vec3::new(impact.x * 0.45, -impact.y * restitution, impact.z * 0.45);
    let after = time - first;
    f.p = hit;
    f.landed = after;
    if bounce.y > 0.3 {
        let second = landing(hit, bounce, drag, ground);
        if after < second {
            f.p = drift(hit, bounce, drag, after);
            f.p.y = f.p.y.max(ground);
            f.landed = -1.0;
            return f;
        }
        f.p = drift(hit, bounce, drag, second);
        f.landed = after - second;
    }
    f.p.y = ground;
    f
}

/// How visible a soft particle is: 0 at the surface it meets (or behind
/// it), rising linearly to 1 at `fade` metres in front of it. The CPU mirror
/// of the WGSL `sb_soft_fade`; both depths are view depths in metres (the
/// core's `sb_linear_depth`), `fade` is above zero.
pub fn soft_fade(particle_depth: f32, scene_depth: f32, fade: f32) -> f32 {
    ((scene_depth - particle_depth) / fade).clamp(0.0, 1.0)
}

/// The core's `sb_linear_depth` for `DepthConvention::Standard`: the view
/// distance of a depth-buffer value.
pub fn linear_depth_standard(depth: f32, near: f32, far: f32) -> f32 {
    near * far / (far - depth * (far - near)).max(1e-30)
}

/// The depth-buffer value of a view distance, `Standard` convention (the
/// inverse of [`linear_depth_standard`]).
pub fn depth_standard(linear: f32, near: f32, far: f32) -> f32 {
    (far - near * far / linear) / (far - near)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_flight_is_drift() {
        let (p0, v0) = (Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 5.0, 6.0));
        let f = flight(p0, v0, 0.5, 0.3, NO_GROUND, 1.25);
        assert_eq!(f.p, drift(p0, v0, 0.5, 1.25));
        assert_eq!(f.landed, -1.0);
        // Negative times clamp to the start.
        assert_eq!(flight(p0, v0, 0.5, 0.3, NO_GROUND, -3.0).p, p0);
    }

    #[test]
    fn bounces_once_then_rests_on_the_plane() {
        let (p0, v0) = (Vec3::new(0.0, 3.0, 0.0), Vec3::new(2.0, 1.0, 0.0));
        let ground = 0.5;
        let first = landing(p0, v0, 0.2, ground);
        assert!(first > 0.0 && drift(p0, v0, 0.2, first).y - ground < 1e-3);
        let before = flight(p0, v0, 0.2, 0.5, ground, first * 0.5);
        assert!(before.landed < 0.0 && before.p.y > ground);
        let bouncing = flight(p0, v0, 0.2, 0.5, ground, first + 0.1);
        assert!(bouncing.landed < 0.0, "rising off the bounce");
        assert!(bouncing.p.y >= ground);
        let rest = flight(p0, v0, 0.2, 0.5, ground, first + 30.0);
        assert!(rest.landed > 0.0);
        assert_eq!(rest.p.y, ground);
        // Resting particles keep their horizontal position.
        let later = flight(p0, v0, 0.2, 0.5, ground, first + 60.0);
        assert_eq!(rest.p.x, later.p.x);
        assert!((later.landed - rest.landed - 30.0).abs() < 1e-3);
    }

    #[test]
    fn a_start_below_the_plane_is_lifted_onto_it() {
        let f = flight(Vec3::new(0.0, -2.0, 0.0), Vec3::ZERO, 1.0, 0.3, 1.0, 100.0);
        assert_eq!(f.p.y, 1.0);
        assert!(f.landed > 0.0);
    }

    #[test]
    fn soft_fade_ramps_between_the_surface_and_the_distance() {
        assert_eq!(soft_fade(4.0, 4.0, 0.5), 0.0, "at the surface");
        assert_eq!(soft_fade(5.0, 4.0, 0.5), 0.0, "behind it");
        assert_eq!(soft_fade(3.5, 4.0, 0.5), 1.0, "a fade distance in front");
        assert_eq!(soft_fade(1.0, 4.0, 0.5), 1.0, "far in front");
        assert_eq!(soft_fade(3.75, 4.0, 0.5), 0.5);
        assert_eq!(soft_fade(0.0, f32::MAX, 0.5), 1.0, "nothing behind it");
        let ramp: Vec<f32> = (0..9)
            .map(|i| soft_fade(3.5 + i as f32 * 0.0625, 4.0, 0.5))
            .collect();
        assert!(ramp.windows(2).all(|w| w[1] <= w[0]), "{ramp:?}");
    }

    #[test]
    fn standard_depth_round_trips_through_the_view_distance() {
        for metres in [0.1f32, 1.0, 4.0, 37.5, 900.0] {
            let d = depth_standard(metres, 0.05, 1000.0);
            let back = linear_depth_standard(d, 0.05, 1000.0);
            assert!(
                (back - metres).abs() <= metres * 1e-3,
                "{metres} -> {d} -> {back}"
            );
        }
    }
}
