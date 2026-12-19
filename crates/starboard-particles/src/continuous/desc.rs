//! What a game says about an emitter, and the checks on it.
//!
//! Everything here is plain Rust: no GPU, testable on its own.
use anyhow::{Result, bail, ensure};
use glam::{Vec3, Vec4};
use starboard_render::wgsl::{GAME_KINDS, SB_PARTICLE};

/// Where particles appear, in emitter space (placed by the emitter's
/// position and orientation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Point,
    /// In the XZ plane, centred.
    Disc {
        radius: f32,
    },
    /// Centred.
    Box {
        half_extents: Vec3,
    },
    /// Along X, centred.
    Line {
        length: f32,
    },
}

/// Particles per second.
#[derive(Clone, Debug, PartialEq)]
pub enum Rate {
    Constant(f32),
    /// (time in seconds, rate) keys, linear between, held past the ends;
    /// repeated every `period` seconds when given. Simulated mode only.
    ///
    /// Times rise strictly (a hard switch is two keys a millisecond apart).
    /// With a period, the keys lie within `0..=period`; the rate at the end
    /// of a period holds until the next begins.
    Keys {
        keys: Vec<(f32, f32)>,
        period: Option<f32>,
    },
}

impl Rate {
    /// The rate at `time` seconds (the game's clock).
    pub fn rate_at(&self, time: f64) -> f64 {
        match self {
            Rate::Constant(rate) => f64::from(*rate),
            Rate::Keys { keys, period } => {
                let t = match period {
                    Some(p) => time.rem_euclid(f64::from(*p)),
                    None => time,
                };
                keys_rate(keys, t)
            }
        }
    }

    /// Particles due between `from` and `to` (`from <= to`, seconds on the
    /// game's clock): the area under the rate. Zero for an empty interval.
    pub fn integral(&self, from: f64, to: f64) -> f64 {
        if to.partial_cmp(&from) != Some(std::cmp::Ordering::Greater) {
            return 0.0;
        }
        match self {
            Rate::Constant(rate) => f64::from(*rate) * (to - from),
            Rate::Keys { keys, period } => match period {
                None => keys_antiderivative(keys, to) - keys_antiderivative(keys, from),
                Some(p) => {
                    let p = f64::from(*p);
                    let per_period = keys_antiderivative(keys, p) - keys_antiderivative(keys, 0.0);
                    let at = |t: f64| {
                        let n = (t / p).floor();
                        // `t - n p` can land a hair outside 0..p by rounding.
                        let inside = (t - n * p).clamp(0.0, p);
                        n * per_period + keys_antiderivative(keys, inside)
                            - keys_antiderivative(keys, 0.0)
                    };
                    at(to) - at(from)
                }
            },
        }
    }

    /// Checks the rate is usable: finite and not negative, keys rising,
    /// within the period.
    pub fn validate(&self) -> Result<()> {
        match self {
            Rate::Constant(rate) => {
                ensure!(
                    rate.is_finite() && *rate >= 0.0,
                    "A rate of {rate} particles per second (must be finite and not negative)"
                );
            }
            Rate::Keys { keys, period } => {
                ensure!(!keys.is_empty(), "A keyed rate needs at least one key");
                for (i, &(time, rate)) in keys.iter().enumerate() {
                    ensure!(
                        time.is_finite() && rate.is_finite() && rate >= 0.0,
                        "Rate key {i} is ({time}, {rate}): finite times and rates not below 0"
                    );
                    if i > 0 {
                        ensure!(
                            time > keys[i - 1].0,
                            "Rate key times must rise strictly (key {i}: {time} after {})",
                            keys[i - 1].0
                        );
                    }
                }
                if let Some(period) = period {
                    ensure!(
                        period.is_finite() && *period > 0.0,
                        "A rate period of {period} s (must be above 0)"
                    );
                    ensure!(
                        keys[0].0 >= 0.0 && keys[keys.len() - 1].0 <= *period,
                        "Periodic rate keys must lie within 0..={period} s"
                    );
                }
            }
        }
        Ok(())
    }
}

/// Linear between keys, held before the first and after the last.
fn keys_rate(keys: &[(f32, f32)], t: f64) -> f64 {
    let (first, last) = (keys[0], keys[keys.len() - 1]);
    if t <= f64::from(first.0) {
        return f64::from(first.1);
    }
    for pair in keys.windows(2) {
        let ((t0, r0), (t1, r1)) = (pair[0], pair[1]);
        if t <= f64::from(t1) {
            let f = (t - f64::from(t0)) / f64::from(t1 - t0);
            return f64::from(r0) + f64::from(r1 - r0) * f;
        }
    }
    f64::from(last.1)
}

/// The area under [`keys_rate`] from the first key's time to `t` (negative
/// before it).
fn keys_antiderivative(keys: &[(f32, f32)], t: f64) -> f64 {
    let (first, last) = (keys[0], keys[keys.len() - 1]);
    if t <= f64::from(first.0) {
        return f64::from(first.1) * (t - f64::from(first.0));
    }
    let mut area = 0.0;
    for pair in keys.windows(2) {
        let ((t0, r0), (t1, r1)) = (pair[0], pair[1]);
        let (t0, r0, t1, r1) = (f64::from(t0), f64::from(r0), f64::from(t1), f64::from(r1));
        if t <= t1 {
            let r = r0 + (r1 - r0) * ((t - t0) / (t1 - t0));
            return area + (r0 + r) * 0.5 * (t - t0);
        }
        area += (r0 + r1) * 0.5 * (t1 - t0);
    }
    area + f64::from(last.1) * (t - f64::from(last.0))
}

/// What a particle does on reaching the ground (an emitter with
/// `ground: Some(clearance)`; the ground is `sb_ground` plus the
/// clearance). In every case the particle is never below it.
///
/// **Simulated** emitters follow the options exactly, step by step.
/// **Looping** emitters keep no memory of a landing, so they cannot skid
/// or fade: `Keep` and `Settle` both hold the particle on the ground
/// at its place on the closed-form path (it slides along the surface with
/// the path's horizontal motion), and `Kill` hides the particle
/// while its path is at or below the ground, so it ends when it first
/// reaches the ground (and would show again were the ground to fall away
/// under it later).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GroundHit {
    /// Nothing else: the position is held above the ground and the
    /// velocity is left alone, so a falling particle keeps trying to fall
    /// (the first release's behaviour).
    Keep,
    /// The vertical velocity is zeroed, the horizontal velocity skids to a
    /// stop (each step it keeps `max(0, 1 - friction × dt)` of itself, for
    /// as long as the particle presses on the ground), and, when `fade`
    /// is set, the colour fades to nothing over that many seconds from the
    /// landing and the particle then ends.
    Settle { friction: f32, fade: Option<f32> },
    /// The particle ends at landing.
    Kill,
}
impl Default for GroundHit {
    /// Settle with a friction of 3 per second and no fade.
    fn default() -> Self {
        Self::Settle {
            friction: 3.0,
            fade: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Looping,
    Simulated,
}

/// Up to eight (life fraction, value) keys, rising, linear between.
#[derive(Clone, Debug, PartialEq)]
pub struct OverLife<T>(pub Vec<(f32, T)>);
impl<T: Copy> OverLife<T> {
    /// The same value all life.
    pub fn constant(value: T) -> Self {
        Self(vec![(0.0, value)])
    }
}

/// Most keys an [`OverLife`] holds.
pub const MAX_KEYS: usize = 8;

impl<T> OverLife<T> {
    /// One to eight keys, fractions in `0..=1` rising strictly.
    pub fn validate(&self, what: &str) -> Result<()> {
        let keys = &self.0;
        ensure!(!keys.is_empty(), "{what} over life has no keys");
        ensure!(
            keys.len() <= MAX_KEYS,
            "{what} over life has {} keys; at most {MAX_KEYS}",
            keys.len()
        );
        for (i, (at, _)) in keys.iter().enumerate() {
            ensure!(
                at.is_finite() && (0.0..=1.0).contains(at),
                "{what} key {i} is at life fraction {at} (must be within 0..=1)"
            );
            if i > 0 {
                ensure!(
                    *at > keys[i - 1].0,
                    "{what} key fractions must rise strictly (key {i}: {at} after {})",
                    keys[i - 1].0
                );
            }
        }
        Ok(())
    }
}

/// One emitter, as the game describes it.
#[derive(Clone, Debug, PartialEq)]
pub struct EmitterDesc {
    pub mode: Mode,
    pub shape: Shape,
    pub rate: Rate,
    /// Each particle lives a random time in this range, seconds.
    pub lifetime: [f32; 2],
    /// Start velocity in emitter space, m/s.
    pub velocity: Vec3,
    /// Start directions spread within this cone around `velocity`, radians.
    pub spread: f32,
    /// How fast particles take on the wind's velocity (`sb_wind`), per
    /// second; 0 ignores the wind.
    pub drag: f32,
    /// Constant acceleration of every particle (gravity, a steady lift),
    /// m/s², in world space whatever the emitter's orientation. Zero by
    /// default. It is added on top of the drag: drag relaxes the launch
    /// velocity towards the wind, the acceleration is not damped by it.
    pub acceleration: Vec3,
    /// Keep particles at least this high above `sb_ground`, metres; None
    /// ignores the ground.
    pub ground: Option<f32>,
    /// What a particle does on reaching the ground; unused without
    /// `ground`.
    pub ground_hit: GroundHit,
    /// Spawn on the ground: each particle's spawn point is moved to the
    /// height of `sb_ground` at its own x and z plus this offset (metres),
    /// replacing the height the shape gave it. A disc, box or line becomes
    /// an area on the terrain. None leaves spawn points as the shape gives
    /// them; where there is no ground (`SB_NO_GROUND`) they stay as they
    /// are. The velocity is not turned to follow the slope.
    pub snap_to_ground: Option<f32>,
    /// Size in metres over life.
    pub size: OverLife<f32>,
    /// Linear rgba over life. Alpha is used by additive and smoke draws.
    pub color: OverLife<Vec4>,
    /// Most slots this emitter may use. Looping uses
    /// `min(budget, ceil(rate × lifetime max))`; simulated overwrites its
    /// oldest particles when the rate outruns the budget.
    pub budget: u32,
    /// Passed to `sb_fog` and `sb_light`: `SB_PARTICLE`, or a game kind (16+).
    pub kind: u32,
    /// Varies the random streams between otherwise equal emitters.
    pub seed: u32,
}

impl Default for EmitterDesc {
    /// A looping point of white 10 cm specks, 10 a second living one to two
    /// seconds, standing still: a base to build on with `..Default::default()`.
    fn default() -> Self {
        Self {
            mode: Mode::Looping,
            shape: Shape::Point,
            rate: Rate::Constant(10.0),
            lifetime: [1.0, 2.0],
            velocity: Vec3::ZERO,
            spread: 0.0,
            drag: 0.0,
            acceleration: Vec3::ZERO,
            ground: None,
            ground_hit: GroundHit::default(),
            snap_to_ground: None,
            size: OverLife::constant(0.1),
            color: OverLife::constant(Vec4::ONE),
            budget: 64,
            kind: SB_PARTICLE,
            seed: 0,
        }
    }
}

impl EmitterDesc {
    /// Checks everything the GPU side relies on.
    pub fn validate(&self) -> Result<()> {
        let [min, max] = self.lifetime;
        ensure!(
            min.is_finite() && max.is_finite() && min > 0.0 && min <= max,
            "Lifetime range {min}..{max} s (needs 0 < min <= max)"
        );
        ensure!(self.velocity.is_finite(), "Velocity is not finite");
        ensure!(
            self.acceleration.is_finite(),
            "Acceleration {} is not finite",
            self.acceleration
        );
        if let Some(offset) = self.snap_to_ground {
            ensure!(
                offset.is_finite(),
                "Spawn offset above the ground is not finite"
            );
            if let (Some(clearance), GroundHit::Kill) = (self.ground, self.ground_hit) {
                ensure!(
                    offset > clearance,
                    "With GroundHit::Kill the spawn offset ({offset} m) must be above the ground clearance ({clearance} m), or particles end as they are born"
                );
            }
        }
        if let GroundHit::Settle { friction, fade } = self.ground_hit {
            ensure!(
                friction.is_finite() && friction >= 0.0,
                "Ground friction of {friction} (must be finite and not negative)"
            );
            if let Some(fade) = fade {
                ensure!(
                    fade.is_finite() && fade > 0.0,
                    "Ground fade of {fade} s (must be finite and above 0)"
                );
            }
        }
        ensure!(
            self.spread.is_finite() && (0.0..=std::f32::consts::PI).contains(&self.spread),
            "Spread of {} rad (must be within 0..=pi)",
            self.spread
        );
        ensure!(
            self.drag.is_finite() && self.drag >= 0.0,
            "Drag of {} (must be finite and not negative)",
            self.drag
        );
        if let Some(clearance) = self.ground {
            ensure!(clearance.is_finite(), "Ground clearance is not finite");
        }
        match self.shape {
            Shape::Point => {}
            Shape::Disc { radius } => ensure!(
                radius.is_finite() && radius >= 0.0,
                "Disc radius {radius} (must be finite and not negative)"
            ),
            Shape::Box { half_extents } => ensure!(
                half_extents.is_finite() && half_extents.min_element() >= 0.0,
                "Box half extents {half_extents} (must be finite and not negative)"
            ),
            Shape::Line { length } => ensure!(
                length.is_finite() && length >= 0.0,
                "Line length {length} (must be finite and not negative)"
            ),
        }
        self.size.validate("Size")?;
        self.color.validate("Colour")?;
        for (i, (_, size)) in self.size.0.iter().enumerate() {
            ensure!(
                size.is_finite() && *size >= 0.0,
                "Size key {i} is {size} m (must be finite and not negative)"
            );
        }
        for (i, (_, color)) in self.color.0.iter().enumerate() {
            ensure!(
                color.is_finite() && color.w >= 0.0,
                "Colour key {i} is {color} (must be finite, alpha not negative)"
            );
        }
        ensure!(self.budget > 0, "An emitter needs a budget of at least 1");
        ensure!(
            self.kind == SB_PARTICLE || self.kind >= GAME_KINDS,
            "Kind {} (use SB_PARTICLE, or a game kind from {GAME_KINDS})",
            self.kind
        );
        self.rate.validate()?;
        match (self.mode, &self.rate) {
            (Mode::Looping, Rate::Keys { .. }) => {
                bail!(
                    "A looping emitter has a constant rate (a keyed rate is for simulated emitters)"
                )
            }
            (Mode::Looping, Rate::Constant(rate)) => ensure!(
                *rate > 0.0,
                "A looping emitter needs a rate above 0 (disable it instead)"
            ),
            _ => {}
        }
        Ok(())
    }

    /// State slots this emitter takes: simulated, its budget; looping,
    /// `min(budget, ceil(rate × lifetime max))`, the slots it can use at
    /// once (the product is taken in `f32`). Assumes the description is
    /// valid.
    pub fn slots_in_use(&self) -> u32 {
        match (self.mode, &self.rate) {
            (Mode::Looping, Rate::Constant(rate)) => {
                let wanted = (rate * self.lifetime[1]).ceil();
                // `as` saturates: huge products are capped by the budget.
                (wanted as u32).clamp(1, self.budget)
            }
            _ => self.budget,
        }
    }

    /// Seconds between one slot's respawns in looping mode: all its slots
    /// share the rate, so `slots / rate`. Assumes a valid looping
    /// description.
    pub fn loop_period(&self) -> f32 {
        let Rate::Constant(rate) = self.rate else {
            return 0.0;
        };
        self.slots_in_use() as f32 / rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc() -> EmitterDesc {
        EmitterDesc {
            mode: Mode::Looping,
            shape: Shape::Point,
            rate: Rate::Constant(10.0),
            lifetime: [1.0, 2.0],
            velocity: Vec3::Y,
            spread: 0.0,
            drag: 0.0,
            acceleration: Vec3::ZERO,
            ground_hit: GroundHit::Keep,
            snap_to_ground: None,
            ground: None,
            size: OverLife::constant(1.0),
            color: OverLife::constant(Vec4::ONE),
            budget: 64,
            kind: SB_PARTICLE,
            seed: 0,
        }
    }

    fn keyed(keys: &[(f32, f32)], period: Option<f32>) -> Rate {
        Rate::Keys {
            keys: keys.to_vec(),
            period,
        }
    }

    #[test]
    fn constant_rates_integrate_linearly() {
        let r = Rate::Constant(30.0);
        assert_eq!(r.integral(1.0, 1.5), 15.0);
        assert_eq!(r.integral(2.0, 2.0), 0.0, "paused: dt = 0");
        assert_eq!(r.integral(3.0, 2.0), 0.0, "backwards is empty");
        assert_eq!(r.rate_at(99.0), 30.0);
    }

    #[test]
    fn keys_interpolate_and_hold_past_the_ends() {
        let r = keyed(&[(1.0, 0.0), (3.0, 10.0), (5.0, 10.0)], None);
        assert_eq!(r.rate_at(-4.0), 0.0, "held before the first key");
        assert_eq!(r.rate_at(1.0), 0.0);
        assert_eq!(r.rate_at(2.0), 5.0);
        assert_eq!(r.rate_at(4.0), 10.0);
        assert_eq!(r.rate_at(100.0), 10.0, "held after the last key");
        // Area: ramp 0..10 over 2 s is 10, then 10 held for 2 s is 20.
        assert_eq!(r.integral(1.0, 5.0), 30.0);
        assert_eq!(
            r.integral(0.0, 2.0),
            2.5,
            "0 before the first key, then a ramp"
        );
        assert_eq!(r.integral(5.0, 7.0), 20.0);
        // Splitting an interval never changes the total.
        let split = r.integral(0.5, 2.5) + r.integral(2.5, 6.0);
        assert!((split - r.integral(0.5, 6.0)).abs() < 1e-12);
    }

    #[test]
    fn periodic_keys_repeat_and_large_spans_do_not_loop() {
        // On for the second half of every 4 s: rate 6 from 2 to 4.
        let r = keyed(&[(0.0, 0.0), (1.9, 0.0), (2.0, 6.0), (4.0, 6.0)], Some(4.0));
        assert_eq!(r.rate_at(3.0), 6.0);
        assert_eq!(r.rate_at(7.0), 6.0, "second cycle");
        assert_eq!(r.rate_at(5.0), 0.0);
        let per_cycle = r.integral(0.0, 4.0);
        assert!((per_cycle - (0.1 * 6.0 / 2.0 + 12.0)).abs() < 1e-6);
        // A hundred million cycles in one call: closed form, no iteration.
        let long = r.integral(0.0, 4.0e8);
        assert!((long / per_cycle - 1.0e8).abs() < 1e-3, "{long}");
        // Periodic integrals are consistent across a period boundary.
        let across = r.integral(3.5, 4.5);
        assert!((across - (r.integral(3.5, 4.0) + r.integral(4.0, 4.5))).abs() < 1e-12);
        assert!((r.integral(-1.0, 0.0) - r.integral(3.0, 4.0)).abs() < 1e-12);
    }

    #[test]
    fn rate_validation() {
        assert!(Rate::Constant(0.0).validate().is_ok());
        assert!(Rate::Constant(-1.0).validate().is_err());
        assert!(Rate::Constant(f32::NAN).validate().is_err());
        assert!(keyed(&[], None).validate().is_err());
        assert!(keyed(&[(0.0, 1.0), (0.0, 2.0)], None).validate().is_err());
        assert!(keyed(&[(1.0, 1.0), (0.5, 2.0)], None).validate().is_err());
        assert!(keyed(&[(0.0, -1.0)], None).validate().is_err());
        assert!(keyed(&[(0.0, 1.0)], Some(0.0)).validate().is_err());
        assert!(
            keyed(&[(0.0, 1.0), (5.0, 1.0)], Some(4.0))
                .validate()
                .is_err()
        );
        assert!(keyed(&[(-1.0, 1.0)], Some(4.0)).validate().is_err());
        assert!(
            keyed(&[(0.0, 1.0), (4.0, 1.0)], Some(4.0))
                .validate()
                .is_ok()
        );
    }

    #[test]
    fn over_life_keys_are_checked() {
        assert!(OverLife::constant(1.0f32).validate("Size").is_ok());
        let keys = |v: &[f32]| OverLife(v.iter().map(|&f| (f, 1.0f32)).collect());
        assert!(keys(&[0.0, 0.3, 0.6, 1.0]).validate("Size").is_ok());
        assert!(keys(&[0.0, 0.2, 0.4, 0.6, 0.8]).validate("Size").is_ok());
        let eight: Vec<f32> = (0..8).map(|k| k as f32 / 8.0).collect();
        assert!(keys(&eight).validate("Size").is_ok(), "eight keys");
        let nine: Vec<f32> = (0..9).map(|k| k as f32 / 9.0).collect();
        assert!(keys(&nine).validate("Size").is_err(), "nine keys");
        assert!(keys(&[]).validate("Size").is_err());
        assert!(keys(&[0.5, 0.5]).validate("Size").is_err());
        assert!(keys(&[0.6, 0.5]).validate("Size").is_err());
        assert!(keys(&[-0.1, 0.5]).validate("Size").is_err());
        assert!(keys(&[0.5, 1.1]).validate("Size").is_err());
        assert!(keys(&[f32::NAN]).validate("Size").is_err());
    }

    #[test]
    fn descriptions_are_checked() {
        assert!(desc().validate().is_ok());
        let bad = |edit: &dyn Fn(&mut EmitterDesc)| {
            let mut d = desc();
            edit(&mut d);
            assert!(d.validate().is_err(), "{d:?}");
        };
        bad(&|d| d.lifetime = [2.0, 1.0]);
        bad(&|d| d.lifetime = [0.0, 1.0]);
        bad(&|d| d.lifetime = [1.0, f32::INFINITY]);
        bad(&|d| d.spread = -0.1);
        bad(&|d| d.spread = 3.5);
        bad(&|d| d.drag = -1.0);
        bad(&|d| d.velocity = Vec3::new(f32::NAN, 0.0, 0.0));
        bad(&|d| d.ground = Some(f32::NAN));
        bad(&|d| d.shape = Shape::Disc { radius: -1.0 });
        bad(&|d| {
            d.shape = Shape::Box {
                half_extents: Vec3::new(1.0, -1.0, 1.0),
            }
        });
        bad(&|d| d.shape = Shape::Line { length: f32::NAN });
        bad(&|d| d.size = OverLife(vec![(0.0, -1.0)]));
        bad(&|d| d.color = OverLife(vec![(0.0, Vec4::new(1.0, 1.0, 1.0, -1.0))]));
        bad(&|d| d.budget = 0);
        bad(&|d| d.kind = 0);
        bad(&|d| d.kind = 7);
        bad(&|d| d.rate = Rate::Constant(0.0));
        bad(&|d| d.rate = keyed(&[(0.0, 1.0)], None));
        bad(&|d| d.size = OverLife(vec![(0.0, 1.0); 5]));
        let mut ok = desc();
        ok.kind = 16;
        ok.spread = std::f32::consts::PI;
        ok.ground = Some(-0.5);
        assert!(ok.validate().is_ok());
        // Simulated emitters may idle at rate 0 and may be keyed.
        ok.mode = Mode::Simulated;
        ok.rate = keyed(&[(0.0, 0.0), (1.0, 5.0)], Some(6.0));
        assert!(ok.validate().is_ok());
        ok.rate = Rate::Constant(0.0);
        assert!(ok.validate().is_ok());
    }

    #[test]
    fn looping_slots_follow_rate_and_lifetime() {
        let mut d = desc();
        // 10 per second living up to 2 s: 20 slots, each respawning every 2 s.
        assert_eq!(d.slots_in_use(), 20);
        assert_eq!(d.loop_period(), 2.0);
        d.budget = 8;
        assert_eq!(d.slots_in_use(), 8, "the budget caps it");
        assert_eq!(
            d.loop_period(),
            0.8,
            "so slots respawn sooner than they live"
        );
        d.budget = 1000;
        d.rate = Rate::Constant(0.1);
        assert_eq!(d.slots_in_use(), 1, "at least one");
        d.rate = Rate::Constant(1.0e30);
        d.budget = 5;
        assert_eq!(d.slots_in_use(), 5, "saturating");
        d.mode = Mode::Simulated;
        assert_eq!(d.slots_in_use(), 5, "simulated takes its whole budget");
        d.rate = Rate::Constant(0.0);
        assert_eq!(d.slots_in_use(), 5);
    }

    #[test]
    fn acceleration_and_ground_hits_are_checked() {
        let mut d = desc();
        assert!(d.validate().is_ok());
        d.acceleration = Vec3::new(0.0, -9.8, 0.0);
        assert!(d.validate().is_ok());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            d.acceleration = Vec3::new(0.0, bad, 0.0);
            assert!(d.validate().is_err(), "{bad}");
        }
        d.acceleration = Vec3::ZERO;
        for (friction, fade) in [
            (-1.0, None),
            (f32::NAN, None),
            (1.0, Some(0.0)),
            (1.0, Some(f32::NAN)),
            (1.0, Some(-2.0)),
        ] {
            d.ground_hit = GroundHit::Settle { friction, fade };
            assert!(d.validate().is_err(), "{friction} {fade:?}");
        }
        d.ground_hit = GroundHit::Settle {
            friction: 0.0,
            fade: Some(0.1),
        };
        assert!(d.validate().is_ok(), "no friction is a slide");
        d.ground_hit = GroundHit::Kill;
        assert!(d.validate().is_ok());
        assert_eq!(
            EmitterDesc::default().ground_hit,
            GroundHit::Settle {
                friction: 3.0,
                fade: None
            },
            "new descriptions settle"
        );
        assert!(EmitterDesc::default().validate().is_ok());
    }
}
