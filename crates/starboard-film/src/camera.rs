//! Camera paths: pure maths on plain arrays, for any renderer.
//!
//! A [`Path`] is a cubic Hermite spline in time through its keys, with
//! Catmull-Rom tangents that allow for uneven key spacing: at an inner key the
//! tangent is `(p[i+1] - p[i-1]) / (t[i+1] - t[i-1])`, at an end it is the
//! slope to the neighbouring key. Position, target and field of view are each
//! interpolated that way, so the speed has no jumps at a key. With two keys
//! the path is a straight line at constant speed (before easing). Like any
//! such spline it can swing a little past a key where the direction turns
//! sharply.
//!
//! At a key's time the key is returned exactly; before the first and after
//! the last the path holds that key.

/// Where a camera is, what it looks at, and how wide.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// The eye, in the game's own units and axes.
    pub position: [f32; 3],
    /// The point looked at.
    pub target: [f32; 3],
    /// Field of view in whatever the game means by it (vertical or
    /// horizontal, degrees or radians): it is only interpolated, and stays
    /// within the smallest and largest key.
    pub fov: f32,
}

/// A [`View`] the camera passes through at `time` seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Key {
    /// Seconds from the start of the shot.
    pub time: f64,
    /// The camera then.
    pub view: View,
}

/// How a [`Path`]'s time runs from its first key to its last. Any easing but
/// `Linear` keeps the endpoints exact but reaches inner keys at warped times.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Ease {
    /// Keys are reached at their own times.
    #[default]
    Linear,
    /// Starts from rest.
    In,
    /// Comes to rest.
    Out,
    /// Starts and ends at rest, with no jump in acceleration (smootherstep).
    Smooth,
}

impl Ease {
    /// Maps progress `u` in 0..=1 to eased progress, with 0 and 1 fixed.
    pub fn apply(self, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        match self {
            Ease::Linear => u,
            Ease::In => u * u,
            Ease::Out => u * (2.0 - u),
            Ease::Smooth => u * u * u * (u * (u * 6.0 - 15.0) + 10.0),
        }
    }
}

/// Why a [`Path`] could not be made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathError {
    /// There are no keys.
    Empty,
    /// The key at this index is not later than the one before it, or its time
    /// or a value in it is not finite.
    Key(usize),
}

impl std::fmt::Display for PathError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PathError::Empty => write!(f, "a camera path needs at least one key"),
            PathError::Key(i) => write!(
                f,
                "camera key {i} is not finite or not later than the key before it"
            ),
        }
    }
}

impl std::error::Error for PathError {}

/// A camera move through keys.
#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    keys: Vec<Key>,
    ease: Ease,
}

impl Path {
    /// Through `keys`, which must be in increasing time. One key is a still.
    pub fn new(keys: Vec<Key>) -> Result<Path, PathError> {
        if keys.is_empty() {
            return Err(PathError::Empty);
        }
        for (i, key) in keys.iter().enumerate() {
            let v = key.view;
            let finite = key.time.is_finite()
                && v.fov.is_finite()
                && v.position.iter().chain(&v.target).all(|x| x.is_finite());
            if !finite || (i > 0 && key.time <= keys[i - 1].time) {
                return Err(PathError::Key(i));
            }
        }
        Ok(Path {
            keys,
            ease: Ease::Linear,
        })
    }

    /// A straight move from `from` to `to` taking `seconds`. For `n` frames
    /// whose last is exactly `to`, pass `fps.seconds_at(n - 1)`.
    pub fn dolly(from: View, to: View, seconds: f64, ease: Ease) -> Result<Path, PathError> {
        let keys = vec![
            Key {
                time: 0.0,
                view: from,
            },
            Key {
                time: seconds,
                view: to,
            },
        ];
        Ok(Path::new(keys)?.eased(ease))
    }

    /// The same keys with `ease` over the whole move.
    pub fn eased(mut self, ease: Ease) -> Path {
        self.ease = ease;
        self
    }

    /// The keys, in time order.
    pub fn keys(&self) -> &[Key] {
        &self.keys
    }

    /// The first key's time.
    pub fn start(&self) -> f64 {
        self.keys[0].time
    }

    /// The last key's time.
    pub fn end(&self) -> f64 {
        self.keys[self.keys.len() - 1].time
    }

    /// The camera at `time` seconds.
    pub fn at(&self, time: f64) -> View {
        let keys = &self.keys;
        let (start, end) = (self.start(), self.end());
        if time.is_nan() || time <= start {
            return keys[0].view;
        }
        if time >= end {
            return keys[keys.len() - 1].view;
        }
        let time = match self.ease {
            Ease::Linear => time,
            ease => start + ease.apply((time - start) / (end - start)) * (end - start),
        };
        // `keys[i - 1].time <= time < keys[i].time`.
        let i = keys
            .partition_point(|k| k.time <= time)
            .clamp(1, keys.len() - 1);
        let (a, b) = (keys[i - 1], keys[i]);
        if time <= a.time {
            return a.view;
        }
        let before = keys[i.saturating_sub(2)];
        let after = keys[(i + 1).min(keys.len() - 1)];
        let span = b.time - a.time;
        let u = (time - a.time) / span;
        let (u2, u3) = (u * u, u * u * u);
        let spline = |pick: &dyn Fn(&View) -> f32| -> f32 {
            let p = |k: &Key| f64::from(pick(&k.view));
            // Slopes in value per second, then scaled to this segment.
            let ma = (p(&b) - p(&before)) / (b.time - before.time) * span;
            let mb = (p(&after) - p(&a)) / (after.time - a.time) * span;
            let value = (2.0 * u3 - 3.0 * u2 + 1.0) * p(&a)
                + (u3 - 2.0 * u2 + u) * ma
                + (-2.0 * u3 + 3.0 * u2) * p(&b)
                + (u3 - u2) * mb;
            value as f32
        };
        let (narrow, wide) = keys.iter().fold((f32::MAX, f32::MIN), |(lo, hi), k| {
            (lo.min(k.view.fov), hi.max(k.view.fov))
        });
        View {
            position: std::array::from_fn(|c| spline(&|v| v.position[c])),
            target: std::array::from_fn(|c| spline(&|v| v.target[c])),
            fov: spline(&|v| v.fov).clamp(narrow, wide),
        }
    }
}
