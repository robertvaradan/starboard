//! Where a sound is heard from: distance falloff, left/right pan and a
//! gentle low-pass behind the head, so a sound behind you reads as behind.
//! Positions are metres in any right-handed frame.

/// The ears: where they are and which way they face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Listener {
    pub position: [f32; 3],
    /// Unit vector the face points along.
    pub forward: [f32; 3],
    /// Unit vector out of the top of the head.
    pub up: [f32; 3],
}
impl Default for Listener {
    /// At the origin, facing -Z with +Y up.
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
        }
    }
}

/// How a positional sound changes with distance and direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Falloff {
    /// Within this many metres the sound is at full level.
    pub reference: f32,
    /// How fast it falls past `reference`: gain is
    /// `reference / (reference + rolloff * (distance - reference))`.
    pub rolloff: f32,
    /// Low-pass cutoff, Hz, for a sound directly behind; in front nothing is cut.
    pub behind_cutoff: f32,
    /// Gain for a sound directly behind, relative to in front.
    pub behind_gain: f32,
    /// How far a sound fully to one side pans, 0 to 1: below 1 the far ear
    /// still hears it, as in a room.
    pub width: f32,
}
impl Default for Falloff {
    fn default() -> Self {
        Self {
            reference: 1.0,
            rolloff: 1.0,
            behind_cutoff: 1_800.0,
            behind_gain: 0.75,
            width: 0.85,
        }
    }
}

/// What the mixer needs: level, pan (-1 left to 1 right) and low-pass cutoff.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    pub gain: f32,
    pub pan: f32,
    pub cutoff: f32,
}
/// Not filtered.
pub const OPEN: f32 = 20_000.0;

impl Placement {
    /// Heard equally in both ears, unfiltered.
    pub const CENTRE: Placement = Placement {
        gain: 1.0,
        pan: 0.0,
        cutoff: OPEN,
    };
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn length(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

/// A sound at `position`, as `listener` hears it.
pub fn place(listener: &Listener, position: [f32; 3], falloff: &Falloff) -> Placement {
    let offset = sub(position, listener.position);
    let distance = length(offset);
    let gain = if distance <= falloff.reference {
        1.0
    } else {
        falloff.reference
            / (falloff.reference + falloff.rolloff * (distance - falloff.reference)).max(1e-6)
    };
    // Right of the face; a sound at the head itself is in the middle.
    if distance < 1e-4 {
        return Placement {
            gain,
            ..Placement::CENTRE
        };
    }
    let direction = offset.map(|v| v / distance);
    let right = cross(listener.forward, listener.up);
    let right_length = length(right).max(1e-6);
    let lateral = dot(direction, right) / right_length;
    let ahead = dot(direction, listener.forward) / length(listener.forward).max(1e-6);
    // Inside half a metre the sound moves to the middle rather than jumping ears.
    let near = (distance / 0.5).min(1.0);
    let behind = (-ahead).clamp(0.0, 1.0);
    let cutoff = if behind > 0.0 {
        (OPEN.ln() + (falloff.behind_cutoff.ln() - OPEN.ln()) * behind).exp()
    } else {
        OPEN
    };
    Placement {
        gain: gain * (1.0 + (falloff.behind_gain - 1.0) * behind),
        pan: (lateral * falloff.width * near).clamp(-1.0, 1.0),
        cutoff,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: f32, y: f32, z: f32) -> Placement {
        place(&Listener::default(), [x, y, z], &Falloff::default())
    }

    #[test]
    fn right_is_right_and_left_is_left() {
        assert!(at(2.0, 0.0, 0.0).pan > 0.8);
        assert!(at(-2.0, 0.0, 0.0).pan < -0.8);
        assert!(at(0.0, 0.0, -2.0).pan.abs() < 1e-6);
    }

    #[test]
    fn behind_is_darker_and_a_little_quieter_than_in_front() {
        let front = at(0.0, 0.0, -3.5);
        let behind = at(0.0, 0.0, 3.5);
        assert_eq!(front.cutoff, OPEN);
        assert!((behind.cutoff - 1_800.0).abs() < 1.0, "{}", behind.cutoff);
        assert!(behind.gain < front.gain * 0.8);
        assert!(behind.pan.abs() < 1e-6);
        // To the side, half-way.
        let side = at(3.5, 0.0, 0.0);
        assert!(side.cutoff > behind.cutoff && side.cutoff <= OPEN);
    }

    #[test]
    fn it_falls_off_with_distance() {
        assert_eq!(at(0.0, 0.0, -0.5).gain, 1.0);
        let far = at(0.0, 0.0, -3.5);
        assert!((far.gain - 1.0 / 3.5).abs() < 1e-5, "{}", far.gain);
    }

    #[test]
    fn turning_round_swaps_ears_and_front_for_back() {
        let turned = Listener {
            forward: [0.0, 0.0, 1.0],
            ..Listener::default()
        };
        let p = place(&turned, [2.0, 0.0, 0.0], &Falloff::default());
        assert!(p.pan < -0.8);
        let p = place(&turned, [0.0, 0.0, 3.0], &Falloff::default());
        assert_eq!(p.cutoff, OPEN);
    }

    #[test]
    fn a_sound_at_the_head_is_centred() {
        let p = at(0.0, 0.0, 0.0);
        assert_eq!(p, Placement::CENTRE);
        assert!(at(0.05, 0.0, 0.0).pan < 0.1);
    }
}
