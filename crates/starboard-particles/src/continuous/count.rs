//! Counting spawns for simulated emitters: the fractional carry and the
//! ring of slots the GPU spawns over.
//!
//! The counts are made on the CPU in `f64` and handed to the GPU as whole
//! numbers, so the same sequence of `advance` calls always spawns the same
//! particles.
use super::desc::Rate;

/// The most particles one frame may ask for. Past it the surplus is
/// dropped (the ring holds far fewer anyway).
pub const MAX_DUE: u32 = 1 << 24;

/// Turns a rate into whole particles, carrying the fraction to the next
/// frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpawnCounter {
    carry: f64,
}

impl SpawnCounter {
    /// The fraction of a particle not yet spawned.
    pub fn carry(&self) -> f64 {
        self.carry
    }

    pub fn reset(&mut self) {
        self.carry = 0.0;
    }

    /// Particles due for the interval `from..=to` of the game's clock,
    /// limited to `window` (the emitter's active span, `(from, to)`):
    /// whole particles of the rate's area plus the carry. A paused frame
    /// (`to <= from`) gives 0 and keeps the carry.
    pub fn due(&mut self, rate: &Rate, from: f64, to: f64, window: (f64, f64)) -> u32 {
        let from = from.max(window.0);
        let to = to.min(window.1);
        let area = rate.integral(from, to);
        if area <= 0.0 || !area.is_finite() {
            return 0;
        }
        let total = self.carry + area;
        let whole = total.floor();
        self.carry = total - whole;
        // Only the last few survive a frame, whatever the count.
        whole.min(f64::from(MAX_DUE)) as u32
    }
}

/// The ring of slots a simulated emitter spawns over: new particles take
/// the oldest slots, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring {
    slots: u32,
    head: u32,
    spawned: u32,
}

/// What one frame spawns: `due` particles into slots `head`, `head + 1`,
/// ... (wrapping), numbered `spawned`, `spawned + 1`, ... (wrapping).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spawn {
    pub head: u32,
    pub due: u32,
    pub spawned: u32,
}

impl Ring {
    /// A ring of `slots` slots (at least 1).
    pub fn new(slots: u32) -> Self {
        assert!(slots > 0, "A ring needs slots");
        Self {
            slots,
            head: 0,
            spawned: 0,
        }
    }

    pub fn slots(&self) -> u32 {
        self.slots
    }

    /// The slot the next particle takes.
    pub fn head(&self) -> u32 {
        self.head
    }

    /// Particles spawned since the last reset (wraps at 2^32).
    pub fn spawned(&self) -> u32 {
        self.spawned
    }

    pub fn reset(&mut self) {
        self.head = 0;
        self.spawned = 0;
    }

    /// Hands out `due` particles: returns where they go, and moves the ring
    /// on.
    pub fn take(&mut self, due: u32) -> Spawn {
        let spawn = Spawn {
            head: self.head,
            due,
            spawned: self.spawned,
        };
        self.head = ((u64::from(self.head) + u64::from(due)) % u64::from(self.slots)) as u32;
        self.spawned = self.spawned.wrapping_add(due);
        spawn
    }
}

impl Spawn {
    /// Which of this frame's particles (0-based among `due`) ends up in
    /// local slot `local` of a ring of `slots`, or None when no new
    /// particle lands there. With more due than slots only the last lap
    /// survives, so the answer is the last particle to reach the slot.
    /// The WGSL `sb_sim_update` does the same in `u32`.
    pub fn index_in_slot(&self, local: u32, slots: u32) -> Option<u32> {
        let distance = (local + slots - self.head) % slots;
        if distance >= self.due {
            return None;
        }
        Some(distance + slots * ((self.due - 1 - distance) / slots))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPEN: (f64, f64) = (-3.0e38, 3.0e38);

    fn keyed(keys: &[(f32, f32)], period: Option<f32>) -> Rate {
        Rate::Keys {
            keys: keys.to_vec(),
            period,
        }
    }

    #[test]
    fn fractions_carry_between_frames() {
        let mut c = SpawnCounter::default();
        let rate = Rate::Constant(10.0);
        // 10 per second at 25 frames per second: 0.4 per frame.
        let mut total = 0;
        let mut t = 0.0;
        for _ in 0..25 {
            total += c.due(&rate, t, t + 0.04, OPEN);
            t += 0.04;
        }
        assert_eq!(total, 10, "a second of frames spawns exactly the rate");
        assert!(c.carry() < 1e-9 || (1.0 - c.carry()) < 1e-9);
    }

    #[test]
    fn how_the_frames_are_cut_does_not_change_the_total() {
        let rate = keyed(&[(0.0, 2.0), (3.0, 40.0)], None);
        for frames in [1u32, 7, 60, 333] {
            let mut c = SpawnCounter::default();
            let dt = 5.0 / f64::from(frames);
            let mut total = 0u64;
            for k in 0..frames {
                total += u64::from(c.due(&rate, f64::from(k) * dt, f64::from(k + 1) * dt, OPEN));
            }
            let exact = rate.integral(0.0, 5.0);
            assert!(
                (total as f64 + c.carry() - exact).abs() < 1e-6,
                "{frames} frames: {total} + {} vs {exact}",
                c.carry()
            );
        }
    }

    #[test]
    fn paused_frames_spawn_nothing_and_keep_the_carry() {
        let mut c = SpawnCounter::default();
        let rate = Rate::Constant(10.0);
        assert_eq!(c.due(&rate, 0.0, 0.05, OPEN), 0);
        let carry = c.carry();
        assert!(carry > 0.4);
        for _ in 0..5 {
            assert_eq!(c.due(&rate, 0.05, 0.05, OPEN), 0, "dt = 0");
        }
        assert_eq!(c.carry(), carry);
        assert_eq!(c.due(&rate, 0.05, 0.04, OPEN), 0, "time going back");
        assert_eq!(c.due(&rate, 0.05, 0.1, OPEN), 1);
    }

    #[test]
    fn large_steps_are_counted_whole() {
        let mut c = SpawnCounter::default();
        // An hour in one frame at 50 per second.
        assert_eq!(c.due(&Rate::Constant(50.0), 0.0, 3600.0, OPEN), 180_000);
        // A day of a periodic rate (on for half of every 10 s at 8 per second).
        let periodic = keyed(
            &[(0.0, 8.0), (4.999, 8.0), (5.0, 0.0), (10.0, 0.0)],
            Some(10.0),
        );
        let mut c = SpawnCounter::default();
        let n = c.due(&periodic, 0.0, 86_400.0, OPEN);
        assert!((i64::from(n) - 8640 * 40).abs() <= 8640, "{n}");
        // Absurd counts are capped, not wrapped.
        let mut c = SpawnCounter::default();
        assert_eq!(c.due(&Rate::Constant(1.0e9), 0.0, 1.0e9, OPEN), MAX_DUE);
    }

    #[test]
    fn a_window_limits_what_spawns() {
        let rate = Rate::Constant(10.0);
        let mut c = SpawnCounter::default();
        // Active from 2 s to 3 s only.
        let window = (2.0, 3.0);
        assert_eq!(c.due(&rate, 0.0, 1.9, window), 0);
        assert_eq!(c.due(&rate, 1.9, 2.5, window), 5, "from 2.0 to 2.5");
        assert_eq!(c.due(&rate, 2.5, 5.0, window), 5, "to 3.0");
        assert_eq!(c.due(&rate, 5.0, 9.0, window), 0);
    }

    #[test]
    fn keyed_rates_switch_particles_on_and_off() {
        // Silent, then a ramp to 100 per second, then silent again.
        let rate = keyed(
            &[
                (0.0, 0.0),
                (1.0, 0.0),
                (2.0, 100.0),
                (3.0, 100.0),
                (3.001, 0.0),
            ],
            Some(10.0),
        );
        let mut c = SpawnCounter::default();
        let mut t = 0.0;
        let mut per_second = Vec::new();
        for _ in 0..10 {
            let mut n = 0;
            for _ in 0..10 {
                n += c.due(&rate, t, t + 0.1, OPEN);
                t += 0.1;
            }
            per_second.push(n);
        }
        assert_eq!(per_second[0], 0);
        assert!((per_second[1] as i32 - 50).abs() <= 1, "{per_second:?}");
        assert!((per_second[2] as i32 - 100).abs() <= 1, "{per_second:?}");
        assert!(per_second[3] <= 1 && per_second[9] == 0, "{per_second:?}");
    }

    #[test]
    fn the_ring_hands_out_slots_in_order_and_wraps() {
        let mut ring = Ring::new(5);
        assert_eq!(
            ring.take(3),
            Spawn {
                head: 0,
                due: 3,
                spawned: 0
            }
        );
        assert_eq!(ring.head(), 3);
        let s = ring.take(4);
        assert_eq!((s.head, s.due, s.spawned), (3, 4, 3));
        assert_eq!(ring.head(), 2, "3 + 4 wraps to 2");
        assert_eq!(ring.spawned(), 7);
        assert_eq!(ring.take(0).due, 0);
        assert_eq!(ring.head(), 2);
        // More than a lap at once.
        let s = ring.take(13);
        assert_eq!((s.head, s.spawned), (2, 7));
        assert_eq!(ring.head(), 0, "(2 + 13) mod 5");
        ring.reset();
        assert_eq!((ring.head(), ring.spawned()), (0, 0));
        // The spawn number wraps rather than panicking.
        let mut ring = Ring::new(7);
        ring.take(u32::MAX);
        assert_eq!(ring.take(2).spawned, u32::MAX);
        assert_eq!(ring.spawned(), 1);
        assert_eq!(ring.head(), ((u64::from(u32::MAX) + 2) % 7) as u32);
    }

    #[test]
    fn each_slot_knows_which_new_particle_it_takes() {
        let slots = 5;
        // head 3, 4 due: slots 3, 4, 0, 1 take particles 0, 1, 2, 3.
        let s = Spawn {
            head: 3,
            due: 4,
            spawned: 100,
        };
        let got: Vec<_> = (0..slots).map(|l| s.index_in_slot(l, slots)).collect();
        assert_eq!(got, [Some(2), Some(3), None, Some(0), Some(1)]);
        // 13 due from head 2: slot 2 takes 0, 5, 10 and keeps 10, and so on:
        // only the last lap survives.
        let s = Spawn {
            head: 2,
            due: 13,
            spawned: 0,
        };
        let got: Vec<_> = (0..slots).map(|l| s.index_in_slot(l, slots)).collect();
        assert_eq!(got, [Some(8), Some(9), Some(10), Some(11), Some(12)]);
        // Against brute force: the last particle to land in each slot.
        for head in 0..slots {
            for due in 0..23 {
                let s = Spawn {
                    head,
                    due,
                    spawned: 0,
                };
                let mut last = vec![None; slots as usize];
                for j in 0..due {
                    last[((head + j) % slots) as usize] = Some(j);
                }
                for l in 0..slots {
                    assert_eq!(
                        s.index_in_slot(l, slots),
                        last[l as usize],
                        "{head} {due} {l}"
                    );
                }
            }
        }
    }
}
