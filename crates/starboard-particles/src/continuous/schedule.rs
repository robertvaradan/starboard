//! A timetable of entries: what is due between two times, and what is
//! still alive at a time (after a seek).
//!
//! Generic: the entries are the game's (a one-shot burst to fire, a vent
//! to switch). This module depends on nothing else in the crate.

/// Entries due on a timetable: `(offset, entry)` pairs within each period.
/// The entries are the game's (for example one-shot bursts).
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule<T> {
    /// Seconds per cycle; None runs the entries once from time 0.
    pub period: Option<f32>,
    /// Offsets in seconds from the start of a cycle, rising.
    pub entries: Vec<(f32, T)>,
}

impl<T> Schedule<T> {
    /// A repeating timetable.
    pub fn periodic(period: f32, entries: Vec<(f32, T)>) -> Self {
        Self {
            period: Some(period),
            entries,
        }
    }

    /// Entries that run once.
    pub fn once(entries: Vec<(f32, T)>) -> Self {
        Self {
            period: None,
            entries,
        }
    }

    /// Checks the offsets: finite, not negative, rising, and within the
    /// period when there is one.
    pub fn validate(&self) -> anyhow::Result<()> {
        if let Some(p) = self.period {
            anyhow::ensure!(
                p.is_finite() && p > 0.0,
                "A schedule period of {p} s (must be above 0)"
            );
        }
        for (i, (offset, _)) in self.entries.iter().enumerate() {
            anyhow::ensure!(
                offset.is_finite() && *offset >= 0.0,
                "Schedule entry {i} is at {offset} s (finite, not negative)"
            );
            if i > 0 {
                anyhow::ensure!(
                    *offset >= self.entries[i - 1].0,
                    "Schedule offsets must rise (entry {i}: {offset} after {})",
                    self.entries[i - 1].0
                );
            }
            if let Some(p) = self.period {
                anyhow::ensure!(
                    *offset < p,
                    "Schedule entry {i} at {offset} s is past the period of {p} s"
                );
            }
        }
        Ok(())
    }

    /// Time of cycle `cycle`'s entry `index`, exactly (in `f64`).
    fn when(&self, cycle: i64, index: usize) -> f64 {
        let offset = f64::from(self.entries[index].0);
        match self.period {
            Some(p) => cycle as f64 * f64::from(p) + offset,
            None => offset,
        }
    }

    /// Indices of the entries whose time falls in `(from, to]`, oldest
    /// first, every cycle crossed included (appended to `out`).
    ///
    /// Cycles count from 0: a periodic schedule has nothing before time 0.
    /// Calling it for consecutive frames `(t0, t1]`, `(t1, t2]`, ... gives
    /// every entry exactly once. A seek back is the caller's to handle with
    /// [`Self::alive`]; `from >= to` and NaNs give nothing.
    pub fn due(&self, from: f32, to: f32, out: &mut Vec<usize>) {
        if from.partial_cmp(&to) != Some(std::cmp::Ordering::Less) || self.entries.is_empty() {
            return;
        }
        let (from, to) = (f64::from(from), f64::from(to));
        let mut hits: Vec<(f64, usize)> = Vec::new();
        match self.period {
            None => {
                for index in 0..self.entries.len() {
                    let at = self.when(0, index);
                    if at > from && at <= to {
                        hits.push((at, index));
                    }
                }
            }
            Some(_) => {
                for index in 0..self.entries.len() {
                    for cycle in self.cycles_between(index, from, to) {
                        hits.push((self.when(cycle, index), index));
                    }
                }
            }
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        out.extend(hits.into_iter().map(|(_, index)| index));
    }

    /// The cycles in which entry `index` falls in `(from, to]`.
    fn cycles_between(&self, index: usize, from: f64, to: f64) -> std::ops::RangeInclusive<i64> {
        let p = f64::from(self.period.expect("periodic"));
        let offset = f64::from(self.entries[index].0);
        // The first cycle after `from`: start from the estimate and correct
        // for rounding.
        let mut first = (((from - offset) / p).floor() as i64).saturating_add(1);
        while self.when(first - 1, index) > from {
            first -= 1;
        }
        while self.when(first, index) <= from {
            first += 1;
        }
        let mut last = ((to - offset) / p).floor() as i64;
        while self.when(last + 1, index) <= to {
            last += 1;
        }
        while last >= first && self.when(last, index) > to {
            last -= 1;
        }
        first.max(0)..=last
    }

    /// Entries alive at `time`, with their ages, given how long each lasts:
    /// what to respawn after a seek (appended to `out` as (index, age)).
    ///
    /// An entry is alive from its time (age 0, so one due at exactly `time`
    /// counts) until `duration` later (exclusive). Oldest first. A duration
    /// longer than the period yields the same entry once per live cycle.
    pub fn alive(&self, time: f32, duration: impl Fn(&T) -> f32, out: &mut Vec<(usize, f32)>) {
        if !time.is_finite() {
            return;
        }
        let time = f64::from(time);
        let mut hits: Vec<(f64, usize, f32)> = Vec::new();
        for (index, (_, entry)) in self.entries.iter().enumerate() {
            let duration = duration(entry);
            if duration.is_nan() || duration <= 0.0 || !duration.is_finite() {
                continue;
            }
            let duration = f64::from(duration);
            match self.period {
                None => {
                    let at = self.when(0, index);
                    if at <= time && time < at + duration {
                        hits.push((at, index, (time - at) as f32));
                    }
                }
                Some(p) => {
                    // Cycles whose entry started in (time - duration, time].
                    let p = f64::from(p);
                    let offset = f64::from(self.entries[index].0);
                    let mut first =
                        (((time - duration - offset) / p).floor() as i64).saturating_add(1);
                    while self.when(first - 1, index) > time - duration {
                        first -= 1;
                    }
                    while self.when(first, index) <= time - duration {
                        first += 1;
                    }
                    let mut cycle = first.max(0);
                    while self.when(cycle, index) <= time {
                        let at = self.when(cycle, index);
                        hits.push((at, index, (time - at) as f32));
                        cycle += 1;
                    }
                }
            }
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        out.extend(hits.into_iter().map(|(_, index, age)| (index, age)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn periodic() -> Schedule<&'static str> {
        Schedule::periodic(10.0, vec![(1.0, "a"), (4.0, "b"), (4.0, "c"), (9.5, "d")])
    }

    fn due(s: &Schedule<&'static str>, from: f32, to: f32) -> Vec<usize> {
        let mut out = Vec::new();
        s.due(from, to, &mut out);
        out
    }

    #[test]
    fn due_is_open_closed_and_oldest_first() {
        let s = periodic();
        assert_eq!(due(&s, 0.0, 5.0), [0, 1, 2]);
        assert_eq!(due(&s, 1.0, 5.0), [1, 2], "(from excludes its start");
        assert_eq!(due(&s, 0.0, 1.0), [0], "to is included");
        assert_eq!(due(&s, 4.0, 4.0), Vec::<usize>::new(), "empty interval");
        assert_eq!(due(&s, 5.0, 4.0), Vec::<usize>::new());
        assert_eq!(due(&s, 1.5, 3.5), Vec::<usize>::new());
        assert_eq!(due(&s, 3.99, 4.0), [1, 2], "equal times keep entry order");
    }

    #[test]
    fn every_cycle_crossed_is_included() {
        let s = periodic();
        // Two and a bit cycles: 0..25.
        assert_eq!(
            due(&s, 0.0, 25.0),
            [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2],
            "in time order across cycles"
        );
        assert_eq!(
            due(&s, 9.5, 11.0),
            [0],
            "d is at 9.5 (excluded), a at 11 (not yet)"
        );
        assert_eq!(due(&s, 9.0, 11.0), [3, 0]);
        // Far from the start: still exact.
        let mut out = Vec::new();
        s.due(100_000.0, 100_010.0, &mut out);
        assert_eq!(out, [0, 1, 2, 3]);
    }

    #[test]
    fn consecutive_frames_give_each_entry_exactly_once() {
        let s = periodic();
        for dt in [0.016f32, 0.1, 0.5, 3.0, 12.5] {
            let mut count = vec![0u32; 4];
            let mut t = 0.0f32;
            let mut out = Vec::new();
            while t < 100.0 {
                let next = t + dt;
                out.clear();
                s.due(t, next, &mut out);
                for &i in &out {
                    count[i] += 1;
                }
                t = next;
            }
            // Whatever the frame cut, the total is the number of events in (0, t].
            let cycles = (t / 10.0).floor() as u32;
            let expected = |offset: f32| {
                (0..=cycles + 1)
                    .filter(|c| {
                        let at = *c as f32 * 10.0 + offset;
                        at > 0.0 && at <= t
                    })
                    .count() as u32
            };
            assert_eq!(
                count,
                [expected(1.0), expected(4.0), expected(4.0), expected(9.5)],
                "dt {dt}"
            );
        }
    }

    #[test]
    fn once_schedules_run_from_time_zero() {
        let s = Schedule::once(vec![(0.0, ()), (2.0, ()), (3.0, ())]);
        let mut out = Vec::new();
        s.due(-1.0, 0.0, &mut out);
        assert_eq!(out, [0], "an entry at 0 is due in (-1, 0]");
        out.clear();
        s.due(0.0, 10.0, &mut out);
        assert_eq!(out, [1, 2]);
        out.clear();
        s.due(10.0, 1000.0, &mut out);
        assert!(out.is_empty(), "once means once");
    }

    #[test]
    fn appends_and_ignores_bad_numbers() {
        let s = periodic();
        let mut out = vec![99];
        s.due(0.0, 2.0, &mut out);
        assert_eq!(out, [99, 0]);
        out.clear();
        s.due(f32::NAN, 5.0, &mut out);
        s.due(0.0, f32::NAN, &mut out);
        assert!(out.is_empty());
        let empty: Schedule<()> = Schedule::periodic(1.0, vec![]);
        empty.due(0.0, 100.0, &mut Vec::new());
    }

    fn alive(s: &Schedule<f32>, time: f32) -> Vec<(usize, f32)> {
        let mut out = Vec::new();
        s.alive(time, |d| *d, &mut out);
        out
    }

    #[test]
    fn alive_gives_what_to_respawn_after_a_seek() {
        // Entries carry their own duration.
        let s = Schedule::periodic(10.0, vec![(1.0, 2.0), (4.0, 5.0), (8.0, 0.5)]);
        assert_eq!(alive(&s, 0.5), []);
        assert_eq!(alive(&s, 1.0), [(0, 0.0)], "alive from its own instant");
        assert_eq!(alive(&s, 2.5), [(0, 1.5)]);
        assert_eq!(alive(&s, 3.0), [], "ends exclusive");
        assert_eq!(alive(&s, 6.0), [(1, 2.0)]);
        assert_eq!(alive(&s, 8.25), [(1, 4.25), (2, 0.25)], "oldest first");
        assert_eq!(alive(&s, 11.5), [(0, 0.5)], "next cycle");
        assert_eq!(alive(&s, 8.5), [(1, 4.5)], "the third ended at 8.5");
        assert_eq!(alive(&s, 9.0), [], "and the second at 9");
        // Seeking and asking again gives the same answer.
        assert_eq!(alive(&s, 6.0), alive(&s, 6.0));
        assert_eq!(alive(&s, 1006.0), [(1, 2.0)]);
    }

    #[test]
    fn long_entries_overlap_their_own_next_cycle() {
        // Lasts 25 s on a 10 s period: up to three overlap.
        let s = Schedule::periodic(10.0, vec![(2.0, 25.0)]);
        assert_eq!(alive(&s, 5.0), [(0, 3.0)]);
        assert_eq!(alive(&s, 15.0), [(0, 13.0), (0, 3.0)]);
        assert_eq!(alive(&s, 25.0), [(0, 23.0), (0, 13.0), (0, 3.0)]);
        assert_eq!(
            alive(&s, 27.0),
            [(0, 15.0), (0, 5.0)],
            "the first (age 25) just ended"
        );
    }

    #[test]
    fn alive_for_once_schedules_and_bad_durations() {
        let s = Schedule::once(vec![(1.0, 2.0), (5.0, 0.0), (6.0, -1.0), (7.0, f32::NAN)]);
        assert_eq!(alive(&s, 1.5), [(0, 0.5)]);
        assert_eq!(alive(&s, 100.0), []);
        assert_eq!(alive(&s, 5.0), [], "zero-length entries are never alive");
        assert_eq!(alive(&s, f32::NAN), []);
    }

    #[test]
    fn schedules_are_checked() {
        assert!(periodic().validate().is_ok());
        assert!(
            Schedule::once(vec![(0.0, ()), (0.0, ()), (3.0, ())])
                .validate()
                .is_ok()
        );
        assert!(Schedule::periodic(0.0, vec![(0.0, ())]).validate().is_err());
        assert!(
            Schedule::periodic(f32::NAN, vec![(0.0, ())])
                .validate()
                .is_err()
        );
        assert!(
            Schedule::periodic(5.0, vec![(5.0, ())]).validate().is_err(),
            "past the period"
        );
        assert!(
            Schedule::once(vec![(2.0, ()), (1.0, ())])
                .validate()
                .is_err()
        );
        assert!(Schedule::once(vec![(-1.0, ())]).validate().is_err());
        assert!(
            Schedule::once(vec![(f32::INFINITY, ())])
                .validate()
                .is_err()
        );
    }
}
