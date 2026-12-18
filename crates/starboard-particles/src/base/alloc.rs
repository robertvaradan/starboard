//! Ranges of one large state buffer, for instances that come and go.
use std::ops::Range;

/// Hands out ranges of one large state buffer (emitters that come and go).
///
/// First fit by lowest address, so the same calls always give the same
/// ranges. Freed ranges merge with free neighbours. A range stays where it
/// was allocated until it is freed.
#[derive(Clone, Debug)]
pub struct SlotAllocator {
    capacity: u32,
    /// Free ranges, sorted, never empty, never touching each other.
    free: Vec<Range<u32>>,
}

impl SlotAllocator {
    pub fn new(capacity: u32) -> Self {
        Self {
            capacity,
            free: if capacity > 0 {
                std::iter::once(0..capacity).collect()
            } else {
                Vec::new()
            },
        }
    }

    /// Total slots managed.
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Slots not handed out (they may be spread over several gaps).
    pub fn free_slots(&self) -> u32 {
        self.free.iter().map(|r| r.end - r.start).sum()
    }

    /// The longest range [`SlotAllocator::allocate`] could give now.
    pub fn largest_free(&self) -> u32 {
        self.free.iter().map(|r| r.end - r.start).max().unwrap_or(0)
    }

    /// The lowest free range of `slots` slots, or None when no gap is long
    /// enough (or `slots` is 0).
    pub fn allocate(&mut self, slots: u32) -> Option<Range<u32>> {
        if slots == 0 {
            return None;
        }
        let index = self.free.iter().position(|r| r.end - r.start >= slots)?;
        let gap = &mut self.free[index];
        let range = gap.start..gap.start + slots;
        gap.start += slots;
        if gap.start == gap.end {
            self.free.remove(index);
        }
        Some(range)
    }

    /// Gives back a range from [`SlotAllocator::allocate`]. Freeing an
    /// empty range does nothing.
    ///
    /// # Panics
    ///
    /// If the range is outside the buffer or overlaps free slots (freed
    /// twice, or never allocated): continuing would hand one slot to two
    /// instances.
    pub fn free(&mut self, range: Range<u32>) {
        if range.start >= range.end {
            assert!(
                range.start == range.end,
                "SlotAllocator::free: reversed range {range:?}"
            );
            return;
        }
        assert!(
            range.end <= self.capacity,
            "SlotAllocator::free: {range:?} is outside the {} slots",
            self.capacity
        );
        // First free range that starts at or after this one's end.
        let next = self.free.partition_point(|r| r.start < range.end);
        let touches_next = next < self.free.len() && self.free[next].start == range.end;
        let touches_previous = next > 0 && self.free[next - 1].end == range.start;
        assert!(
            next == 0 || self.free[next - 1].end <= range.start,
            "SlotAllocator::free: {range:?} overlaps free slots"
        );
        match (touches_previous, touches_next) {
            (true, true) => {
                self.free[next - 1].end = self.free[next].end;
                self.free.remove(next);
            }
            (true, false) => self.free[next - 1].end = range.end,
            (false, true) => self.free[next].start = range.start,
            (false, false) => self.free.insert(next, range),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_lowest_first_and_exhausts() {
        let mut a = SlotAllocator::new(10);
        assert_eq!(a.allocate(4), Some(0..4));
        assert_eq!(a.allocate(4), Some(4..8));
        assert_eq!(a.allocate(3), None, "only 2 left");
        assert_eq!(a.allocate(0), None);
        assert_eq!(a.allocate(2), Some(8..10));
        assert_eq!(a.allocate(1), None);
        assert_eq!(a.free_slots(), 0);
        assert_eq!(a.largest_free(), 0);
        assert!(SlotAllocator::new(0).allocate(1).is_none());
    }

    #[test]
    fn freed_ranges_coalesce_and_are_reused() {
        let mut a = SlotAllocator::new(12);
        let r: Vec<_> = (0..4).map(|_| a.allocate(3).unwrap()).collect();
        a.free(r[1].clone());
        a.free(r[3].clone());
        assert_eq!(a.largest_free(), 3);
        assert_eq!(a.allocate(4), None, "two gaps of 3 are not one of 4");
        a.free(r[2].clone());
        assert_eq!(a.largest_free(), 9, "1, 2 and 3 merged");
        assert_eq!(a.allocate(4), Some(3..7));
        a.free(r[0].clone());
        a.free(3..7);
        assert_eq!(a.free_slots(), 12);
        assert_eq!(a.largest_free(), 12);
        assert_eq!(a.allocate(12), Some(0..12));
    }

    #[test]
    #[should_panic(expected = "overlaps free slots")]
    fn double_free_panics() {
        let mut a = SlotAllocator::new(8);
        let r = a.allocate(4).unwrap();
        a.free(r.clone());
        a.free(r);
    }

    #[test]
    #[should_panic(expected = "outside")]
    fn freeing_outside_panics() {
        SlotAllocator::new(8).free(6..9);
    }

    /// xorshift32: a tiny seeded generator, so runs repeat exactly.
    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }
        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
    }

    /// Random allocate and free against a bitmap: no slot is ever owned
    /// twice, the free list stays sorted and merged, and the counts agree.
    #[test]
    fn random_use_never_overlaps() {
        for seed in [1u32, 7, 99, 2024, 0xDEAD_BEEF] {
            let capacity = 500;
            let mut rng = Rng(seed);
            let mut a = SlotAllocator::new(capacity);
            let mut owned = vec![false; capacity as usize];
            let mut live: Vec<Range<u32>> = Vec::new();
            for step in 0..4000 {
                if live.is_empty() || rng.below(100) < 55 {
                    let want = 1 + rng.below(40);
                    let before = a.largest_free();
                    match a.allocate(want) {
                        Some(r) => {
                            assert_eq!(r.end - r.start, want);
                            for s in r.clone() {
                                assert!(
                                    !owned[s as usize],
                                    "slot {s} given twice (seed {seed}, step {step})"
                                );
                                owned[s as usize] = true;
                            }
                            live.push(r);
                        }
                        None => assert!(
                            before < want,
                            "refused {want} with {before} free in one gap"
                        ),
                    }
                } else {
                    let r = live.swap_remove(rng.below(live.len() as u32) as usize);
                    for s in r.clone() {
                        owned[s as usize] = false;
                    }
                    a.free(r);
                }
                let used = owned.iter().filter(|&&o| o).count() as u32;
                assert_eq!(a.free_slots(), capacity - used);
                for pair in a.free.windows(2) {
                    assert!(
                        pair[0].end < pair[1].start,
                        "free list not sorted and merged: {:?}",
                        a.free
                    );
                }
                assert!(a.free.iter().all(|r| r.start < r.end && r.end <= capacity));
                // The free list is exactly the slots the bitmap says are free.
                let mut listed = vec![false; capacity as usize];
                for r in &a.free {
                    for s in r.clone() {
                        listed[s as usize] = true;
                    }
                }
                assert!(listed.iter().zip(&owned).all(|(&f, &o)| f != o));
            }
            for r in live {
                a.free(r);
            }
            assert_eq!(a.free, vec![0..capacity]);
        }
    }
}
