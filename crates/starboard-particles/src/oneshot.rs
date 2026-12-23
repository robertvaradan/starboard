//! Age-driven bursts. Every state is a pure function of the burst's age, so
//! replay, seeking and slow motion need no saved GPU state.
//!
//! The game names its kinds (a small impact, a large blast, ...) and says
//! which programs each runs; starboard keeps the pool, ages, culls and
//! uploads. The pool follows the semantics of the first game's explosion
//! pool (see `docs/spacesim-parity.md`):
//!
//! - [`Bursts::spawn`] validates, refuses finished bursts, and when the pool
//!   is full culls the lowest [`Kind::rank`] (the first of equals) for a
//!   burst that ranks strictly higher; otherwise the new burst is dropped.
//! - [`Bursts::advance`] ages every burst, then removes the finished ones
//!   keeping the order of the rest.
//! - A culled burst's slot is filled by the last one (`swap_remove`).
//!
//! # Slots
//!
//! Every program a burst runs gets a region of the particle states
//! (`capacity × the program's slots`), taken lazily from the base's
//! [`SlotAllocator`](crate::base::SlotAllocator) by the first
//! [`Bursts::upload`] that needs it. Instance `j` of a program (the `j`th
//! live burst, in pool order, among those running it) owns the slots
//! `region.start + j * slots ..`. Nothing is stored between frames: the
//! states are recomputed from the ages, so a burst that moves in the pool
//! simply writes elsewhere.
use crate::base::cpu::{Ask, Rank};
use crate::base::{CpuBudget, Particles, ProgramId, SbInstance};
use anyhow::{Context, Result, bail, ensure};
use glam::{Mat4, Quat, Vec3};
use std::ops::Range;

pub trait Kind: Copy + Eq + 'static {
    /// Seconds until a burst of this kind is finished.
    fn duration(self) -> f32;
    /// Written to `SbInstance.time.y`.
    fn id(self) -> u32;
    /// Higher survives when the pool is full (e.g. by kind, then larger,
    /// then younger). Compared as a tuple, first to last; the values must be
    /// finite.
    fn rank(self, burst: &Burst<Self>) -> (u8, f32, f32);
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Burst<K> {
    pub kind: K,
    pub position: Vec3,
    /// Must be normalised.
    pub orientation: Quat,
    /// Uniform, above zero.
    pub scale: f32,
    pub age: f32,
    /// World-space drift.
    pub velocity: Vec3,
    /// Horizontal plane to land on; None is free flight.
    pub ground: Option<f32>,
    /// `SbInstance.params`, the game's.
    pub params: [[f32; 4]; 2],
}
impl<K: Kind> Burst<K> {
    /// A burst of age 0 at `position`, unrotated, of scale 1 and at rest.
    pub fn new(kind: K, position: Vec3) -> Self {
        Self {
            kind,
            position,
            orientation: Quat::IDENTITY,
            scale: 1.0,
            age: 0.0,
            velocity: Vec3::ZERO,
            ground: None,
            params: [[0.0; 4]; 2],
        }
    }

    /// Checks everything a pool relies on: finite values, a normalised
    /// orientation, a positive scale, a non-negative age.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.position.is_finite()
                && self.orientation.is_finite()
                && self.orientation.is_normalized()
                && self.scale.is_finite()
                && self.scale > 0.0
                && self.age.is_finite()
                && self.age >= 0.0
                && self.velocity.is_finite()
                && self.ground.is_none_or(f32::is_finite)
                && self.params.iter().flatten().all(|v| v.is_finite()),
            "Invalid burst transform, age or parameters"
        );
        let rank = self.kind.rank(self);
        ensure!(
            rank.1.is_finite() && rank.2.is_finite(),
            "A burst's rank must be finite"
        );
        Ok(())
    }

    /// `Mat4::from_scale_rotation_translation(splat(scale), orientation,
    /// position)`: the instance's transform.
    pub fn transform(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            Vec3::splat(self.scale),
            self.orientation,
            self.position,
        )
    }

    fn instance(&self, first: u32, slots: u32) -> SbInstance {
        SbInstance {
            transform: self.transform().to_cols_array_2d(),
            time: [
                self.age,
                self.kind.id() as f32,
                if self.ground.is_some() { 1.0 } else { 0.0 },
                0.0,
            ],
            motion: [
                self.velocity.x,
                self.velocity.y,
                self.velocity.z,
                self.ground.unwrap_or(0.0),
            ],
            slots: [first, slots, 0, 0],
            params: self.params,
        }
    }
}

/// What [`Bursts::spawn`] did with a valid burst.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spawned {
    /// There was room.
    Added,
    /// The pool was full and a lower-ranked burst made way.
    Replaced,
    /// The pool was full and nothing in it ranks lower: the burst is gone.
    Dropped,
}

pub struct Bursts<K: Kind> {
    capacity: usize,
    live: Vec<Burst<K>>,
    programs: Vec<(K, Vec<ProgramId>)>,
    /// A region of state slots per program, taken at the first upload.
    regions: Vec<(ProgramId, Range<u32>)>,
    /// The CPU path's budget for every burst, and this pool's number among
    /// the bursts that share one.
    cpu_budget: CpuBudget,
    pool: u32,
}

/// Numbers the pools.
static POOLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
impl<K: Kind> Bursts<K> {
    /// A pool of at most `capacity` live bursts. With 0 every burst is
    /// dropped.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            live: Vec::new(),
            programs: Vec::new(),
            regions: Vec::new(),
            cpu_budget: CpuBudget::default(),
            pool: POOLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// The priority and scale of this pool's bursts in the CPU path's budget
    /// (see [`CpuBudget`]); among themselves they are kept by
    /// [`Kind::rank`]. Ignored on the GPU path.
    pub fn set_cpu_budget(&mut self, budget: CpuBudget) {
        self.cpu_budget = budget;
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Programs (from `Particles::add_program`) bursts of this kind run;
    /// replaces an earlier list for the kind. They run in program order, not
    /// the order given.
    pub fn set_programs(&mut self, kind: K, programs: &[ProgramId]) {
        let mut list = programs.to_vec();
        list.sort();
        list.dedup();
        match self.programs.iter_mut().find(|(k, _)| *k == kind) {
            Some((_, existing)) => *existing = list,
            None => self.programs.push((kind, list)),
        }
    }

    /// Culls the lowest-ranked burst when full, or drops this one.
    pub fn spawn(&mut self, burst: Burst<K>) -> Result<Spawned> {
        burst.validate()?;
        ensure!(
            burst.age < burst.kind.duration(),
            "Cannot spawn an already finished burst"
        );
        if self.live.len() >= self.capacity {
            let Some(weakest) = self
                .live
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    a.kind
                        .rank(a)
                        .partial_cmp(&b.kind.rank(b))
                        .expect("Validated ranks are finite")
                })
                .map(|(index, _)| index)
            else {
                return Ok(Spawned::Dropped);
            };
            if burst.kind.rank(&burst) <= self.live[weakest].kind.rank(&self.live[weakest]) {
                return Ok(Spawned::Dropped);
            }
            self.live.swap_remove(weakest);
            self.live.push(burst);
            return Ok(Spawned::Replaced);
        }
        self.live.push(burst);
        Ok(Spawned::Added)
    }

    /// Ages every burst and removes finished ones. Not called while paused.
    pub fn advance(&mut self, seconds: f32) -> Result<()> {
        ensure!(
            seconds.is_finite() && seconds >= 0.0,
            "Burst delta must be finite and nonnegative"
        );
        for burst in &mut self.live {
            burst.age += seconds;
        }
        self.live.retain(|burst| burst.age < burst.kind.duration());
        Ok(())
    }

    pub fn clear(&mut self) {
        self.live.clear();
    }

    /// Moves every burst into a new frame (floating origin):
    /// `new = rotation * (old - pivot)`. Ground planes no longer apply.
    /// Orientations are not renormalised, as in the first game; a rotation
    /// that is not a unit quaternion makes later spawns of the same values
    /// invalid.
    pub fn reframe(&mut self, pivot: Vec3, rotation: Quat) {
        for burst in &mut self.live {
            burst.position = rotation * (burst.position - pivot);
            burst.orientation = rotation * burst.orientation;
            burst.velocity = rotation * burst.velocity;
            burst.ground = None;
        }
    }

    pub fn as_slice(&self) -> &[Burst<K>] {
        &self.live
    }

    /// The state slots reserved for a program, once an upload needed it.
    pub fn region(&self, program: ProgramId) -> Option<Range<u32>> {
        self.regions
            .iter()
            .find(|(p, _)| *p == program)
            .map(|(_, r)| r.clone())
    }

    fn programs_of(&self, kind: K) -> Result<&[ProgramId]> {
        self.programs
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, p)| p.as_slice())
            .with_context(|| format!("No programs set for burst kind {}", kind.id()))
    }

    /// Every program some live burst runs, in program order.
    fn programs_in_use(&self) -> Result<Vec<ProgramId>> {
        let mut used = Vec::new();
        for burst in &self.live {
            used.extend_from_slice(self.programs_of(burst.kind)?);
        }
        used.sort();
        used.dedup();
        Ok(used)
    }

    /// The instances of one program, in pool order, placed in `first..` with
    /// `slots` each.
    fn instances_of(&self, program: ProgramId, first: u32, slots: u32) -> Result<Vec<SbInstance>> {
        let mut instances = Vec::new();
        for burst in &self.live {
            if self.programs_of(burst.kind)?.contains(&program) {
                let at = u32::try_from(instances.len())
                    .ok()
                    .and_then(|j| j.checked_mul(slots))
                    .and_then(|offset| first.checked_add(offset))
                    .context("Burst slots overflow")?;
                instances.push(burst.instance(at, slots));
            }
        }
        Ok(instances)
    }

    /// What each of [`Self::instances_of`]'s instances asks of the CPU budget.
    fn asks_of(&self, program: ProgramId) -> Result<Vec<Ask>> {
        let mut asks = Vec::new();
        for (index, burst) in self.live.iter().enumerate() {
            if self.programs_of(burst.kind)?.contains(&program) {
                asks.push(Ask {
                    rank: Some(Rank {
                        rank: burst.kind.rank(burst),
                        burst: u64::from(self.pool) << 32 | index as u64,
                    }),
                    ..self.cpu_budget.into()
                });
            }
        }
        Ok(asks)
    }

    /// Queues this frame's instances: for each program some live burst runs,
    /// in program order, one dispatch with the bursts running it in pool
    /// order. Takes each program's region of state slots from `particles`
    /// the first time (an error if no gap is long enough). Queues nothing
    /// when no burst is live.
    ///
    /// One `Bursts` belongs to one `Particles`: its regions are slots of
    /// that one's state buffer. If this fails part-way (a frame's capacity
    /// used up), the programs before are queued.
    pub fn upload(&mut self, particles: &mut Particles, queue: &wgpu::Queue) -> Result<()> {
        if self.live.is_empty() {
            return Ok(());
        }
        let used = self.programs_in_use()?;
        for program in used {
            let slots = particles
                .program_slots(program)
                .context("A burst kind runs a program these particles do not have")?;
            let region = match self.region(program) {
                Some(region) => region,
                None => {
                    let want = u32::try_from(self.capacity)
                        .ok()
                        .and_then(|n| n.checked_mul(slots));
                    let Some(region) = want.and_then(|n| particles.allocate_slots(n)) else {
                        bail!(
                            "No room for {} bursts of {slots} slots in the particle states",
                            self.capacity
                        );
                    };
                    self.regions.push((program, region.clone()));
                    region
                }
            };
            let instances = self.instances_of(program, region.start, slots)?;
            if particles.is_cpu() {
                let asks = self.asks_of(program)?;
                particles.queue_budgeted(queue, program, &instances, Some(&asks))?;
            } else {
                particles.queue_instances(queue, program, &instances)?;
            }
        }
        Ok(())
    }

    /// Gives the regions back to `particles` (before dropping the pool or
    /// reusing the particles) and clears the pool.
    pub fn release(&mut self, particles: &mut Particles) {
        for (_, region) in self.regions.drain(..) {
            particles.free_slots(region);
        }
        self.live.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Test {
        Puff,
        Blast,
        Huge,
    }
    impl Kind for Test {
        fn duration(self) -> f32 {
            match self {
                Test::Puff => 1.0,
                Test::Blast => 4.0,
                Test::Huge => 10.0,
            }
        }
        fn id(self) -> u32 {
            self as u32 + 7
        }
        fn rank(self, burst: &Burst<Self>) -> (u8, f32, f32) {
            (self as u8, burst.scale, 1.0 - burst.age / self.duration())
        }
    }
    fn burst(kind: Test) -> Burst<Test> {
        Burst::new(kind, Vec3::ZERO)
    }

    #[test]
    fn lifecycle_and_invalid_input_are_explicit() {
        let mut bursts = Bursts::new(4);
        let mut bad = burst(Test::Puff);
        bad.position = Vec3::NAN;
        assert!(bursts.spawn(bad).is_err());
        for edit in [
            |b: &mut Burst<Test>| b.orientation = Quat::from_xyzw(0.0, 0.0, 0.0, 2.0),
            |b: &mut Burst<Test>| b.scale = 0.0,
            |b: &mut Burst<Test>| b.scale = f32::INFINITY,
            |b: &mut Burst<Test>| b.age = -0.1,
            |b: &mut Burst<Test>| b.age = f32::NAN,
            |b: &mut Burst<Test>| b.velocity = Vec3::INFINITY,
            |b: &mut Burst<Test>| b.ground = Some(f32::NAN),
            |b: &mut Burst<Test>| b.params[1][2] = f32::NAN,
            |b: &mut Burst<Test>| b.age = 1.0, // as old as a puff lasts
        ] {
            let mut b = burst(Test::Puff);
            edit(&mut b);
            assert!(bursts.spawn(b).is_err(), "{b:?}");
        }
        assert!(bursts.as_slice().is_empty(), "invalid bursts are not added");
        for _ in 0..4 {
            assert_eq!(bursts.spawn(burst(Test::Puff)).unwrap(), Spawned::Added);
        }
        assert_eq!(
            bursts.spawn(burst(Test::Puff)).unwrap(),
            Spawned::Dropped,
            "equal rank does not replace"
        );
        assert!(bursts.advance(f32::NAN).is_err());
        assert!(bursts.advance(-1.0).is_err());
        assert!(bursts.advance(f32::INFINITY).is_err());
        bursts.advance(0.0).unwrap();
        assert_eq!(bursts.as_slice().len(), 4);
        bursts.advance(1.0).unwrap();
        assert!(bursts.as_slice().is_empty());
        bursts.spawn(burst(Test::Blast)).unwrap();
        bursts.clear();
        assert!(bursts.as_slice().is_empty());
    }

    #[test]
    fn a_full_pool_culls_the_lowest_rank_and_ties_keep_the_first() {
        let mut bursts = Bursts::new(3);
        let mut a = burst(Test::Blast);
        a.scale = 2.0;
        let mut b = burst(Test::Blast);
        b.scale = 1.0;
        b.position = Vec3::X;
        let mut c = burst(Test::Blast);
        c.scale = 1.0;
        c.position = Vec3::Y;
        for x in [a, b, c] {
            bursts.spawn(x).unwrap();
        }
        // The first of the two equal minima (b) goes; the last (c) fills its place.
        let mut d = burst(Test::Blast);
        d.scale = 3.0;
        d.position = Vec3::Z;
        assert_eq!(bursts.spawn(d).unwrap(), Spawned::Replaced);
        let positions: Vec<Vec3> = bursts.as_slice().iter().map(|b| b.position).collect();
        assert_eq!(positions, [Vec3::ZERO, Vec3::Y, Vec3::Z]);
        // Younger outranks older at equal kind and scale; a puff never beats a blast.
        let mut weak = burst(Test::Puff);
        weak.scale = 100.0;
        assert_eq!(bursts.spawn(weak).unwrap(), Spawned::Dropped);
        // Kind dominates scale.
        let mut huge = burst(Test::Huge);
        huge.scale = 0.1;
        assert_eq!(bursts.spawn(huge).unwrap(), Spawned::Replaced);
        assert!(bursts.as_slice().iter().any(|b| b.kind == Test::Huge));
    }

    #[test]
    fn remaining_life_ranks_last_and_advance_keeps_the_order() {
        let mut bursts = Bursts::new(3);
        for (i, age) in [0.0f32, 2.0, 3.5].into_iter().enumerate() {
            let mut b = burst(Test::Blast);
            b.age = age;
            b.position = Vec3::splat(i as f32);
            bursts.spawn(b).unwrap();
        }
        // Equal kind and scale: the oldest (least life left) is the weakest.
        let fresh = burst(Test::Blast);
        assert_eq!(bursts.spawn(fresh).unwrap(), Spawned::Replaced);
        assert!(bursts.as_slice().iter().all(|b| b.age < 3.5));
        // Removal keeps the relative order of what is left.
        let before: Vec<Vec3> = bursts.as_slice().iter().map(|b| b.position).collect();
        bursts.advance(2.5).unwrap();
        let after: Vec<Vec3> = bursts.as_slice().iter().map(|b| b.position).collect();
        assert_eq!(after.len(), 2);
        let kept: Vec<Vec3> = before.into_iter().filter(|p| after.contains(p)).collect();
        assert_eq!(kept, after);
    }

    #[test]
    fn capacity_zero_drops_everything() {
        let mut bursts = Bursts::new(0);
        assert_eq!(bursts.spawn(burst(Test::Blast)).unwrap(), Spawned::Dropped);
        assert!(bursts.as_slice().is_empty());
    }

    #[test]
    fn reframe_moves_bursts_and_forgets_the_ground() {
        let mut bursts = Bursts::new(2);
        let mut b = burst(Test::Blast);
        b.position = Vec3::new(3.0, 1.0, 0.0);
        b.velocity = Vec3::X;
        b.ground = Some(0.5);
        bursts.spawn(b).unwrap();
        let rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let pivot = Vec3::new(1.0, 1.0, 0.0);
        bursts.reframe(pivot, rotation);
        let moved = bursts.as_slice()[0];
        assert_eq!(moved.position, rotation * (b.position - pivot));
        assert_eq!(moved.velocity, rotation * Vec3::X);
        assert_eq!(moved.orientation, rotation * Quat::IDENTITY);
        assert_eq!(moved.ground, None);
    }

    /// Programs are made by a `Particles`; the CPU tests only need distinct
    /// ordered ids.
    fn id(n: u32) -> ProgramId {
        ProgramId(n)
    }

    #[test]
    fn instances_follow_spacesim_layout() {
        let mut bursts = Bursts::new(8);
        let (p0, p1) = (id(0), id(1));
        bursts.set_programs(Test::Blast, &[p1, p0]);
        bursts.set_programs(Test::Puff, &[p1]);
        let mut a = burst(Test::Blast);
        a.position = Vec3::new(1.0, 2.0, 3.0);
        a.orientation = Quat::from_rotation_z(0.5);
        a.scale = 2.0;
        a.age = 0.25;
        a.velocity = Vec3::new(0.5, -1.0, 2.0);
        a.ground = Some(-4.0);
        a.params = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]];
        let b = burst(Test::Puff);
        let c = burst(Test::Blast);
        for x in [a, b, c] {
            bursts.spawn(x).unwrap();
        }
        assert_eq!(bursts.programs_in_use().unwrap(), [p0, p1]);
        // p0 runs the two blasts (a, c) in pool order, 601 slots each.
        let first = bursts.instances_of(p0, 1000, 601).unwrap();
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].slots, [1000, 601, 0, 0]);
        assert_eq!(first[1].slots, [1000 + 601, 601, 0, 0]);
        assert_eq!(
            first[0].transform,
            Mat4::from_scale_rotation_translation(Vec3::splat(2.0), a.orientation, a.position)
                .to_cols_array_2d()
        );
        assert_eq!(first[0].time, [0.25, Test::Blast.id() as f32, 1.0, 0.0]);
        assert_eq!(first[0].motion, [0.5, -1.0, 2.0, -4.0]);
        assert_eq!(first[0].params, a.params);
        assert_eq!(first[1].time, [0.0, Test::Blast.id() as f32, 0.0, 0.0]);
        assert_eq!(first[1].motion, [0.0, 0.0, 0.0, 0.0]);
        // p1 runs all three.
        let second = bursts.instances_of(p1, 5000, 58).unwrap();
        assert_eq!(second.len(), 3);
        assert_eq!(second[2].slots[0], 5000 + 2 * 58);
        assert_eq!(second[1].time[1], Test::Puff.id() as f32);
    }

    #[test]
    fn a_kind_without_programs_is_an_error() {
        let mut bursts = Bursts::new(2);
        bursts.spawn(burst(Test::Puff)).unwrap();
        assert!(bursts.programs_in_use().is_err());
        bursts.set_programs(Test::Puff, &[]);
        assert!(bursts.programs_in_use().unwrap().is_empty());
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod gpu_tests {
    use super::*;
    use crate::base::gpu_tests::{Rig, gpu, recipe};
    use crate::base::{Config, Layout};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Shot {
        Short,
        Long,
    }
    impl Kind for Shot {
        fn duration(self) -> f32 {
            match self {
                Shot::Short => 1.0,
                Shot::Long => 4.0,
            }
        }
        fn id(self) -> u32 {
            self as u32 + 1
        }
        fn rank(self, burst: &Burst<Self>) -> (u8, f32, f32) {
            (self as u8, burst.scale, 1.0 - burst.age / self.duration())
        }
    }

    const PART: &str = "
    fn part_update(i: SbInstance, local: u32, slot: u32) {
        sb_write(slot, i.transform, vec4(i.time.x, i.time.y, i.time.z, f32(local)),
            vec4(i.motion.w, f32(slot), i.params[0].x, i.params[1].w));
    }";

    fn expected(burst: &Burst<Shot>, local: u32, slot: u32) -> [f32; 24] {
        let mut out = [0.0; 24];
        out[..16].copy_from_slice(&burst.transform().to_cols_array());
        out[16..20].copy_from_slice(&[
            burst.age,
            burst.kind.id() as f32,
            if burst.ground.is_some() { 1.0 } else { 0.0 },
            local as f32,
        ]);
        out[20..24].copy_from_slice(&[
            burst.ground.unwrap_or(0.0),
            slot as f32,
            burst.params[0][0],
            burst.params[1][3],
        ]);
        out
    }

    #[test]
    fn upload_places_each_burst_in_its_slots_and_follows_the_pool() {
        let Some(g) = gpu() else { return };
        let mut rig = Rig::plain(g, Config::new(64));
        let particles = rig.p();
        let mut part = Layout::default();
        part.add("part", 3);
        let program_p = particles
            .add_program(&part, &[recipe("part", PART)])
            .unwrap();
        let mut echo = Layout::default();
        echo.add("part", 2);
        let program_q = particles
            .add_program(&echo, &[recipe("part", PART)])
            .unwrap();
        let mut bursts = Bursts::new(4);
        bursts.set_programs(Shot::Short, &[program_p]);
        bursts.set_programs(Shot::Long, &[program_q, program_p]);

        let at = |kind, x: f32, age: f32, ground: Option<f32>| Burst {
            position: Vec3::new(x, 1.0, 2.0),
            orientation: Quat::from_rotation_y(0.5),
            scale: 2.0,
            age,
            velocity: Vec3::new(0.5, 0.25, -1.0),
            ground,
            params: [[x, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, x * 2.0]],
            ..Burst::new(kind, Vec3::ZERO)
        };
        let live = [
            at(Shot::Short, 1.0, 0.25, None),
            at(Shot::Long, 2.0, 0.5, Some(-3.0)),
            at(Shot::Short, 3.0, 0.75, None),
        ];
        for burst in live {
            bursts.spawn(burst).unwrap();
        }
        let queue = rig.g.queue.clone();
        bursts.upload(rig.p(), &queue).unwrap();
        rig.frame();
        // Program P got states 0..12, program Q 12..20 (taken in program order).
        assert_eq!(bursts.region(program_p), Some(0..12));
        assert_eq!(bursts.region(program_q), Some(12..20));
        let states = rig.states(0, 20);
        let check = |slot: u32, burst: &Burst<Shot>, local: u32| {
            let at = slot as usize * 24;
            assert_eq!(
                states[at..at + 24],
                expected(burst, local, slot),
                "slot {slot}"
            );
        };
        // P runs all three bursts in pool order, 3 slots each.
        for (j, burst) in live.iter().enumerate() {
            for local in 0..3 {
                check(j as u32 * 3 + local, burst, local);
            }
        }
        // Q runs the long one, 2 slots, at its region start.
        for local in 0..2 {
            check(12 + local, &live[1], local);
        }

        // Two seconds on: both short bursts are gone, the long one moves up the pool.
        bursts.advance(1.0).unwrap();
        assert_eq!(bursts.as_slice().len(), 1);
        bursts.upload(rig.p(), &queue).unwrap();
        rig.frame();
        let states = rig.states(0, 20);
        let mut aged = live[1];
        aged.age += 1.0;
        for local in 0..3 {
            let at = local as usize * 24;
            assert_eq!(states[at..at + 24], expected(&aged, local, local));
        }
        for local in 0..2 {
            let at = (12 + local as usize) * 24;
            assert_eq!(states[at..at + 24], expected(&aged, local, 12 + local));
        }

        // Nothing live: nothing queued, nothing changes.
        bursts.clear();
        bursts.upload(rig.p(), &queue).unwrap();
        rig.frame();
        assert_eq!(rig.states(0, 20), states);

        // The regions go back.
        let free_before = rig.p().allocator().free_slots();
        bursts.release(rig.p());
        assert_eq!(rig.p().allocator().free_slots(), free_before + 20);
    }

    #[test]
    fn upload_reports_a_state_buffer_that_is_too_small() {
        let Some(g) = gpu() else { return };
        let mut rig = Rig::plain(g, Config::new(10));
        let mut part = Layout::default();
        part.add("part", 3);
        let program = rig.p().add_program(&part, &[recipe("part", PART)]).unwrap();
        let mut bursts = Bursts::new(4);
        bursts.set_programs(Shot::Short, &[program]);
        bursts.spawn(Burst::new(Shot::Short, Vec3::ZERO)).unwrap();
        let queue = rig.g.queue.clone();
        let error = bursts.upload(rig.p(), &queue).unwrap_err();
        assert!(error.to_string().contains("No room"), "{error:#}");
    }
}
