//! The emitters' bookkeeping with no GPU in it: who owns which slots, what
//! is pending for the next frame, and the instances and `SbEmitter`s a
//! frame is made of.
use super::count::{Ring, SpawnCounter};
use super::desc::{EmitterDesc, Mode, Rate};
use super::gpu_emitter::GpuEmitter;
use crate::base::{CpuBudget, Particles, ProgramId, SbInstance, SlotAllocator};
use anyhow::{Result, bail, ensure};
use glam::{Mat4, Quat, Vec3};
use std::collections::BTreeMap;
use std::ops::Range;

/// The game's handle on an emitter. Handles of removed emitters never
/// match a later one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EmitterId(pub(crate) u32);

/// Where an emitter's slots come from: the base's allocator.
pub trait SlotSource {
    fn take_slots(&mut self, slots: u32) -> Option<Range<u32>>;
    fn give_slots(&mut self, range: Range<u32>);
    /// The longest gap, for error messages.
    fn largest_gap(&self) -> u32;
}
impl SlotSource for Particles {
    fn take_slots(&mut self, slots: u32) -> Option<Range<u32>> {
        self.allocate_slots(slots)
    }
    fn give_slots(&mut self, range: Range<u32>) {
        self.free_slots(range);
    }
    fn largest_gap(&self) -> u32 {
        self.allocator().largest_free()
    }
}
impl SlotSource for SlotAllocator {
    fn take_slots(&mut self, slots: u32) -> Option<Range<u32>> {
        self.allocate(slots)
    }
    fn give_slots(&mut self, range: Range<u32>) {
        self.free(range);
    }
    fn largest_gap(&self) -> u32 {
        self.largest_free()
    }
}

pub(crate) struct Entry {
    pub program: ProgramId,
    pub desc: EmitterDesc,
    pub range: Range<u32>,
    pub position: Vec3,
    pub orientation: Quat,
    /// The constant part of the GPU struct.
    pub gpu: GpuEmitter,
    /// The spawn window on the game's clock.
    pub from: Option<f32>,
    pub to: Option<f32>,
    pub counter: SpawnCounter,
    /// Simulated emitters only.
    pub ring: Option<Ring>,
    pub pending_due: u32,
    pub pending_dt: f32,
    /// Empty every slot at the next frame.
    pub reset: bool,
    /// The CPU path's budget; `None` is the program's.
    pub budget: Option<CpuBudget>,
}

/// One frame's worth of writes, made without touching the table (so a
/// failed queue leaves everything to be tried again).
pub(crate) struct FrameData {
    /// `sb_emitters`, from index 0 to the last live emitter.
    pub emitters: Vec<GpuEmitter>,
    /// One batch of instances per program, in program order.
    pub batches: Vec<(ProgramId, Vec<SbInstance>)>,
    /// Each batch's instances' CPU budgets.
    pub budgets: Vec<Vec<Option<CpuBudget>>>,
    rings: Vec<(usize, Ring)>,
}

pub(crate) struct Table {
    capacity: u32,
    entries: Vec<Option<Entry>>,
    generations: Vec<u16>,
    clock: f32,
}

impl Table {
    pub fn new(capacity: u32) -> Result<Self> {
        ensure!(
            (1..=u32::from(u16::MAX)).contains(&capacity),
            "Emitter capacity {capacity} (must be 1 to {})",
            u16::MAX
        );
        Ok(Self {
            capacity,
            entries: Vec::new(),
            generations: Vec::new(),
            clock: 0.0,
        })
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.entries.iter().flatten().count()
    }

    pub fn clock(&self) -> f32 {
        self.clock
    }

    fn id_of(&self, index: usize) -> EmitterId {
        EmitterId(u32::from(self.generations[index]) << 16 | index as u32)
    }

    fn index_of(&self, id: EmitterId) -> Option<usize> {
        let index = (id.0 & 0xffff) as usize;
        let generation = (id.0 >> 16) as u16;
        (self.entries.get(index)?.is_some() && self.generations[index] == generation)
            .then_some(index)
    }

    pub fn get(&self, id: EmitterId) -> Option<&Entry> {
        self.entries[self.index_of(id)?].as_ref()
    }

    pub fn get_mut(&mut self, id: EmitterId) -> Option<&mut Entry> {
        let index = self.index_of(id)?;
        self.entries[index].as_mut()
    }

    /// Places an emitter of `program` (which has `program_slots` slots per
    /// instance): checks it, takes its slots, and finds it an index. Nothing
    /// is kept when it fails.
    pub fn add(
        &mut self,
        slots: &mut impl SlotSource,
        program: ProgramId,
        program_slots: u32,
        desc: EmitterDesc,
        position: Vec3,
        orientation: Quat,
    ) -> Result<EmitterId> {
        desc.validate()?;
        ensure!(
            position.is_finite() && orientation.is_finite() && orientation.length_squared() > 0.0,
            "Emitter placement is not finite"
        );
        let needed = desc.slots_in_use();
        ensure!(
            needed <= program_slots,
            "The emitter needs {needed} slots; its program has {program_slots} per emitter"
        );
        let index = match self.entries.iter().position(Option::is_none) {
            Some(index) => index,
            None if (self.entries.len() as u32) < self.capacity => {
                self.entries.push(None);
                self.generations.push(0);
                self.entries.len() - 1
            }
            None => bail!("All {} emitters are in use", self.capacity),
        };
        let Some(range) = slots.take_slots(needed) else {
            bail!(
                "No room for {needed} state slots (the longest free run is {})",
                slots.largest_gap()
            );
        };
        let simulated = desc.mode == Mode::Simulated;
        self.entries[index] = Some(Entry {
            program,
            gpu: GpuEmitter::new(&desc, needed),
            ring: simulated.then(|| Ring::new(needed)),
            reset: simulated,
            desc,
            range,
            position,
            orientation: orientation.normalize(),
            from: None,
            to: None,
            counter: SpawnCounter::default(),
            pending_due: 0,
            pending_dt: 0.0,
            budget: None,
        });
        Ok(self.id_of(index))
    }

    /// Gives the emitter's slots back. False when `id` is not a live emitter.
    pub fn remove(&mut self, slots: &mut impl SlotSource, id: EmitterId) -> bool {
        let Some(index) = self.index_of(id) else {
            return false;
        };
        let entry = self.entries[index].take().expect("live");
        slots.give_slots(entry.range);
        self.generations[index] = self.generations[index].wrapping_add(1);
        true
    }

    /// Simulated emitters count what is due in `(time - dt, time]`.
    pub fn advance(&mut self, time: f32, dt: f32) {
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        self.clock = time;
        let (from, to) = (f64::from(time) - f64::from(dt), f64::from(time));
        for entry in self.entries.iter_mut().flatten() {
            if entry.desc.mode != Mode::Simulated {
                continue;
            }
            let window = (
                entry.from.map_or(f64::NEG_INFINITY, f64::from),
                entry.to.map_or(f64::INFINITY, f64::from),
            );
            let due = entry
                .counter
                .due(&entry.desc.rate, from, to, window)
                .min(super::count::MAX_DUE);
            entry.pending_due = (entry.pending_due + due).min(super::count::MAX_DUE);
            entry.pending_dt += dt;
        }
    }

    /// Empties every simulated emitter.
    pub fn reset(&mut self) {
        for entry in self.entries.iter_mut().flatten() {
            if let Some(ring) = &mut entry.ring {
                ring.reset();
                entry.counter.reset();
                entry.pending_due = 0;
                entry.pending_dt = 0.0;
                entry.reset = true;
            }
        }
    }

    pub fn set_rate(&mut self, id: EmitterId, rate: Rate) -> Result<()> {
        let Some(entry) = self.get_mut(id) else {
            bail!("Not a live emitter");
        };
        ensure!(
            entry.desc.mode == Mode::Simulated,
            "Only a simulated emitter's rate can change (a looping emitter's is part of its cycle)"
        );
        rate.validate()?;
        entry.desc.rate = rate;
        Ok(())
    }

    pub fn set_cpu_budget(&mut self, id: EmitterId, budget: CpuBudget) -> bool {
        self.get_mut(id)
            .map(|entry| entry.budget = Some(budget))
            .is_some()
    }

    pub fn set_placement(&mut self, id: EmitterId, position: Vec3, orientation: Quat) {
        let valid =
            position.is_finite() && orientation.is_finite() && orientation.length_squared() > 0.0;
        if let (true, Some(entry)) = (valid, self.get_mut(id)) {
            entry.position = position;
            entry.orientation = orientation.normalize();
        }
    }

    pub fn set_window(&mut self, id: EmitterId, from: Option<f32>, to: Option<f32>) {
        if let Some(entry) = self.get_mut(id) {
            entry.from = from;
            entry.to = to;
        }
    }

    pub fn set_enabled(&mut self, id: EmitterId, on: bool) {
        let clock = self.clock;
        let Some(entry) = self.get_mut(id) else {
            return;
        };
        match (on, entry.to) {
            // Turning on one that is off: starts now.
            (true, Some(_)) => {
                entry.from = Some(clock);
                entry.to = None;
            }
            (false, None) => entry.to = Some(clock),
            _ => {}
        }
    }

    /// What this frame writes. Does not change the table: call
    /// [`Table::commit`] once the writes are queued.
    pub fn frame(&self) -> FrameData {
        let end = self
            .entries
            .iter()
            .rposition(Option::is_some)
            .map_or(0, |last| last + 1);
        let mut emitters = vec![GpuEmitter::default(); end];
        type Batch = (Vec<SbInstance>, Vec<Option<CpuBudget>>);
        let mut batches: BTreeMap<ProgramId, Batch> = BTreeMap::new();
        let mut rings = Vec::new();
        for (index, entry) in self.entries.iter().enumerate() {
            let Some(entry) = entry else { continue };
            let mut gpu = entry.gpu.window(entry.from, entry.to);
            let mut dt = 0.0;
            if let Some(ring) = entry.ring {
                let mut next = ring;
                gpu = gpu.with_frame(next.take(entry.pending_due), entry.reset);
                dt = entry.pending_dt;
                rings.push((index, next));
            }
            emitters[index] = gpu;
            let (instances, budgets) = batches.entry(entry.program).or_default();
            budgets.push(entry.budget);
            instances.push(SbInstance {
                transform: Mat4::from_rotation_translation(entry.orientation, entry.position)
                    .to_cols_array_2d(),
                time: [self.clock, entry.desc.kind as f32, 0.0, dt],
                motion: [0.0; 4],
                slots: [entry.range.start, entry.gpu.spawn[1], index as u32, 0],
                params: [[0.0; 4]; 2],
            });
        }
        let (batches, budgets) = batches
            .into_iter()
            .map(|(program, (instances, budgets))| ((program, instances), budgets))
            .unzip();
        FrameData {
            emitters,
            batches,
            budgets,
            rings,
        }
    }

    /// The frame was queued: simulated emitters move on.
    pub fn commit(&mut self, frame: &FrameData) {
        for &(index, ring) in &frame.rings {
            if let Some(entry) = self.entries[index].as_mut() {
                entry.ring = Some(ring);
                entry.pending_due = 0;
                entry.pending_dt = 0.0;
                entry.reset = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuous::GroundHit;
    use crate::continuous::{OverLife, Shape};
    use glam::Vec4;
    use starboard_render::wgsl::SB_PARTICLE;

    fn desc(mode: Mode, budget: u32) -> EmitterDesc {
        EmitterDesc {
            mode,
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
            budget,
            kind: SB_PARTICLE,
            seed: 7,
        }
    }

    const P: ProgramId = ProgramId(0);

    fn add(
        table: &mut Table,
        slots: &mut SlotAllocator,
        mode: Mode,
        budget: u32,
    ) -> Result<EmitterId> {
        table.add(slots, P, 64, desc(mode, budget), Vec3::ZERO, Quat::IDENTITY)
    }

    #[test]
    fn slots_are_taken_and_given_back() {
        let mut slots = SlotAllocator::new(100);
        let mut table = Table::new(8).unwrap();
        // Looping: 10 per second over 2 s is 20 slots of the 64 budget.
        let a = add(&mut table, &mut slots, Mode::Looping, 64).unwrap();
        assert_eq!(table.get(a).unwrap().range, 0..20);
        // Simulated takes its whole budget.
        let b = add(&mut table, &mut slots, Mode::Simulated, 30).unwrap();
        assert_eq!(table.get(b).unwrap().range, 20..50);
        assert_eq!(slots.free_slots(), 50);
        assert!(table.remove(&mut slots, a));
        assert_eq!(slots.free_slots(), 70);
        assert!(!table.remove(&mut slots, a), "twice is a no-op");
        assert_eq!(slots.free_slots(), 70);
        // The freed range and the emitter index are reused.
        let c = add(&mut table, &mut slots, Mode::Simulated, 20).unwrap();
        assert_eq!(table.get(c).unwrap().range, 0..20);
        assert_ne!(a, c, "a stale handle never matches the newcomer");
        assert!(table.get(a).is_none());
        assert_eq!(table.len(), 2);
        table.remove(&mut slots, b);
        table.remove(&mut slots, c);
        assert_eq!(slots.free_slots(), 100);
        assert_eq!(slots.largest_free(), 100);
    }

    #[test]
    fn running_out_is_an_error_and_leaks_nothing() {
        let mut slots = SlotAllocator::new(50);
        let mut table = Table::new(2).unwrap();
        let a = add(&mut table, &mut slots, Mode::Simulated, 40).unwrap();
        let error = add(&mut table, &mut slots, Mode::Simulated, 20).unwrap_err();
        assert!(format!("{error}").contains("No room for 20"), "{error}");
        assert_eq!(slots.free_slots(), 10);
        assert_eq!(table.len(), 1);
        let b = add(&mut table, &mut slots, Mode::Simulated, 10).unwrap();
        // Emitter capacity (2) is used up although slots are not.
        let mut more = SlotAllocator::new(1000);
        let error = add(&mut table, &mut more, Mode::Simulated, 5).unwrap_err();
        assert!(format!("{error}").contains("2 emitters"), "{error}");
        assert_eq!(more.free_slots(), 1000);
        // A budget past the program's slots, and a bad description.
        table.remove(&mut slots, b);
        let error = table
            .add(
                &mut slots,
                P,
                8,
                desc(Mode::Simulated, 9),
                Vec3::ZERO,
                Quat::IDENTITY,
            )
            .unwrap_err();
        assert!(format!("{error}").contains("has 8 per emitter"), "{error}");
        let mut bad = desc(Mode::Looping, 4);
        bad.rate = Rate::Keys {
            keys: vec![(0.0, 1.0)],
            period: None,
        };
        assert!(
            table
                .add(&mut slots, P, 64, bad, Vec3::ZERO, Quat::IDENTITY)
                .is_err()
        );
        assert_eq!(slots.free_slots(), 10, "only emitter a holds slots");
        let _ = a;
        assert!(Table::new(0).is_err());
        assert!(Table::new(70_000).is_err());
    }

    #[test]
    fn indices_are_reused_lowest_first() {
        let mut slots = SlotAllocator::new(100);
        let mut table = Table::new(4).unwrap();
        let ids: Vec<_> = (0..4)
            .map(|_| add(&mut table, &mut slots, Mode::Simulated, 5).unwrap())
            .collect();
        table.remove(&mut slots, ids[2]);
        table.remove(&mut slots, ids[0]);
        let first = add(&mut table, &mut slots, Mode::Simulated, 5).unwrap();
        let second = add(&mut table, &mut slots, Mode::Simulated, 5).unwrap();
        assert_eq!(first.0 & 0xffff, 0);
        assert_eq!(second.0 & 0xffff, 2);
    }

    #[test]
    fn simulated_frames_count_spawns_and_move_the_ring() {
        let mut slots = SlotAllocator::new(100);
        let mut table = Table::new(4).unwrap();
        let id = add(&mut table, &mut slots, Mode::Simulated, 8).unwrap();
        // 10 per second at 0.25 s a frame: 2.5 per frame, with a carry.
        let mut spawned = 0;
        let mut t = 0.0;
        for frame in 0..8 {
            t += 0.25;
            table.advance(t, 0.25);
            let data = table.frame();
            let e = &data.emitters[0];
            assert_eq!(e.spawn[1], 8, "slots in use");
            assert_eq!(e.spawn[2], spawned % 8, "ring head, frame {frame}");
            assert_eq!(e.mode[2], spawned, "spawned so far");
            assert_eq!(
                e.counts[2] & 2,
                if frame == 0 { 2 } else { 0 },
                "reset only the first"
            );
            let instance = &data.batches[0].1[0];
            assert_eq!(instance.time[0], t);
            assert_eq!(instance.time[3], 0.25);
            assert_eq!(instance.slots, [0, 8, 0, 0]);
            spawned += e.spawn[3];
            table.commit(&data);
        }
        assert_eq!(spawned, 20, "2 s at 10 per second");
        let entry = table.get(id).unwrap();
        assert_eq!(entry.ring.unwrap().spawned(), 20);
    }

    #[test]
    fn a_frame_that_is_not_committed_is_made_again() {
        let mut slots = SlotAllocator::new(100);
        let mut table = Table::new(4).unwrap();
        add(&mut table, &mut slots, Mode::Simulated, 8).unwrap();
        table.advance(1.0, 1.0);
        let first = table.frame();
        let again = table.frame();
        assert_eq!(first.emitters, again.emitters);
        assert_eq!(first.emitters[0].spawn[3], 10);
        // Advancing twice before one frame sums the spawns and the time.
        table.advance(1.5, 0.5);
        let data = table.frame();
        assert_eq!(data.emitters[0].spawn[3], 15);
        assert_eq!(data.batches[0].1[0].time[3], 1.5);
        assert_eq!(data.batches[0].1[0].time[0], 1.5);
    }

    #[test]
    fn paused_frames_leave_particles_alone() {
        let mut slots = SlotAllocator::new(100);
        let mut table = Table::new(4).unwrap();
        add(&mut table, &mut slots, Mode::Simulated, 8).unwrap();
        table.advance(1.0, 1.0);
        let data = table.frame();
        table.commit(&data);
        for _ in 0..3 {
            table.advance(1.0, 0.0);
            let data = table.frame();
            assert_eq!(data.emitters[0].spawn[3], 0);
            assert_eq!(data.batches[0].1[0].time[3], 0.0);
            table.commit(&data);
        }
        // A negative or NaN dt is a pause too.
        table.advance(1.0, -3.0);
        table.advance(1.0, f32::NAN);
        assert_eq!(table.frame().emitters[0].spawn[3], 0);
    }

    #[test]
    fn reset_empties_simulated_emitters_and_replays_the_same_spawns() {
        let mut slots = SlotAllocator::new(100);
        let mut table = Table::new(4).unwrap();
        let sim = add(&mut table, &mut slots, Mode::Simulated, 8).unwrap();
        let looping = add(&mut table, &mut slots, Mode::Looping, 8).unwrap();
        let run = |table: &mut Table| {
            let mut seen = Vec::new();
            for k in 1..=6 {
                table.advance(k as f32 * 0.3, 0.3);
                let data = table.frame();
                seen.push(data.emitters[0]);
                table.commit(&data);
            }
            seen
        };
        let first = run(&mut table);
        table.reset();
        let again = table.frame();
        assert_eq!(again.emitters[0].counts[2] & 2, 2, "reset flagged");
        assert_eq!(again.emitters[1].counts[2] & 2, 0, "looping unaffected");
        assert_eq!(table.get(sim).unwrap().pending_due, 0);
        // Same clock sequence again from the start gives the same frames.
        let mut table2 = Table::new(4).unwrap();
        let mut slots2 = SlotAllocator::new(100);
        add(&mut table2, &mut slots2, Mode::Simulated, 8).unwrap();
        add(&mut table2, &mut slots2, Mode::Looping, 8).unwrap();
        let reference = run(&mut table2);
        assert_eq!(first, reference);
        table.advance(0.0, 0.0);
        table.reset();
        assert_eq!(run(&mut table), reference, "after reset: the same bits");
        let _ = looping;
    }

    #[test]
    fn set_rate_changes_what_simulated_emitters_spawn() {
        let mut slots = SlotAllocator::new(100);
        let mut table = Table::new(4).unwrap();
        let sim = add(&mut table, &mut slots, Mode::Simulated, 8).unwrap();
        let looping = add(&mut table, &mut slots, Mode::Looping, 8).unwrap();
        table.set_rate(sim, Rate::Constant(100.0)).unwrap();
        table.advance(0.1, 0.1);
        assert_eq!(table.frame().emitters[0].spawn[3], 10);
        assert!(table.set_rate(looping, Rate::Constant(1.0)).is_err());
        assert!(table.set_rate(sim, Rate::Constant(-1.0)).is_err());
        assert!(table.set_rate(EmitterId(999), Rate::Constant(1.0)).is_err());
    }

    #[test]
    fn enabling_and_disabling_follow_the_clock() {
        let mut slots = SlotAllocator::new(100);
        let mut table = Table::new(4).unwrap();
        let sim = add(&mut table, &mut slots, Mode::Simulated, 8).unwrap();
        let looping = add(&mut table, &mut slots, Mode::Looping, 8).unwrap();
        table.advance(1.0, 1.0);
        table.set_enabled(sim, true);
        table.set_enabled(looping, true);
        let data = table.frame();
        assert_eq!(
            data.emitters[1].timing[2..],
            [-3.0e38, 3.0e38],
            "already on: nothing changes"
        );
        table.commit(&data);
        assert_eq!(data.emitters[0].spawn[3], 10);
        // Off at 1.0: this frame's spawns are done, the next has none.
        table.set_enabled(sim, false);
        table.set_enabled(looping, false);
        table.advance(2.0, 1.0);
        let data = table.frame();
        assert_eq!(data.emitters[0].spawn[3], 0);
        assert_eq!(
            data.emitters[1].timing[3], 1.0,
            "looping spawns end at the switch"
        );
        table.commit(&data);
        // On again at 3.0.
        table.advance(3.0, 1.0);
        table.set_enabled(sim, true);
        table.set_enabled(looping, true);
        table.advance(4.0, 1.0);
        let data = table.frame();
        assert_eq!(data.emitters[0].spawn[3], 10, "from 3.0 to 4.0");
        assert_eq!(data.emitters[1].timing[2], 3.0);
        assert_eq!(data.emitters[1].timing[3], 3.0e38);
        // An explicit window.
        table.set_window(sim, Some(10.0), Some(10.5));
        table.advance(11.0, 7.0);
        assert_eq!(
            table.frame().emitters[0].spawn[3],
            10 + 5,
            "0.5 s at 10 per second"
        );
    }

    #[test]
    fn frames_group_instances_by_program_in_order() {
        let mut slots = SlotAllocator::new(200);
        let mut table = Table::new(8).unwrap();
        let mk = |table: &mut Table, slots: &mut SlotAllocator, program: u32, position: Vec3| {
            table
                .add(
                    slots,
                    ProgramId(program),
                    64,
                    desc(Mode::Simulated, 4),
                    position,
                    Quat::IDENTITY,
                )
                .unwrap()
        };
        let a = mk(&mut table, &mut slots, 1, Vec3::X);
        let _b = mk(&mut table, &mut slots, 0, Vec3::Y);
        let c = mk(&mut table, &mut slots, 1, Vec3::Z);
        table.remove(&mut slots, a);
        table.set_placement(c, Vec3::new(5.0, 6.0, 7.0), Quat::IDENTITY);
        let data = table.frame();
        assert_eq!(data.emitters.len(), 3, "indices 0..=2 even with 0 removed");
        assert_eq!(data.emitters[0], GpuEmitter::default(), "removed: empty");
        let programs: Vec<_> = data.batches.iter().map(|(p, v)| (p.0, v.len())).collect();
        assert_eq!(programs, [(0, 1), (1, 1)]);
        let moved = &data.batches[1].1[0];
        assert_eq!(moved.slots[2], 2, "the emitter index rides in slots.z");
        assert_eq!(moved.transform[3][..3], [5.0, 6.0, 7.0]);
        // No emitters, no frame.
        let empty = Table::new(3).unwrap().frame();
        assert!(empty.emitters.is_empty() && empty.batches.is_empty());
    }
}
