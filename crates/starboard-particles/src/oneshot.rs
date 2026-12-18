//! Age-driven bursts. Every state is a pure function of the burst's age, so
//! replay, seeking and slow motion need no saved GPU state.
//!
//! The game names its kinds (a small impact, a large blast, ...) and says
//! which programs each runs; starboard keeps the pool, ages, culls and
//! uploads.
use anyhow::Result;
use glam::{Quat, Vec3};

pub trait Kind: Copy + Eq + 'static {
    /// Seconds until a burst of this kind is finished.
    fn duration(self) -> f32;
    /// Written to `SbInstance.time.y`.
    fn id(self) -> u32;
    /// Higher survives when the pool is full (e.g. by kind, then larger,
    /// then younger).
    fn rank(self, burst: &Burst<Self>) -> (u8, f32, f32);
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Burst<K> {
    pub kind: K,
    pub position: Vec3,
    pub orientation: Quat,
    pub scale: f32,
    pub age: f32,
    /// World-space drift.
    pub velocity: Vec3,
    /// Horizontal plane to land on; None is free flight.
    pub ground: Option<f32>,
    /// `SbInstance.params`, the game's.
    pub params: [[f32; 4]; 2],
}

pub struct Bursts<K: Kind> {
    capacity: usize,
    live: Vec<Burst<K>>,
}
impl<K: Kind> Bursts<K> {
    pub fn new(capacity: usize) -> Self {
        todo!()
    }
    /// Programs (from `Particles::add_program`) bursts of this kind run.
    pub fn set_programs(&mut self, kind: K, programs: &[crate::base::ProgramId]) {
        todo!()
    }
    /// Culls the lowest-ranked burst when full, or drops this one.
    pub fn spawn(&mut self, burst: Burst<K>) -> Result<()> {
        todo!()
    }
    /// Ages every burst and removes finished ones. Not called while paused.
    pub fn advance(&mut self, seconds: f32) -> Result<()> {
        todo!()
    }
    pub fn clear(&mut self) {
        todo!()
    }
    /// Moves every burst into a new frame (floating origin).
    pub fn reframe(&mut self, pivot: Vec3, rotation: Quat) {
        todo!()
    }
    pub fn as_slice(&self) -> &[Burst<K>] {
        &self.live
    }
    /// Writes instances for this frame's programs.
    pub fn upload(
        &self,
        particles: &mut crate::base::Particles,
        queue: &wgpu::Queue,
    ) -> Result<()> {
        todo!()
    }
}
