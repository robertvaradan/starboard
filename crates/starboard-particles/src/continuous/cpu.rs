//! The CPU path's standard recipe: `sb_continuous_update` through the CPU
//! mirror ([`super::reference`]).
use super::gpu_emitter::GpuEmitter;
use super::reference::{self as r, World};
use crate::base::{CpuRecipe, CpuSlots, SbInstance, SbParticle};
use glam::Mat4;
use std::cell::RefCell;
use std::rc::Rc;

/// What `sb_emitters` and `sb_motion` hold on the GPU.
pub(crate) struct Data {
    emitters: Vec<GpuEmitter>,
    /// By state slot.
    motion: Vec<[f32; 8]>,
}
impl Data {
    pub fn set_emitters(&mut self, emitters: &[GpuEmitter]) {
        self.emitters.clear();
        self.emitters.extend_from_slice(emitters);
    }
}
pub(crate) type Shared = Rc<RefCell<Data>>;

pub(crate) fn shared(state_slots: u32) -> Shared {
    Rc::new(RefCell::new(Data {
        emitters: Vec::new(),
        motion: vec![[0.0; 8]; state_slots as usize],
    }))
}

pub(crate) fn standard_recipe(data: &Shared) -> CpuRecipe {
    let data = Rc::clone(data);
    Rc::new(
        move |slots: &mut CpuSlots<'_>, i: &SbInstance, local, slot| {
            update(&mut data.borrow_mut(), slots, i, local, slot);
        },
    )
}

fn update(data: &mut Data, slots: &mut CpuSlots<'_>, i: &SbInstance, local: u32, slot: u32) {
    let index = i.slots[2];
    let Some(e) = data.emitters.get(index as usize) else {
        slots.hide(slot);
        return;
    };
    let hooks = slots.hooks;
    let wind = |p, t| hooks.wind(p, t);
    let ground = |xz| hooks.ground(xz);
    let world = World {
        wind: &wind,
        ground: &ground,
    };
    let frame = r::Frame {
        transform: Mat4::from_cols_array_2d(&i.transform),
        time: i.time[0],
        dt: i.time[3],
        slots: i.slots[1],
        emitter_index: index,
        world: &world,
    };
    let state = if e.mode[0] == 0 {
        r::loop_state(e, &frame, local)
    } else {
        let mut state = *slots.state(slot).floats();
        r::sim_update(
            e,
            &frame,
            local,
            &mut state,
            &mut data.motion[slot as usize],
        );
        state
    };
    slots.set_state(slot, SbParticle::from_floats(state));
}
