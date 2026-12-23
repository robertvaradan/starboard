//! The CPU path: what runs when a device has no compute shaders (WebGL2), or
//! when a host forces it. See `docs/cpu-path.md`.
//!
//! A game's compute recipes are WGSL the CPU cannot run, so it gives a Rust
//! function per layout range ([`CpuRecipe`], set with
//! [`super::Particles::set_cpu_recipe`]) that writes the same states. The
//! continuous layer's standard recipe has its own built in. The wind and
//! ground hooks are [`CpuHooks`].
use super::SbInstance;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::ops::Range;
use std::rc::Rc;

/// State slots in one row of the state data texture.
pub(crate) const SLOTS_PER_ROW: u32 = 256;
/// Instances in one row of the instance data texture.
pub(crate) const INSTANCES_PER_ROW: u32 = 128;
/// Texels (`Rgba32Uint`) per state and per instance.
pub(crate) const STATE_TEXELS: u32 = 6;
pub(crate) const INSTANCE_TEXELS: u32 = 9;

/// The default [`CpuConfig::max_live_slots`].
pub const DEFAULT_MAX_LIVE_SLOTS: u32 = 16_384;

/// How the CPU path is chosen and how much it may do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuConfig {
    /// Use the CPU path on a device that has compute too (tests, captures,
    /// trying out what a WebGL2 player sees).
    pub force: bool,
    /// Most state slots simulated in one frame. Slots past it are thinned
    /// by [`CpuBudget`]; nothing fails to be added. Ignored on the GPU path.
    pub max_live_slots: u32,
}
impl Default for CpuConfig {
    fn default() -> Self {
        Self {
            force: false,
            max_live_slots: DEFAULT_MAX_LIVE_SLOTS,
        }
    }
}
impl CpuConfig {
    /// The CPU path on any device, with the default budget.
    pub fn forced() -> Self {
        Self {
            force: true,
            ..Self::default()
        }
    }
}

/// How one instance (an emitter or a burst) shares the CPU path's live-slot
/// budget, [`CpuConfig::max_live_slots`]. Ignored on the GPU path.
///
/// Each instance asks for `slots in use × scale` slots. Priorities are served
/// from the highest down, and within one priority:
///
/// 1. **Bursts** (instances with a rank, from `oneshot::Kind::rank`) come
///    first, whole, highest rank first; a burst's instances in all its
///    programs are kept or dropped together. The first burst that does not
///    fit is dropped with every burst ranked below it.
/// 2. **Everything else** (emitters, instances queued by hand) shares what is
///    left: all of it when it fits, else each thinned by the same factor.
///
/// A dropped instance is neither simulated, uploaded nor drawn. A thinned one
/// runs slots spread evenly across its range (never a contiguous tail), so a
/// looping emitter keeps its spread over the cycle and a slot that stays in
/// keeps its index and so its look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuBudget {
    /// Higher survives. 0 by default.
    pub priority: i8,
    /// Fraction of the slots to run on the CPU path even with room to spare,
    /// 0 to 1.
    pub scale: f32,
}
impl Default for CpuBudget {
    fn default() -> Self {
        Self {
            priority: 0,
            scale: 1.0,
        }
    }
}
impl CpuBudget {
    pub fn priority(priority: i8) -> Self {
        Self {
            priority,
            ..Self::default()
        }
    }

    /// Slots this budget asks for of `used`.
    pub(crate) fn wanted(&self, used: u32) -> u32 {
        let scale = if self.scale.is_finite() {
            f64::from(self.scale.clamp(0.0, 1.0))
        } else {
            1.0
        };
        ((f64::from(used) * scale).ceil() as u32).min(used)
    }
}

/// A burst's place among bursts: its `Kind::rank`, and which burst it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rank {
    pub rank: (u8, f32, f32),
    pub burst: u64,
}

/// What one queued instance asks of the budget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Ask {
    pub budget: CpuBudget,
    pub rank: Option<Rank>,
    /// Slots in use.
    pub used: u32,
}
impl From<CpuBudget> for Ask {
    fn from(budget: CpuBudget) -> Self {
        Self {
            budget,
            rank: None,
            used: 0,
        }
    }
}

/// Shares `max` live slots among `asks`, writing each one's grant into
/// `grants` (see [`CpuBudget`]). `order` is scratch.
pub(crate) fn share(asks: &[Ask], max: u32, order: &mut Vec<u32>, grants: &mut Vec<u32>) {
    grants.clear();
    grants.extend(asks.iter().map(|a| a.budget.wanted(a.used)));
    let total: u64 = grants.iter().map(|g| u64::from(*g)).sum();
    if total <= u64::from(max) {
        return;
    }
    // Highest priority first; in it ranked ones by rank, then the rest.
    order.clear();
    order.extend(0..asks.len() as u32);
    order.sort_unstable_by(|&a, &b| {
        let (x, y) = (&asks[a as usize], &asks[b as usize]);
        y.budget
            .priority
            .cmp(&x.budget.priority)
            .then_with(|| match (x.rank, y.rank) {
                (Some(x), Some(y)) => y
                    .rank
                    .partial_cmp(&x.rank)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(x.burst.cmp(&y.burst)),
                (x, y) => x.is_none().cmp(&y.is_none()),
            })
            .then(a.cmp(&b))
    });
    let mut left = u64::from(max);
    let mut at = 0;
    while at < order.len() {
        let priority = asks[order[at] as usize].budget.priority;
        let end = at
            + order[at..]
                .iter()
                .take_while(|&&i| asks[i as usize].budget.priority == priority)
                .count();
        // Whole bursts.
        let mut full = false;
        while at < end {
            let Some(rank) = asks[order[at] as usize].rank else {
                break;
            };
            let next = at
                + order[at..end]
                    .iter()
                    .take_while(|&&i| asks[i as usize].rank.is_some_and(|r| r.burst == rank.burst))
                    .count();
            let sum: u64 = order[at..next]
                .iter()
                .map(|&i| u64::from(grants[i as usize]))
                .sum();
            full = full || sum > left;
            if full {
                for &i in &order[at..next] {
                    grants[i as usize] = 0;
                }
            } else {
                left -= sum;
            }
            at = next;
        }
        // The rest, evenly.
        let sum: u64 = order[at..end]
            .iter()
            .map(|&i| u64::from(grants[i as usize]))
            .sum();
        if sum <= left {
            left -= sum;
        } else {
            for &i in &order[at..end] {
                let grant = &mut grants[i as usize];
                *grant = (u64::from(*grant) * left / sum) as u32;
            }
            left = 0;
        }
        at = end;
    }
}

/// Whether local slot `local` of `used` is one of the `grant` that run:
/// spread evenly over the range.
pub(crate) fn runs(local: u32, used: u32, grant: u32) -> bool {
    let (k, n, g) = (u64::from(local), u64::from(used), u64::from(grant));
    n > 0 && (k + 1) * g / n > k * g / n
}

/// The CPU stand-ins for the `sb_wind` and `sb_ground` WGSL hooks
/// ([`super::ParticleHooks`]), which the CPU simulation calls. Draw shaders
/// still get the WGSL hooks. The defaults are the GPU's: no wind, no ground.
///
/// Give the same `Rc` to as many [`super::Particles`] as share the world, and
/// change what it reads through interior mutability, or set a new one, at any
/// time.
pub trait CpuHooks {
    /// The air's velocity at `position`; `time` is the recipe's clock, the
    /// same as `sb_wind`'s `t`.
    fn wind(&self, position: Vec3, time: f32) -> Vec3 {
        let _ = (position, time);
        Vec3::ZERO
    }
    /// The ground's height at `xz`; [`super::reference::NO_GROUND`] for
    /// none.
    fn ground(&self, xz: Vec2) -> f32 {
        let _ = xz;
        super::reference::NO_GROUND
    }
}

struct Calm;
impl CpuHooks for Calm {}
pub(crate) fn calm() -> Rc<dyn CpuHooks> {
    Rc::new(Calm)
}

/// One particle slot, as `SbParticle` in WGSL (96 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SbParticle {
    pub transform: [[f32; 4]; 4],
    pub color: [f32; 4],
    pub params: [f32; 4],
}
const _: () = assert!(size_of::<SbParticle>() as u64 == super::STATE_BYTES);
impl SbParticle {
    /// What `sb_hide` writes: identity transform, zero colour and params.
    pub const HIDDEN: Self = Self {
        transform: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        color: [0.0; 4],
        params: [0.0; 4],
    };

    /// The 24 floats in buffer order.
    pub fn floats(&self) -> &[f32; 24] {
        bytemuck::cast_ref(self)
    }
    pub fn from_floats(floats: [f32; 24]) -> Self {
        bytemuck::cast(floats)
    }
}

/// What a [`CpuRecipe`] sees: the states, and what the WGSL contract gives a
/// compute recipe (`sb_write`, `sb_hide`, the camera, `sb_wind`,
/// `sb_ground`). The twins of `sb_drift`, `sb_landing` and `sb_flight` are
/// [`super::reference::drift`], `landing` and `flight`.
///
/// The camera is that of the `Particles` (so of its view) the recipe runs
/// for: the one the GPU path's recipes would read there.
pub struct CpuSlots<'a> {
    pub(crate) states: &'a mut [SbParticle],
    pub(crate) axes: [Vec3; 3],
    pub(crate) eye: Vec3,
    pub(crate) hooks: &'a dyn CpuHooks,
}
impl CpuSlots<'_> {
    /// `sb_write`.
    pub fn write(&mut self, slot: u32, transform: Mat4, color: Vec4, params: Vec4) {
        self.states[slot as usize] = SbParticle {
            transform: transform.to_cols_array_2d(),
            color: color.to_array(),
            params: params.to_array(),
        };
    }
    /// `sb_hide`.
    pub fn hide(&mut self, slot: u32) {
        self.states[slot as usize] = SbParticle::HIDDEN;
    }
    /// The state in `slot`, as it was last written (by this frame's earlier
    /// recipes, or a frame before).
    pub fn state(&self, slot: u32) -> SbParticle {
        self.states[slot as usize]
    }
    /// Writes a whole state.
    pub fn set_state(&mut self, slot: u32, state: SbParticle) {
        self.states[slot as usize] = state;
    }
    /// `sb_view_right()`.
    pub fn view_right(&self) -> Vec3 {
        self.axes[0]
    }
    /// `sb_view_up()`.
    pub fn view_up(&self) -> Vec3 {
        self.axes[1]
    }
    /// `sb_view_forward()`.
    pub fn view_forward(&self) -> Vec3 {
        self.axes[2]
    }
    /// The camera's position (`sb_frame.eye_time.xyz`).
    pub fn eye(&self) -> Vec3 {
        self.eye
    }
    pub fn wind(&self, position: Vec3, time: f32) -> Vec3 {
        self.hooks.wind(position, time)
    }
    pub fn ground(&self, xz: Vec2) -> f32 {
        self.hooks.ground(xz)
    }
}

/// The CPU version of one layout range's compute recipe: called as
/// `recipe(slots, instance, local, slot)`, with `local` counted from the
/// start of its range and `slot` the state slot to write, like
/// `fn <name>_update(i: SbInstance, local: u32, slot: u32)`.
pub type CpuRecipe = Rc<dyn Fn(&mut CpuSlots<'_>, &SbInstance, u32, u32)>;

/// What the CPU path did in its last frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuStats {
    /// Slots the queued instances use (those of skipped programs not
    /// counted).
    pub asked_slots: u64,
    /// Slots that ran.
    pub live_slots: u64,
    /// Bytes written to the GPU for states and instances.
    pub upload_bytes: u64,
}

/// Rows of the state texture touched by a frame, merged into runs.
#[derive(Default)]
pub(crate) struct Dirty {
    rows: Vec<bool>,
}
impl Dirty {
    pub fn new(rows: u32) -> Self {
        Self {
            rows: vec![false; rows as usize],
        }
    }
    pub fn mark(&mut self, first_slot: u32, count: u32) {
        if count == 0 {
            return;
        }
        let from = first_slot / SLOTS_PER_ROW;
        let to = (first_slot + count - 1) / SLOTS_PER_ROW;
        for row in &mut self.rows[from as usize..=to as usize] {
            *row = true;
        }
    }
    /// The next run of marked rows at or after `from`.
    pub fn run_from(&self, from: u32) -> Option<Range<u32>> {
        let start = (from as usize..self.rows.len()).find(|&r| self.rows[r])?;
        let end = (start..self.rows.len())
            .find(|&r| !self.rows[r])
            .unwrap_or(self.rows.len());
        Some(start as u32..end as u32)
    }
    pub fn clear(&mut self) {
        self.rows.fill(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(priority: i8, scale: f32, used: u32) -> Ask {
        Ask {
            budget: CpuBudget { priority, scale },
            rank: None,
            used,
        }
    }
    fn burst(priority: i8, class: u8, burst: u64, used: u32) -> Ask {
        Ask {
            rank: Some(Rank {
                rank: (class, 1.0, 1.0),
                burst,
            }),
            ..ask(priority, 1.0, used)
        }
    }
    fn shared(asks: &[Ask], max: u32) -> Vec<u32> {
        let mut grants = Vec::new();
        share(asks, max, &mut Vec::new(), &mut grants);
        grants
    }

    #[test]
    fn everything_runs_when_it_fits() {
        assert_eq!(
            shared(&[ask(0, 1.0, 100), ask(-3, 0.5, 101)], 1000),
            [100, 51]
        );
    }

    #[test]
    fn higher_priority_is_served_first_and_a_class_thins_evenly() {
        let asks = [
            ask(0, 1.0, 400),
            ask(5, 1.0, 300),
            ask(0, 1.0, 200),
            ask(-1, 1.0, 50),
        ];
        assert_eq!(shared(&asks, 600), [200, 300, 100, 0]);
        // The order the instances come in does not matter.
        let reversed: Vec<_> = asks.iter().rev().copied().collect();
        assert_eq!(shared(&reversed, 600), [0, 100, 300, 200]);
        assert_eq!(shared(&asks, 0), [0; 4]);
        assert_eq!(
            shared(&[ask(i8::MIN, 1.0, 10), ask(i8::MAX, 1.0, 10)], 15),
            [5, 10]
        );
    }

    #[test]
    fn bursts_are_kept_whole_by_rank_and_emitters_share_the_rest() {
        // Two programs per burst: 10 and 100 slots.
        let asks = [
            ask(0, 1.0, 100),
            burst(0, 1, 0, 10),
            burst(0, 3, 1, 10),
            burst(0, 2, 2, 10),
            burst(0, 1, 0, 100),
            burst(0, 3, 1, 100),
            burst(0, 2, 2, 100),
        ];
        // Room for two bursts (by rank 1 then 2) and 40 more.
        assert_eq!(shared(&asks, 260), [40, 0, 10, 10, 0, 100, 100]);
        // The first that does not fit ends the bursts, even if a lower one would.
        assert_eq!(shared(&asks, 115), [5, 0, 10, 0, 0, 100, 0]);
        // A higher-priority emitter comes before every burst.
        let mut first = asks;
        first[0].budget.priority = 1;
        assert_eq!(shared(&first, 215), [100, 0, 10, 0, 0, 100, 0]);
    }

    #[test]
    fn thinning_keeps_exactly_the_grant_spread_over_the_range() {
        for (used, grant) in [(100, 37), (7, 7), (340, 1), (5, 0), (1, 1)] {
            let kept: Vec<u32> = (0..used).filter(|&k| runs(k, used, grant)).collect();
            assert_eq!(kept.len() as u32, grant, "{used} {grant}");
            if grant > 1 {
                let widest = kept.windows(2).map(|w| w[1] - w[0]).max().unwrap();
                assert!(
                    widest <= used.div_ceil(grant),
                    "{used} {grant}: gap {widest}"
                );
            }
        }
    }

    #[test]
    fn dirty_rows_merge_into_runs() {
        let mut dirty = Dirty::new(6);
        dirty.mark(0, 1);
        dirty.mark(SLOTS_PER_ROW * 2 - 1, 2);
        dirty.mark(SLOTS_PER_ROW * 5, SLOTS_PER_ROW);
        dirty.mark(40, 0);
        assert_eq!(dirty.run_from(0), Some(0..3));
        assert_eq!(dirty.run_from(3), Some(5..6));
        assert_eq!(dirty.run_from(6), None);
        dirty.clear();
        assert_eq!(dirty.run_from(0), None);
    }
}
