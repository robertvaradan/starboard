//! Opt-in standard distance fog: a ready `sb_fog` a view switches on
//! (`wgsl::HookSource::Standard`), reading `SbFog` at group 0 binding 2.
//!
//! The default `sb_fog` returns the colour unchanged, so nothing is fogged
//! unless a shader is composed with this hook or the game's own. A game
//! whose fog needs something else (height, colour by direction, its own
//! per-material table) writes its own WGSL with the same signature and
//! passes it as `HookSource::Game`; it then reads its values from its
//! group-0 game slots and ignores `SbFog`.
//!
//! With the `fog` feature on, every view's group 0 has binding 2 (one
//! uniform buffer, visible to vertex and fragment stages), starting as
//! [`StandardFog::NONE`]; set it with [`crate::Renderer::set_fog`].
//!
//! ```wgsl
//! struct SbFog {
//!     color_start: vec4<f32>,         // linear rgb, start distance (m)
//!     end_density: vec4<f32>,         // end distance (m), density (1/m), curve, 0
//!     kinds: array<vec4<f32>, 8>,     // strength of kinds 0..32, four per vec4
//! };
//! @group(0) @binding(2) var<uniform> sb_fog_params: SbFog;
//!
//! fn sb_fog(color: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32>
//! ```
//!
//! The standard `sb_fog`, with `d` the distance from the view's eye
//! (`sb_frame.eye_time.xyz`) to `world` and `x = max(d - start, 0)`:
//! - [`FogCurve::Linear`]: `f = clamp(x / (end - start), 0, 1)`
//! - [`FogCurve::Exp`]: `f = 1 - exp(-density * x)`
//! - [`FogCurve::Exp2`]: `f = 1 - exp(-(density * x)²)`
//!
//! then returns `mix(color, fog_color, f * strength(kind) * scale)`, in
//! linear light. `strength(kind)` is the table's entry for kinds below 32 and
//! 1 for every other kind. `end` is only read by the linear curve.
//!
//! `scale` is 1 unless the game composes with
//! [`HookSource::StandardScaled`](crate::wgsl::HookSource::StandardScaled),
//! which adds the game's `sb_fog_scale(world, kind) -> f32`: a per-fragment
//! strength from the game's own data (a group-0 slot), e.g. less fog indoors
//! or in a lit volume. It multiplies the strength of the kind, so the
//! table stays the base and the game's function only shapes it.
use glam::Vec3;

/// How fog thickens past the start distance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FogCurve {
    /// Clear at `start`, solid at `end`.
    Linear,
    /// `1 - exp(-density · x)`.
    Exp,
    /// `1 - exp(-(density · x)²)`: clear longer, then closes in.
    Exp2,
}

/// Kinds the table covers; others are fogged at full strength.
pub const FOG_KINDS: usize = 32;

/// The standard fog's parameters for one view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StandardFog {
    /// Linear colour.
    pub color: Vec3,
    /// Metres from the eye where fog begins.
    pub start: f32,
    /// Metres where the linear curve is solid.
    pub end: f32,
    /// Per metre, for the exponential curves.
    pub density: f32,
    pub curve: FogCurve,
    /// How much each kind is fogged, 0 (never) to 1 (fully). Index by
    /// kind: `SB_SURFACE` (0), `SB_PARTICLE` (1), then the game's from 16
    /// (for example 0.75 for its glowing things so fog never hides them).
    pub kinds: [f32; FOG_KINDS],
}
impl StandardFog {
    /// No fog: every strength 0.
    pub const NONE: StandardFog = StandardFog {
        color: Vec3::ZERO,
        start: 0.0,
        end: 1.0,
        density: 0.0,
        curve: FogCurve::Linear,
        kinds: [0.0; FOG_KINDS],
    };
    /// Linear fog from `start` to `end` metres, every kind at full strength.
    pub fn linear(color: Vec3, start: f32, end: f32) -> Self {
        Self {
            color,
            start,
            end,
            curve: FogCurve::Linear,
            kinds: [1.0; FOG_KINDS],
            ..Self::NONE
        }
    }
    /// Exponential (`Exp` or `Exp2`) fog, every kind at full strength.
    pub fn exp(color: Vec3, start: f32, density: f32, curve: FogCurve) -> Self {
        Self {
            color,
            start,
            density,
            curve,
            kinds: [1.0; FOG_KINDS],
            ..Self::NONE
        }
    }
    /// The same fog with `kind` at `strength`. Panics for kinds past
    /// [`FOG_KINDS`].
    pub fn with_kind(mut self, kind: u32, strength: f32) -> Self {
        assert!(
            (kind as usize) < FOG_KINDS,
            "fog kind {kind} is past the table of {FOG_KINDS}"
        );
        self.kinds[kind as usize] = strength;
        self
    }
    /// The bytes behind `sb_fog_params`.
    pub fn to_gpu(&self) -> SbFog {
        let curve = match self.curve {
            FogCurve::Linear => 0.0,
            FogCurve::Exp => 1.0,
            FogCurve::Exp2 => 2.0,
        };
        let mut kinds = [[0.0; 4]; FOG_KINDS / 4];
        for (i, strength) in self.kinds.iter().enumerate() {
            kinds[i / 4][i % 4] = *strength;
        }
        SbFog {
            color_start: self.color.extend(self.start).into(),
            end_density: [self.end, self.density, curve, 0.0],
            kinds,
        }
    }
}
impl Default for StandardFog {
    fn default() -> Self {
        Self::NONE
    }
}

/// `SbFog` as WGSL lays it out (uniform, 160 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SbFog {
    pub color_start: [f32; 4],
    /// End, density, curve (0 linear, 1 exp, 2 exp²) as f32, 0.
    pub end_density: [f32; 4],
    pub kinds: [[f32; 4]; FOG_KINDS / 4],
}

impl crate::Renderer {
    /// Sets the values the standard `sb_fog` reads for this view. Written
    /// with the frame block at the next render; one small buffer write.
    pub fn set_fog(&mut self, view: crate::ViewId, fog: &StandardFog) {
        let state = self.view_mut(view);
        state.fog = *fog;
        state.fog_dirty = true;
    }
}
