//! Depth views: orthographic and cube depth maps drawn from a light (or from
//! straight above), cached until the game says they are stale, with an
//! optional live copy that moving casters are drawn into every frame.
//!
//! Every depth view is `Depth32Float` with **standard depth** (cleared to
//! 1, `Less`), whatever convention the main view uses. The game owns the
//! pipelines that draw into a depth view; [`DepthViews::depth_stencil`]
//! gives the state they must be built with.
//!
//! # Caching
//!
//! A depth view keeps what it last drew (its *cache*) until the game says
//! it is stale. Starboard hashes and watches nothing itself; the game
//! hands in a [`CacheState`] each frame and asks [`DepthViews::stale`]:
//!
//! - **Key.** [`CacheKey`] is a `u64` content hash the game computes from
//!   whatever its casters are: which meshes, where they stand, a point
//!   light's position. A different key is always stale.
//! - **Eye distance.** [`RedrawRule::eye_distance`]: stale once the eye
//!   (the map's centre) is farther than this from where the cache was drawn.
//!   `None` ignores the eye, for maps that cover a fixed area.
//! - **Light direction.** [`RedrawRule::light_angle`]: stale once the
//!   direction towards the light has turned by more than this. `None`
//!   ignores it (a point light, or a map from straight above);
//!   `Some(0.0)` redraws on any change.
//! - Nothing drawn yet, or [`DepthViews::invalidate`] (device lost, a
//!   setting changed): always stale.
//!
//! The cache is only ever redrawn by the game: it calls
//! [`DepthViews::encode_layer`] for each layer it wants, then
//! [`DepthViews::mark_drawn`] with the state it drew for. **Keep the
//! matrices from that redraw** and use them for every lookup until the next
//! one: they describe what the cache holds, not the current eye. A map that
//! must follow its caster every frame is simply never cached: call
//! `encode_layer` every frame and ignore `stale`.
//!
//! # Live mode
//!
//! With [`DepthViewsDesc::live`] a second texture, the *live map*, sits
//! beside the cache. Each frame that has moving casters:
//! [`DepthViews::copy_to_live`] copies the cache into it (every layer: all
//! six for a cube), then [`DepthViews::encode_live_layer`] draws the moving
//! casters over the copy (loaded, not cleared). Lookups bind
//! [`DepthViews::live_view`] for such frames, and [`DepthViews::view`] (the
//! cache) otherwise. The cache is never touched by live passes, so still
//! casters are drawn once while the moving ones cost a copy and their own
//! draws. Everything is encoded in order into the frame's encoder, so a
//! redraw of the cache and the copy of it may share a frame.
//!
//! # A frame
//!
//! At [`crate::Stage::Shadow`] in a feature's `encode`:
//!
//! ```ignore
//! let now = CacheState { key: CacheKey(scene_hash), eye, light: toward_sun };
//! if sun.stale(&now) {
//!     self.sun_matrix = OrthoFit { center: eye, ..fit }.view_projection();
//!     sun.encode_layer(ctx.encoder, 0, |pass| draw_still_casters(pass, self.sun_matrix));
//!     sun.mark_drawn(now);
//! }
//! if moving_casters {
//!     sun.copy_to_live(ctx.encoder);
//!     sun.encode_live_layer(ctx.encoder, 0, |pass| draw_moving_casters(pass, self.sun_matrix));
//! }
//! ```
//!
//! # Kinds of map
//!
//! - A sun map: [`DepthKind::Ortho`], one layer (or several for cascades),
//!   fitted with [`OrthoFit`] or [`fit_box`], keyed on the casters, redrawn
//!   when the eye or the sun moves.
//! - A map from straight above (sky openness, ground cover): the same, with
//!   `toward_light` = `Vec3::Y` and no light rule.
//! - A point light: [`DepthKind::Cube`] with [`cube_face_view_projections`],
//!   the light's position in the key.
//! - A baked still map: a key and no eye or light rule; redrawn only when
//!   the key changes.
//! - A moving map: uncached, as above.
//!
//! Shaders read a depth view through group-0 game slots or the game's own
//! groups: [`DepthViews::texture_entry`], [`comparison_sampler_entry`] and
//! [`plain_sampler_entry`] give the layout entries, and the
//! [`crate::wgsl::Module::Shadow`] WGSL module gives the lookups:
//!
//! ```wgsl
//! // Clip position from a depth view's matrix to (uv, depth): uv y down.
//! fn sb_shadow_coord(clip: vec4<f32>) -> vec3<f32>
//! // side × side comparison taps, `spread` texels apart, centred on uv.
//! // 1.0 (lit) when uv is off the map or depth is past its far plane.
//! fn sb_shadow_pcf(map: texture_depth_2d, s: sampler_comparison,
//!                  coord: vec3<f32>, side: u32, spread: f32) -> f32
//! // The same on one layer; every tap is clamped onto the layer (cube
//! // faces, where any point lands on some face).
//! fn sb_shadow_pcf_layer(map: texture_depth_2d_array, s: sampler_comparison,
//!                        coord: vec3<f32>, layer: u32, side: u32, spread: f32) -> f32
//! // The face a direction from a cube's centre falls on, in wgpu's order
//! // (+X, -X, +Y, -Y, +Z, -Z), choosing as the hardware does: the largest
//! // component; ties (face edges) go to Z, then Y.
//! fn sb_cube_face(direction: vec3<f32>) -> u32
//! ```
//!
//! `side × side` taps sit `(i - (side - 1) / 2) × spread` texels from `uv`
//! on each axis, so a 2×2 lookup with `spread` 1 reads the four texels
//! around `uv` when it sits on a texel corner. `side` 0 counts as 1.
//!
//! The depth offset a lookup subtracts (receiver bias) and any normal
//! offset stay the game's: it passes `coord` already offset.
//!
//! Limits: one 2D texture per [`DepthViews`] (two in live mode), sized at
//! most `max_texture_dimension_2d` (8192 by default) with at most
//! `max_texture_array_layers` (256) layers. Nothing waits on the GPU.
//!
//! # On GL (WebGL2)
//!
//! Comparison sampling (`textureSampleCompareLevel` and the lookups above)
//! works on 2D maps, 2D arrays and cubes. The differences, which
//! [`DepthViews::supports`] answers for the shapes:
//! - A cube is a GL cube map: bind it as [`Shape::Cube`] and sample it by
//!   direction. It has no [`Shape::D2Array`] view there, so face-by-face
//!   lookups (`sb_cube_face` with `sb_shadow_pcf_layer`) don't work.
//! - An ortho map with one layer has no [`Shape::D2Array`] view (use
//!   [`Shape::D2`]).
//! - Reading a depth value without comparing: bind the same view as an
//!   unfilterable float texture (`texture_2d<f32>`), read it with
//!   `textureSampleLevel` and [`plain_sampler`], and take `.x`. Not
//!   `textureLoad`: naga cannot translate it on a depth type, and WebGL2
//!   reads 0 from a depth texture that has no sampler bound.
//! - Ortho maps whose layer count is a multiple of six get one unused layer,
//!   so that GL does not take them for cubes.
//! - [`DepthViews::copy_to_live`] draws each layer or face (GL cannot copy
//!   depth textures). `DepthBias::clamp` must be 0.
use crate::Capabilities;
use crate::blit::Blit;
use glam::{Mat4, Vec3};
use std::sync::atomic::{AtomicBool, Ordering};

/// The only format of a depth view.
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Cube faces in wgpu's layer order: (forward, up) for each of +X, -X, +Y,
/// -Y, +Z, -Z, as used by [`cube_face_view_projections`].
pub const CUBE_FACES: [(Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::NEG_Y),
    (Vec3::NEG_X, Vec3::NEG_Y),
    (Vec3::Y, Vec3::Z),
    (Vec3::NEG_Y, Vec3::NEG_Z),
    (Vec3::Z, Vec3::NEG_Y),
    (Vec3::NEG_Z, Vec3::NEG_Y),
];

/// What the layers are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthKind {
    /// Independent 2D maps (one sun map, cascades, a map from above).
    Ortho,
    /// Six layers, one per face in [`CUBE_FACES`] order, around a point light.
    Cube,
}

/// Raster depth bias for the casters drawn into a depth view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthBias {
    /// In units of the smallest depth step.
    pub constant: i32,
    /// Times the polygon's depth slope.
    pub slope: f32,
    /// Largest bias; 0 for none. Needs `DownlevelFlags::DEPTH_BIAS_CLAMP`
    /// off WebGPU, so keep it 0 for both.
    pub clamp: f32,
}
impl DepthBias {
    pub fn state(self) -> wgpu::DepthBiasState {
        wgpu::DepthBiasState {
            constant: self.constant,
            slope_scale: self.slope,
            clamp: self.clamp,
        }
    }
}

/// Fixed when the depth views are made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthViewsDesc {
    pub label: &'static str,
    /// Width and height of every layer, in texels.
    pub size: u32,
    /// Ortho: 1 or more. Cube: 6.
    pub layers: u32,
    pub kind: DepthKind,
    pub bias: DepthBias,
    /// Also keep a live map: a copy of the cache, remade every frame the
    /// game asks, that moving casters are drawn over.
    pub live: bool,
}
impl DepthViewsDesc {
    /// `layers` 2D maps, no live map.
    pub fn ortho(label: &'static str, size: u32, layers: u32, bias: DepthBias) -> Self {
        Self {
            label,
            size,
            layers,
            kind: DepthKind::Ortho,
            bias,
            live: false,
        }
    }
    /// One cube (six layers), no live map.
    pub fn cube(label: &'static str, size: u32, bias: DepthBias) -> Self {
        Self {
            label,
            size,
            layers: 6,
            kind: DepthKind::Cube,
            bias,
            live: false,
        }
    }
}

/// A content hash the game computes from whatever its casters are (which
/// meshes, where, the light's position). Starboard hashes nothing itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CacheKey(pub u64);

/// What a cache was drawn for, or would be drawn for now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CacheState {
    pub key: CacheKey,
    /// Where the map is centred: usually the camera's eye.
    pub eye: Vec3,
    /// Unit direction towards the light (ignored for a point light: put its
    /// position in the key).
    pub light: Vec3,
}

/// When a cache goes stale besides a changed key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RedrawRule {
    /// Redraw once the eye is farther than this (metres) from where the
    /// map was drawn. None: the eye never matters.
    pub eye_distance: Option<f32>,
    /// Redraw once the light has turned by more than this (radians). None:
    /// the direction never matters; `Some(0.0)`: any change.
    pub light_angle: Option<f32>,
}

/// Which views a shader binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// One layer as `texture_depth_2d` (Ortho with one layer).
    D2,
    /// Every layer as `texture_depth_2d_array` (any kind; a cube read face
    /// by face with its own matrices and `sb_cube_face`).
    D2Array,
    /// `texture_depth_cube`, sampled by direction (Cube only).
    Cube,
}

/// Depth maps of one size and kind, with their cache state.
pub struct DepthViews {
    desc: DepthViewsDesc,
    state: Cache,
    cache: Maps,
    live: Option<Maps>,
    /// Drawing through GL (WebGL2).
    gl: bool,
    /// GL with a live map: the draws that stand for the texture copy.
    live_draws: Option<LiveDraws>,
    /// Set once the first encode has cleared every layer to 1.
    cleared: AtomicBool,
}

/// What a cache holds and when it goes stale; no GPU involved.
#[derive(Clone, Copy, Debug)]
struct Cache {
    rule: RedrawRule,
    drawn: Option<CacheState>,
    invalid: bool,
}
impl Cache {
    fn stale(&self, now: &CacheState) -> bool {
        let Some(drawn) = self.drawn.as_ref().filter(|_| !self.invalid) else {
            return true;
        };
        if drawn.key != now.key {
            return true;
        }
        if let Some(distance) = self.rule.eye_distance
            && drawn.eye.distance(now.eye) > distance
        {
            return true;
        }
        if let Some(angle) = self.rule.light_angle
            && drawn.light != now.light
            // Zero means any change, even one too small for acos to see.
            && (angle <= 0.0 || drawn.light.angle_between(now.light) > angle)
        {
            return true;
        }
        false
    }
}

struct LiveDraws {
    blit: Blit,
    /// Reads the whole cache: every layer of an array, or a cube.
    group: wgpu::BindGroup,
}

/// One texture with its attachment and binding views.
struct Maps {
    texture: wgpu::Texture,
    /// One `D2` attachment view per layer.
    layers: Vec<wgpu::TextureView>,
    /// Ortho with one layer only.
    d2: Option<wgpu::TextureView>,
    d2_array: wgpu::TextureView,
    /// Cube only.
    cube: Option<wgpu::TextureView>,
}
impl Maps {
    fn new(device: &wgpu::Device, desc: &DepthViewsDesc, label: &str, gl: bool) -> Self {
        // GL takes a square 2D texture of 6n layers for a cube.
        let pad = gl && desc.kind == DepthKind::Ortho && desc.layers.is_multiple_of(6);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: desc.size,
                height: desc.size,
                depth_or_array_layers: desc.layers + u32::from(pad),
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = |dimension, base_array_layer, array_layer_count| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some(label),
                dimension: Some(dimension),
                aspect: wgpu::TextureAspect::DepthOnly,
                base_array_layer,
                array_layer_count: Some(array_layer_count),
                ..Default::default()
            })
        };
        let layers = (0..desc.layers)
            .map(|layer| view(wgpu::TextureViewDimension::D2, layer, 1))
            .collect();
        let d2 = (desc.kind == DepthKind::Ortho && desc.layers == 1)
            .then(|| view(wgpu::TextureViewDimension::D2, 0, 1));
        let d2_array = view(wgpu::TextureViewDimension::D2Array, 0, desc.layers);
        let cube =
            (desc.kind == DepthKind::Cube).then(|| view(wgpu::TextureViewDimension::Cube, 0, 6));
        Self {
            texture,
            layers,
            d2,
            d2_array,
            cube,
        }
    }

    fn view(&self, shape: Shape, desc: &DepthViewsDesc) -> &wgpu::TextureView {
        let view = match shape {
            Shape::D2 => self.d2.as_ref(),
            Shape::D2Array => Some(&self.d2_array),
            Shape::Cube => self.cube.as_ref(),
        };
        view.unwrap_or_else(|| {
            panic!(
                "{}: no {shape:?} view of {:?} depth views with {} layers",
                desc.label, desc.kind, desc.layers
            )
        })
    }
}

/// See [`DepthViews::supports`].
fn supports_shape(shape: Shape, kind: DepthKind, layers: u32, gl: bool) -> bool {
    match (shape, kind) {
        (Shape::D2, DepthKind::Ortho) => layers == 1,
        (Shape::D2Array, DepthKind::Ortho) => !gl || layers > 1,
        (Shape::D2Array, DepthKind::Cube) => !gl,
        (Shape::Cube, DepthKind::Cube) => true,
        (Shape::D2, DepthKind::Cube) | (Shape::Cube, DepthKind::Ortho) => false,
    }
}

/// A depth-only pass into `view`, cleared to 1 or loaded.
fn depth_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<f32>,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
    })
}

impl DepthViews {
    /// Makes the texture(s) with `RENDER_ATTACHMENT | TEXTURE_BINDING |
    /// COPY_SRC | COPY_DST`, every per-layer attachment view, and the
    /// binding views for every [`Shape`] the kind allows. Stale until first
    /// drawn. The first encode of any kind ([`Self::encode_layer`],
    /// [`Self::copy_to_live`], [`Self::encode_live_layer`]) clears every
    /// layer of both maps to 1 before its own work, so layers never drawn
    /// read as lit.
    ///
    /// Panics when `size` is 0 or over the device's
    /// `max_texture_dimension_2d`, when an Ortho kind has no layers or more
    /// than `max_texture_array_layers`, or when a Cube kind has other than
    /// six.
    pub fn new(device: &wgpu::Device, desc: DepthViewsDesc, rule: RedrawRule) -> Self {
        let limits = device.limits();
        assert!(
            desc.size >= 1 && desc.size <= limits.max_texture_dimension_2d,
            "{}: size {} is outside 1..={}",
            desc.label,
            desc.size,
            limits.max_texture_dimension_2d
        );
        match desc.kind {
            DepthKind::Ortho => assert!(
                desc.layers >= 1 && desc.layers <= limits.max_texture_array_layers,
                "{}: {} layers is outside 1..={}",
                desc.label,
                desc.layers,
                limits.max_texture_array_layers
            ),
            DepthKind::Cube => assert!(
                desc.layers == 6,
                "{}: a cube has 6 layers, not {}",
                desc.label,
                desc.layers
            ),
        }
        let gl = Capabilities::from_limits(device).is_gl();
        let cache = Maps::new(device, &desc, desc.label, gl);
        let live = desc
            .live
            .then(|| Maps::new(device, &desc, &format!("{} live", desc.label), gl));
        let live_draws = (gl && desc.live).then(|| {
            let cube = desc.kind == DepthKind::Cube;
            let (blit, source) = if cube {
                let view = cache.cube.as_ref().expect("a cube has a cube view");
                (Blit::depth_layers(device, DEPTH_FORMAT, true), view)
            } else if desc.layers == 1 {
                // The texture is 2D to GL, and its only layer is 0.
                (Blit::depth(device, DEPTH_FORMAT), &cache.layers[0])
            } else {
                (
                    Blit::depth_layers(device, DEPTH_FORMAT, false),
                    &cache.d2_array,
                )
            };
            let group = blit.bind(device, source);
            LiveDraws { blit, group }
        });
        Self {
            desc,
            gl,
            live_draws,
            state: Cache {
                rule,
                drawn: None,
                invalid: false,
            },
            cache,
            live,
            cleared: AtomicBool::new(false),
        }
    }
    pub fn desc(&self) -> &DepthViewsDesc {
        &self.desc
    }
    pub fn set_rule(&mut self, rule: RedrawRule) {
        self.state.rule = rule;
    }

    /// The depth state pipelines drawing into these views must use:
    /// [`DEPTH_FORMAT`], depth write on, `Less`, no stencil, this view's
    /// bias. Pipelines also use one sample and no colour targets.
    pub fn depth_stencil(&self) -> wgpu::DepthStencilState {
        wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: self.desc.bias.state(),
        }
    }

    /// True when nothing is drawn yet, after [`Self::invalidate`], when the
    /// key differs, or when the [`RedrawRule`] says the eye or the light
    /// moved too far from what was drawn.
    pub fn stale(&self, now: &CacheState) -> bool {
        self.state.stale(now)
    }
    /// Records what the cache now holds. Call after encoding its layers.
    pub fn mark_drawn(&mut self, drawn: CacheState) {
        self.state.drawn = Some(drawn);
        self.state.invalid = false;
    }
    /// What the cache was last drawn for.
    pub fn drawn(&self) -> Option<&CacheState> {
        self.state.drawn.as_ref()
    }
    /// Forces a redraw next time (device lost, settings changed).
    pub fn invalidate(&mut self) {
        self.state.invalid = true;
    }

    /// Clears every layer of both maps to 1, once, before the first encode.
    fn clear_once(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.cleared.swap(true, Ordering::Relaxed) {
            return;
        }
        for maps in std::iter::once(&self.cache).chain(&self.live) {
            for layer in &maps.layers {
                depth_pass(encoder, self.desc.label, layer, wgpu::LoadOp::Clear(1.0));
            }
        }
    }

    fn live_maps(&self) -> &Maps {
        self.live
            .as_ref()
            .unwrap_or_else(|| panic!("{}: not made with a live map", self.desc.label))
    }

    fn layer_view<'a>(&self, maps: &'a Maps, layer: u32) -> &'a wgpu::TextureView {
        maps.layers.get(layer as usize).unwrap_or_else(|| {
            panic!(
                "{}: layer {layer} is outside 0..{}",
                self.desc.label,
                maps.layers.len()
            )
        })
    }

    /// A depth-only pass into one layer of the cache, cleared to 1 and
    /// stored. `draw` sets its own pipelines and bind groups. Panics for a
    /// layer past the last.
    pub fn encode_layer(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        layer: u32,
        draw: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) {
        let view = self.layer_view(&self.cache, layer);
        self.clear_once(encoder);
        draw(&mut depth_pass(
            encoder,
            self.desc.label,
            view,
            wgpu::LoadOp::Clear(1.0),
        ));
    }
    /// Copies every layer of the cache into the live map (all six for a
    /// cube). One texture copy; no pass. Live mode only.
    pub fn copy_to_live(&self, encoder: &mut wgpu::CommandEncoder) {
        let live = self.live_maps();
        self.clear_once(encoder);
        if let Some(draws) = &self.live_draws {
            for (layer, target) in (0..).zip(&live.layers) {
                draws.blit.run(encoder, &draws.group, layer, target, true);
            }
            return;
        }
        encoder.copy_texture_to_texture(
            self.cache.texture.as_image_copy(),
            live.texture.as_image_copy(),
            self.cache.texture.size(),
        );
    }
    /// A depth-only pass into one layer of the live map, loading what the
    /// copy left there. Live mode only; call after [`Self::copy_to_live`]
    /// in the same frame. Panics for a layer past the last.
    pub fn encode_live_layer(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        layer: u32,
        draw: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) {
        let view = self.layer_view(self.live_maps(), layer);
        self.clear_once(encoder);
        draw(&mut depth_pass(
            encoder,
            self.desc.label,
            view,
            wgpu::LoadOp::Load,
        ));
    }

    /// Whether [`Self::view`] in `shape` can be bound: the kind and layer
    /// count allow it, and on GL the shape matches the texture (see "On GL"
    /// in the module docs).
    pub fn supports(&self, shape: Shape) -> bool {
        supports_shape(shape, self.desc.kind, self.desc.layers, self.gl)
    }

    /// The cache, for binding. Panics for a shape that is not
    /// [`Self::supports`]ed.
    pub fn view(&self, shape: Shape) -> &wgpu::TextureView {
        self.check_shape(shape);
        self.cache.view(shape, &self.desc)
    }

    fn check_shape(&self, shape: Shape) {
        assert!(
            self.supports(shape),
            "{}: no {shape:?} view of {:?} depth views with {} layers{}",
            self.desc.label,
            self.desc.kind,
            self.desc.layers,
            if self.gl { " on GL" } else { "" }
        );
    }
    /// The live map, for binding; None without live mode.
    pub fn live_view(&self, shape: Shape) -> Option<&wgpu::TextureView> {
        let live = self.live.as_ref()?;
        self.check_shape(shape);
        Some(live.view(shape, &self.desc))
    }
    /// The cache texture, for captures and tests.
    pub fn texture(&self) -> &wgpu::Texture {
        &self.cache.texture
    }

    /// Layout entry for [`Self::view`] or [`Self::live_view`] in `shape`:
    /// sample type `Depth`, not multisampled. Fits group-0 game slots
    /// (binding 16 and up) or the game's own groups.
    pub fn texture_entry(
        binding: u32,
        visibility: wgpu::ShaderStages,
        shape: Shape,
    ) -> wgpu::BindGroupLayoutEntry {
        let view_dimension = match shape {
            Shape::D2 => wgpu::TextureViewDimension::D2,
            Shape::D2Array => wgpu::TextureViewDimension::D2Array,
            Shape::Cube => wgpu::TextureViewDimension::Cube,
        };
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension,
                multisampled: false,
            },
            count: None,
        }
    }
}

/// `sampler_comparison` with `LessEqual`, clamped to edge, for shadow
/// lookups. `filter` Linear gives 2×2 hardware filtering per tap.
pub fn comparison_sampler(device: &wgpu::Device, filter: wgpu::FilterMode) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("depth view comparison"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: filter,
        min_filter: filter,
        mipmap_filter: wgpu::FilterMode::Nearest,
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    })
}
/// A non-filtering `sampler` (nearest, clamped to edge), for reading a
/// depth view as a plain depth value with `textureSampleLevel`;
/// `textureLoad` needs no sampler at all.
pub fn plain_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("depth view plain"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    })
}
pub fn comparison_sampler_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
        count: None,
    }
}
pub fn plain_sampler_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
        count: None,
    }
}

/// An orthographic view of a box around `center`, seen from the light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthoFit {
    pub center: Vec3,
    /// Unit direction towards the light (or `Vec3::Y` for a map from above).
    pub toward_light: Vec3,
    /// Half the width and height covered, metres.
    pub half_extent: f32,
    /// The light's eye sits this far from `center`, towards the light.
    pub back: f32,
    /// Near and far planes from that eye. Standard depth.
    pub near: f32,
    pub far: f32,
    /// Snap the centre to whole texels of a map this many texels wide, so
    /// still shadows don't shimmer when the centre moves. None: no snap.
    pub steady_texels: Option<u32>,
}
impl OrthoFit {
    /// Light view × orthographic projection, right-handed, depth 0..1. The
    /// up vector is `Vec3::Y`, or `Vec3::Z` when the light is within ~8°
    /// of straight up or down.
    ///
    /// With `steady_texels`, `center` is snapped in a light space anchored
    /// at the world origin (as [`light_view`] does for steady maps), so the
    /// texel lattice stays put while the centre moves; depth is unchanged.
    pub fn view_projection(&self) -> Mat4 {
        let l = self.toward_light;
        let up = if l.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let h = self.half_extent;
        let Some(texels) = self.steady_texels else {
            let eye = self.center + l * self.back;
            let view = Mat4::look_at_rh(eye, self.center, up);
            return Mat4::orthographic_rh(-h, h, -h, h, self.near, self.far) * view;
        };
        // Same rotation as above, from a fixed origin: light-space x and y
        // of a world point don't depend on where the map is centred.
        let view = Mat4::look_at_rh(l, Vec3::ZERO, up);
        let c = view.transform_point3(self.center);
        let texel = h * 2.0 / texels as f32;
        let (x, y) = ((c.x / texel).round() * texel, (c.y / texel).round() * texel);
        // The light's eye, `back` towards the light from the centre, at
        // view-space z = c.z + back; planes are `near`/`far` in front of it.
        let eye_z = c.z + self.back;
        let proj = Mat4::orthographic_rh(
            x - h,
            x + h,
            y - h,
            y + h,
            self.near - eye_z,
            self.far - eye_z,
        );
        proj * view
    }
}

/// Keeps a map's centre at `held` until `center` is more than `distance`
/// from it, then moves it to `center`. For games that recentre on their own
/// schedule rather than through [`RedrawRule::eye_distance`].
pub fn hold_center(held: Vec3, center: Vec3, distance: f32) -> Vec3 {
    if held.distance(center) > distance {
        center
    } else {
        held
    }
}

/// Keeps a map's half-size at `held` while `needed` is between 0.6 × `held`
/// and `held`; otherwise sets it to `needed × room`. Every change of size
/// moves every texel, so a steady map changes size rarely.
pub fn hold_size(held: &mut f32, needed: f32, room: f32) -> f32 {
    if !(needed <= *held && needed >= *held * 0.6) {
        *held = needed * room;
    }
    *held
}

/// Texel-steady fitting for [`fit_box`]: snap to a map `texels` wide, with
/// the half-size held by [`hold_size`] in `held` and grown by `room`.
#[derive(Debug)]
pub struct Steady<'a> {
    pub texels: u32,
    pub held: &'a mut f32,
    pub room: f32,
}

/// A light's view for [`fit_box`], right-handed, looking along
/// `-toward_light`.
/// - Steady maps (`center` None): from `toward_light` to the origin, so the
///   texel lattice doesn't move with the scene. Up is `Vec3::Z` when
///   `|toward_light.y| > 0.99`, else `Vec3::Y`.
/// - Unsteady maps (`center` Some): from `center + toward_light` to
///   `center`, up `Vec3::Y`.
pub fn light_view(toward_light: Vec3, center: Option<Vec3>) -> Mat4 {
    match center {
        None => {
            let up = if toward_light.y.abs() > 0.99 {
                Vec3::Z
            } else {
                Vec3::Y
            };
            Mat4::look_at_rh(toward_light, Vec3::ZERO, up)
        }
        Some(c) => Mat4::look_at_rh(c + toward_light, c, Vec3::Y),
    }
}

/// Fits an orthographic map around the box `min..max`, seen through `view`
/// (from [`light_view`]). Takes the box's eight corners into light space and
/// uses their bounds: half-size = the larger side / 2 + 0.1 m, depth from
/// `-hi.z - 0.5` to `-lo.z + 8.0` (room for receivers below the box). With
/// `steady`, the half-size is held by [`hold_size`] and the centre snapped to
/// the texel lattice in light space.
///
/// Returns projection × view and `[width, depth]` in metres (for a PCF bias
/// in metres). The arithmetic is fixed: games' pixels depend on it exactly.
pub fn fit_box(view: Mat4, min: Vec3, max: Vec3, steady: Option<Steady<'_>>) -> (Mat4, [f32; 2]) {
    let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
    for i in 0..8 {
        let pick = |b: usize, a: f32, c: f32| if i & b == 0 { a } else { c };
        let p = view.transform_point3(Vec3::new(
            pick(1, min.x, max.x),
            pick(2, min.y, max.y),
            pick(4, min.z, max.z),
        ));
        (lo, hi) = (lo.min(p), hi.max(p));
    }
    let mut mid = (lo + hi) * 0.5;
    let mut half = (hi.x - lo.x).max(hi.y - lo.y) * 0.5 + 0.1;
    if let Some(Steady { texels, held, room }) = steady {
        half = hold_size(held, half, room);
        let texel = half * 2.0 / texels as f32;
        mid.x = (mid.x / texel).round() * texel;
        mid.y = (mid.y / texel).round() * texel;
    }
    let depth = hi.z - lo.z + 8.5;
    let proj = Mat4::orthographic_rh(
        mid.x - half,
        mid.x + half,
        mid.y - half,
        mid.y + half,
        -hi.z - 0.5,
        -lo.z + 8.0,
    );
    (proj * view, [half * 2.0, depth])
}

/// View × projection of each face of a cube around `at`, in [`CUBE_FACES`]
/// order: 90° square perspective, standard depth from `near` to `far`.
/// Rows are flipped so layer `k`, sampled through a [`Shape::Cube`] view by
/// direction, shows what face `k` drew; the same matrices also work face by
/// face through [`Shape::D2Array`] with `sb_shadow_coord`. The flip
/// reverses winding: pipelines that cull must swap `front_face`.
///
/// Why the flip: a face looked at with its [`CUBE_FACES`] up vector puts
/// that up at the top row, but cube sampling puts it at the bottom (for
/// +X, whose up is -Y, sampled rows run down along -Y and columns along
/// -Z). Negating clip-space y
/// mirrors the rows to match. A mirror turns counter-clockwise triangles
/// clockwise on screen, so a pipeline that culls back faces of
/// counter-clockwise meshes uses `FrontFace::Cw` with these matrices (or
/// culls nothing).
pub fn cube_face_view_projections(at: Vec3, near: f32, far: f32) -> [Mat4; 6] {
    let flip = Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0));
    let proj = flip * Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1.0, near, far);
    CUBE_FACES.map(|(forward, up)| proj * Mat4::look_to_rh(at, forward, up))
}

/// The [`crate::wgsl::Module::Shadow`] source: the lookups in the module
/// docs. Comparisons use `textureSampleCompareLevel` (mip 0), so they need
/// no derivatives and work in any stage and under any control flow.
pub(crate) const WGSL: &str = r#"// starboard: depth-view lookups (shadows)
fn sb_shadow_coord(clip: vec4<f32>) -> vec3<f32> {
    let ndc = clip.xyz / clip.w;
    return vec3<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}

fn sb_shadow_pcf(map: texture_depth_2d, s: sampler_comparison,
                 coord: vec3<f32>, side: u32, spread: f32) -> f32 {
    if (any(coord.xy < vec2<f32>(0.0)) || any(coord.xy > vec2<f32>(1.0)) || coord.z > 1.0) {
        return 1.0;
    }
    let n = max(side, 1u);
    let step = spread / vec2<f32>(textureDimensions(map));
    let first = -0.5 * f32(n - 1u);
    var sum = 0.0;
    for (var j = 0u; j < n; j++) {
        for (var i = 0u; i < n; i++) {
            let o = (vec2<f32>(f32(i), f32(j)) + first) * step;
            sum += textureSampleCompareLevel(map, s, coord.xy + o, coord.z);
        }
    }
    return sum / f32(n * n);
}

fn sb_shadow_pcf_layer(map: texture_depth_2d_array, s: sampler_comparison,
                       coord: vec3<f32>, layer: u32, side: u32, spread: f32) -> f32 {
    if (coord.z > 1.0) {
        return 1.0;
    }
    let n = max(side, 1u);
    let step = spread / vec2<f32>(textureDimensions(map));
    let first = -0.5 * f32(n - 1u);
    var sum = 0.0;
    for (var j = 0u; j < n; j++) {
        for (var i = 0u; i < n; i++) {
            let o = (vec2<f32>(f32(i), f32(j)) + first) * step;
            let uv = clamp(coord.xy + o, vec2<f32>(0.0), vec2<f32>(1.0));
            sum += textureSampleCompareLevel(map, s, uv, layer, coord.z);
        }
    }
    return sum / f32(n * n);
}

fn sb_cube_face(direction: vec3<f32>) -> u32 {
    let a = abs(direction);
    if (a.z >= a.x && a.z >= a.y) {
        return select(4u, 5u, direction.z < 0.0);
    }
    if (a.y >= a.x) {
        return select(2u, 3u, direction.y < 0.0);
    }
    return select(0u, 1u, direction.x < 0.0);
}
"#;

#[cfg(test)]
mod tests;
