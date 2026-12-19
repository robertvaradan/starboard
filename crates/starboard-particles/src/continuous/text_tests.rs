//! Text-level and CPU-reference tests: the composed shaders validate with
//! naga, the generated text is fingerprinted, and the CPU mirror behaves
//! (shapes, cones, seeks, determinism). No GPU needed.
use super::reference::{self as r, World};
use super::wgsl::{self as cw, billboard_wgsl};
use super::*;
use crate::base::wgsl::{compose_draw, compose_program, fingerprint, validate};
use crate::base::{ParticleHooks, ParticleSlots, ProgramOptions};
use glam::{Mat4, Vec2, Vec4};
use starboard_render::GameSlots;
use starboard_render::wgsl::{HookSource, Hooks, Module, SB_PARTICLE, compose};

fn prelude(hooks: &Hooks, modules: &[Module]) -> String {
    compose(&GameSlots::default(), hooks, modules, "")
}

/// The emitters' declarations as the base would add them for a program:
/// the tests have no buffers, so the text goes in with the game's slots.
fn slots_with(extra: &str, modules: Vec<Module>) -> ParticleSlots {
    ParticleSlots {
        entries: Vec::new(),
        wgsl: [cw::binding_wgsl().as_str(), cw::MOTION_BINDING, extra].concat(),
        modules,
    }
}

fn layout() -> Layout {
    let mut layout = Layout::default();
    layout.add("wisp", 32);
    layout
}

fn program_source(hooks: &Hooks, particle_hooks: &ParticleHooks, extra: &str) -> String {
    let modules = vec![Module::Noise];
    compose_program(
        &prelude(hooks, &modules),
        &slots_with(extra, modules),
        particle_hooks,
        &ProgramOptions::default(),
        &layout(),
        &[recipe("wisp")],
    )
    .unwrap()
}

#[test]
fn the_standard_program_validates_with_and_without_game_hooks() {
    let source = program_source(&Hooks::default(), &ParticleHooks::default(), "");
    validate(&source).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(source.contains("wisp_update(i, local - WISP_BASE, slot);"));
    // The game's wind and ground replace the defaults, reading its own declarations.
    let hooks = ParticleHooks {
        wind: Some(
            "fn sb_wind(p: vec3<f32>, t: f32) -> vec3<f32> { return vec3(GUST, 0.0, sin(t)); }"
                .into(),
        ),
        ground: Some("fn sb_ground(xz: vec2<f32>) -> f32 { return xz.x * 0.25 + GUST; }".into()),
    };
    let source = program_source(&Hooks::default(), &hooks, "const GUST: f32 = 2.0;\n");
    validate(&source).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(source.matches("fn sb_wind(").count(), 1);
    assert_eq!(source.matches("fn sb_ground(").count(), 1);
    // A game's fog and light hooks compose as well.
    let hooks = Hooks {
        fog: Some(HookSource::Game(
            "fn sb_fog(color: vec3<f32>, world: vec3<f32>, kind: u32) -> vec3<f32> { return color * 0.5; }".into(),
        )),
        ..Hooks::default()
    };
    validate(&program_source(&hooks, &ParticleHooks::default(), ""))
        .unwrap_or_else(|e| panic!("{e:#}"));
}

#[test]
fn the_helpers_do_not_clash_with_the_cores_noise_names() {
    // `sb_hash3` is the core's; the continuous streams use `sb_rng_*`.
    let source = program_source(&Hooks::default(), &ParticleHooks::default(), "");
    assert_eq!(source.matches("fn sb_hash3(").count(), 1);
    validate(&source).unwrap_or_else(|e| panic!("{e:#}"));
}

#[test]
fn a_game_recipe_may_build_on_the_helpers() {
    // A recipe of its own: the emitter's looping age and spawn point, drawn as it likes.
    let recipe = Recipe {
        name: "wisp".into(),
        wgsl: "fn wisp_update(i: SbInstance, local: u32, slot: u32) {
            let e = sb_emitter_of(i);
            let a = sb_loop_age(e, local, i.time.x);
            if a.x < 0.0 { sb_hide(slot); return; }
            let key = sb_loop_key(e, local, a.z);
            let wobble = sb_rng_sym(key, SB_STREAM_FREE) * 0.1;
            let p = (i.transform * vec4(sb_spawn_point(e, key) + vec3(wobble, a.x, 0.0), 1.0)).xyz;
            sb_continuous_write(i, e, slot, p, a.x, a.y);
        }"
        .into(),
    };
    let modules = vec![];
    let source = compose_program(
        &prelude(&Hooks::default(), &modules),
        &slots_with("", modules),
        &ParticleHooks::default(),
        &ProgramOptions::default(),
        &layout(),
        &[recipe],
    )
    .unwrap();
    validate(&source).unwrap_or_else(|e| panic!("{e:#}"));
}

#[test]
fn every_billboard_validates() {
    for blend in [Blend::Opaque, Blend::Additive, Blend::Alpha, Blend::Smoke] {
        for lit in [false, true] {
            let name = "puff";
            let draw = DrawRecipe::new(
                name,
                Vec::new(),
                &billboard_wgsl(name, blend, lit),
                blend,
                starboard_render::Stage::Transparent,
                0..32,
            );
            let modules = vec![];
            let source = compose_draw(
                &prelude(&Hooks::default(), &modules),
                &ParticleSlots::default(),
                &ParticleHooks::default(),
                &ProgramOptions::default(),
                &draw,
                32,
            )
            .unwrap();
            validate(&source).unwrap_or_else(|e| panic!("{blend:?} lit {lit}: {e:#}"));
            assert!(source.contains("fn vs_puff(") && source.contains("fn fs_puff("));
            assert_eq!(
                billboard_wgsl(name, blend, lit).contains("sb_light("),
                lit,
                "{blend:?}"
            );
            assert!(source.contains("sb_fog("), "always fogged");
        }
    }
}

#[test]
fn guard_the_continuous_text() {
    // The text is the contract the CPU mirror is written against: changing
    // it changes the bits every game's looping particles come out as.
    // Update the number on purpose, with the mirror in `reference`.
    let text = [cw::EMITTER_BINDING, cw::HELPERS].concat();
    assert_eq!(
        fingerprint(&text),
        5_916_758_495_577_798_127,
        "{}",
        text.len()
    );
}

#[test]
fn the_gpu_struct_is_the_wgsl_struct() {
    assert_eq!(size_of::<GpuEmitter>() as u64, EMITTER_BYTES);
    // Offsets in bytes: the eight 16-byte rows (shape ... mode), then size,
    // size_at, size_inv, colour, colour_at, colour_inv (eight keys each) and
    // counts, accel, hit.
    let e = GpuEmitter::default();
    let base = &e as *const _ as usize;
    let at = |p: *const u8| p as usize - base;
    assert_eq!(at(e.size.as_ptr().cast()), 128);
    assert_eq!(at(e.size_at.as_ptr().cast()), 160);
    assert_eq!(at(e.size_inv.as_ptr().cast()), 192);
    assert_eq!(at(e.color.as_ptr().cast()), 224);
    assert_eq!(at(e.color_at.as_ptr().cast()), 352);
    assert_eq!(at(e.color_inv.as_ptr().cast()), 384);
    assert_eq!(at(e.counts.as_ptr().cast()), 416);
    assert_eq!(at(e.accel.as_ptr().cast()), 432);
    assert_eq!(at(e.hit.as_ptr().cast()), 448);
}

// ----- The CPU mirror -----

fn desc(shape: Shape) -> EmitterDesc {
    EmitterDesc {
        mode: Mode::Looping,
        shape,
        rate: Rate::Constant(20.0),
        lifetime: [1.0, 3.0],
        velocity: Vec3::new(0.0, 2.0, 0.0),
        spread: 0.0,
        drag: 0.0,
        acceleration: Vec3::ZERO,
        ground_hit: GroundHit::Keep,
        snap_to_ground: None,
        ground: None,
        size: OverLife(vec![(0.0, 0.1), (0.5, 0.4), (1.0, 0.0)]),
        color: OverLife(vec![
            (0.0, Vec4::new(1.0, 1.0, 1.0, 0.0)),
            (0.2, Vec4::new(1.0, 0.5, 0.0, 1.0)),
            (1.0, Vec4::new(0.0, 0.0, 0.0, 0.0)),
        ]),
        budget: 256,
        kind: SB_PARTICLE,
        seed: 42,
    }
}

fn gpu(desc: &EmitterDesc) -> GpuEmitter {
    GpuEmitter::new(desc, desc.slots_in_use())
}

#[test]
fn random_numbers_are_stable_and_in_range() {
    // Known values: any change here changes every game's particles.
    let key = r::key(1, 2, 3);
    assert_eq!(key, r::key(1, 2, 3));
    assert_ne!(key, r::key(1, 3, 2), "order matters");
    assert_ne!(key, r::key(2, 2, 3));
    let (mut sum, n) = (0.0f64, 20_000u32);
    for k in 0..n {
        let u = r::rng(key, k);
        assert!((0.0..1.0).contains(&u));
        let s = r::rng_sym(key, k);
        assert!((-1.0..1.0).contains(&s));
        sum += f64::from(u);
    }
    assert!(
        (sum / f64::from(n) - 0.5).abs() < 0.01,
        "mean {}",
        sum / f64::from(n)
    );
    // 12-bit numbers are exact multiples of 1/2048 after the symmetric map.
    assert_eq!((r::rng_sym(key, 5) * 2048.0).fract(), 0.0);
}

#[test]
fn shapes_cover_their_volume_and_stay_inside() {
    let inside = |shape: Shape, check: &dyn Fn(Vec3) -> bool, extent: Vec3| {
        let e = gpu(&desc(shape));
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for n in 0..20_000u32 {
            let p = r::spawn_point(&e, r::key(42, n, 0));
            assert!(check(p), "{shape:?}: {p}");
            lo = lo.min(p);
            hi = hi.max(p);
        }
        // Reaches close to every edge.
        assert!(
            (hi - lo - extent * 2.0).abs().max_element() <= extent.max_element() * 0.02,
            "{lo} {hi}"
        );
    };
    inside(Shape::Point, &|p| p == Vec3::ZERO, Vec3::ZERO);
    inside(
        Shape::Disc { radius: 3.0 },
        &|p| p.y == 0.0 && p.x * p.x + p.z * p.z <= 9.0,
        Vec3::new(3.0, 0.0, 3.0),
    );
    let half = Vec3::new(1.0, 2.0, 4.0);
    inside(
        Shape::Box { half_extents: half },
        &|p| p.abs().cmple(half).all(),
        half,
    );
    inside(
        Shape::Line { length: 5.0 },
        &|p| p.y == 0.0 && p.z == 0.0 && p.x.abs() <= 2.5,
        Vec3::new(2.5, 0.0, 0.0),
    );
    // A disc is uniform in area: the inner half-radius circle holds a quarter.
    let e = gpu(&desc(Shape::Disc { radius: 1.0 }));
    let near = (0..40_000u32)
        .filter(|&n| {
            let p = r::spawn_point(&e, r::key(1, n, 0));
            p.x * p.x + p.z * p.z < 0.25
        })
        .count();
    assert!((near as f32 / 40_000.0 - 0.25).abs() < 0.01, "{near}");
}

#[test]
fn cones_stay_within_the_half_angle_and_fill_it() {
    for (axis, spread) in [
        (Vec3::new(0.0, 3.0, 0.0), 0.5f32),
        (Vec3::new(1.0, -2.0, 0.5), 1.2),
        (Vec3::new(0.0, 0.0, -2.0), 0.05),
        (Vec3::new(0.3, 0.1, 5.0), 3.1),
    ] {
        let mut d = desc(Shape::Point);
        d.velocity = axis;
        d.spread = spread;
        let e = gpu(&d);
        let unit = axis.normalize();
        let (mut widest, mut sum_cos) = (0.0f32, 0.0f64);
        for n in 0..20_000u32 {
            let v = r::spawn_velocity(&e, r::key(5, n, 0));
            assert!(
                (v.length() - axis.length()).abs() < 1e-4 * axis.length(),
                "speed kept: {v}"
            );
            let cos = (v / v.length()).dot(unit);
            assert!(
                cos >= spread.cos() - 1e-5,
                "outside the cone: {cos} vs {}",
                spread.cos()
            );
            widest = widest.max(cos.clamp(-1.0, 1.0).acos());
            sum_cos += f64::from(cos);
        }
        assert!(
            widest > spread * 0.98,
            "the cone is filled out to {widest} of {spread}"
        );
        // Uniform over the cap: mean cosine is the middle of [cos(spread), 1].
        let mean = (1.0 + f64::from(spread.cos())) / 2.0;
        assert!(
            (sum_cos / 20_000.0 - mean).abs() < 0.01,
            "{} vs {mean}",
            sum_cos / 20_000.0
        );
    }
    // No spread: exactly the velocity, bit for bit.
    let e = gpu(&desc(Shape::Point));
    assert_eq!(r::spawn_velocity(&e, 7), Vec3::new(0.0, 2.0, 0.0));
}

fn looping_frame<'a>(world: &'a World<'a>, time: f32) -> r::Frame<'a> {
    r::Frame {
        transform: Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)),
        time,
        dt: 0.0,
        slots: 0,
        emitter_index: 0,
        world,
    }
}

#[test]
fn looping_states_are_a_pure_function_of_time() {
    let d = desc(Shape::Disc { radius: 2.0 });
    let e = gpu(&d);
    let w = World::calm();
    let slots = d.slots_in_use();
    assert_eq!(slots, 60, "20 per second living up to 3 s");
    let times = [
        0.0f32, 0.37, 1.0, 5.5, 5.5, 2.25, 100.0, 0.37, 1234.5, 0.0, -3.0,
    ];
    let mut seen: Vec<(f32, Vec<r::State>)> = Vec::new();
    for t in times {
        let frame = looping_frame(&w, t);
        let states: Vec<_> = (0..slots).map(|l| r::loop_state(&e, &frame, l)).collect();
        match seen.iter().find(|(s, _)| *s == t) {
            Some((_, first)) => assert_eq!(&states, first, "t = {t} after a seek"),
            None => seen.push((t, states)),
        }
    }
    // Evaluation order of the slots does not matter either.
    let frame = looping_frame(&w, 7.7);
    let forward: Vec<_> = (0..slots).map(|l| r::loop_state(&e, &frame, l)).collect();
    let mut backward: Vec<_> = (0..slots)
        .rev()
        .map(|l| r::loop_state(&e, &frame, l))
        .collect();
    backward.reverse();
    assert_eq!(forward, backward);
}

#[test]
fn looping_slots_hold_the_rate_and_lifetimes() {
    let d = desc(Shape::Point);
    let e = gpu(&d);
    let slots = d.slots_in_use();
    let period = d.loop_period();
    assert_eq!(period, 3.0);
    // Steady state: the aging rate (not the lifetime) is uniform between 1/max
    // and 1/min, so the mean lifetime is ln(max/min) / (1/min - 1/max) and on
    // average rate x that are alive.
    let mean_life = (3.0f32).ln() / (1.0 - 1.0 / 3.0);
    let (mut total, steps) = (0u32, 400u32);
    for step in 0..steps {
        let t = 10.0 + step as f32 * 0.05;
        total += (0..slots)
            .filter(|&l| r::loop_age(&e, l, t)[0] >= 0.0)
            .count() as u32;
    }
    let alive = total as f32 / steps as f32;
    assert!(
        (alive - 20.0 * mean_life).abs() < 2.5,
        "{alive} alive on average"
    );
    // Each slot is born once per cycle, ages are inside the life, lives inside the range.
    for l in 0..slots {
        let mut births = 0;
        let mut was_alive = false;
        for step in 0..2400u32 {
            let t = 20.0 + step as f32 * 0.005;
            let [age, rate, _] = r::loop_age(&e, l, t);
            let life = 1.0 / rate;
            assert!((0.999..=3.001).contains(&life), "life {life}");
            let alive = age >= 0.0;
            if alive {
                assert!(age < life * 1.000_001);
                if !was_alive {
                    births += 1;
                }
            }
            was_alive = alive;
        }
        // 12 s is four cycles.
        assert!((3..=5).contains(&births), "slot {l} born {births} times");
    }
}

#[test]
fn a_budget_shorter_than_the_lives_cuts_them_to_the_cycle() {
    let mut d = desc(Shape::Point);
    d.budget = 20;
    let e = gpu(&d);
    assert_eq!(d.slots_in_use(), 20);
    assert_eq!(d.loop_period(), 1.0);
    for l in 0..20 {
        for step in 0..500u32 {
            let [age, rate, _] = r::loop_age(&e, l, 30.0 + step as f32 * 0.01);
            assert!(rate >= 0.999, "life {} is cut to the cycle", 1.0 / rate);
            assert!(age < 1.0);
        }
    }
}

#[test]
fn looping_particles_follow_the_placement_and_the_air() {
    let mut d = desc(Shape::Point);
    d.velocity = Vec3::new(1.0, 0.0, 0.0);
    d.drag = 2.0;
    let e = gpu(&d);
    let calm = World::calm();
    let wind = World {
        wind: &|_, _| Vec3::new(0.0, 0.0, 4.0),
        ground: &|_| NO_GROUND_FOR_TEST,
    };
    let (mut checked, l) = (0, 3);
    for step in 0..400u32 {
        let t = 12.0 + step as f32 * 0.03;
        let frame = |w| r::Frame {
            transform: Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)),
            time: t,
            dt: 0.0,
            slots: 60,
            emitter_index: 0,
            world: w,
        };
        let still = r::loop_state(&e, &frame(&calm), l);
        let blown = r::loop_state(&e, &frame(&wind), l);
        if still[20] <= 0.0 {
            continue;
        }
        // Without wind: straight along +x from the emitter, slowing down.
        assert!((still[13] - 2.0).abs() < 1e-5 && (still[14] - 3.0).abs() < 1e-5);
        assert!(still[12] > 1.0);
        // With wind: pushed along +z, and more the longer it lives.
        let age = still[20];
        assert!(
            blown[14] > 3.0 + 0.5 * 4.0 * age * age / (1.0 + age) - 1e-3,
            "age {age}"
        );
        assert_eq!(blown[12], still[12], "the wind has no x: the same bits");
        checked += 1;
    }
    assert!(checked > 50, "{checked}");
}

const NO_GROUND_FOR_TEST: f32 = r::NO_GROUND;

#[test]
fn ground_following_keeps_particles_above_the_heightmap() {
    let mut d = desc(Shape::Box {
        half_extents: Vec3::new(5.0, 0.5, 5.0),
    });
    d.velocity = Vec3::new(0.5, -3.0, 0.0);
    d.ground = Some(0.25);
    let e = gpu(&d);
    let hills = World {
        wind: &|_, _| Vec3::ZERO,
        ground: &|xz: Vec2| (xz.x * 0.5).sin().abs() * 2.0 + 1.0,
    };
    let mut lifted = 0;
    for step in 0..300u32 {
        let t = 9.0 + step as f32 * 0.07;
        let frame = r::Frame {
            transform: Mat4::IDENTITY,
            time: t,
            dt: 0.0,
            slots: 60,
            emitter_index: 0,
            world: &hills,
        };
        for l in 0..60 {
            let s = r::loop_state(&e, &frame, l);
            if s[20] <= 0.0 {
                continue;
            }
            let ground = (hills.ground)(Vec2::new(s[12], s[14]));
            assert!(s[13] >= ground + 0.25 - 1e-4, "{} under {ground}", s[13]);
            lifted += usize::from(s[13] <= ground + 0.2501);
        }
    }
    assert!(lifted > 100, "the ground did hold particles up ({lifted})");
}

#[test]
fn over_life_keys_interpolate_in_the_mirror() {
    let e = gpu(&desc(Shape::Point));
    assert_eq!(r::size_over_life(&e, 0.0), 0.1);
    assert!((r::size_over_life(&e, 0.25) - 0.25).abs() < 1e-6);
    assert!((r::size_over_life(&e, 0.5) - 0.4).abs() < 1e-6);
    assert_eq!(r::size_over_life(&e, 1.0), 0.0);
    assert_eq!(r::size_over_life(&e, 7.0), 0.0, "held past the last key");
    assert_eq!(r::color_over_life(&e, 0.0), Vec4::new(1.0, 1.0, 1.0, 0.0));
    let mid = r::color_over_life(&e, 0.1);
    assert!(
        (mid - Vec4::new(1.0, 0.75, 0.5, 0.5)).abs().max_element() < 1e-6,
        "{mid}"
    );
    // One key is a constant.
    let mut d = desc(Shape::Point);
    d.size = OverLife::constant(2.0);
    assert_eq!(r::size_over_life(&gpu(&d), 0.7), 2.0);
}

/// A zigzag of eight keys: size 0, 2, 0, 2 ... and colour whose alpha does
/// the same, at the eighths.
fn zigzag() -> EmitterDesc {
    let mut d = desc(Shape::Point);
    d.size = OverLife(
        (0..8)
            .map(|k| (k as f32 / 8.0, (k % 2) as f32 * 2.0))
            .collect(),
    );
    d.color = OverLife(
        (0..8)
            .map(|k| {
                (
                    k as f32 / 8.0,
                    Vec4::new(k as f32, 0.0, 0.0, (k % 2) as f32),
                )
            })
            .collect(),
    );
    d
}

#[test]
fn eight_keys_interpolate_in_the_mirror() {
    let d = zigzag();
    d.validate().unwrap();
    let e = gpu(&d);
    for k in 0..8 {
        let at = k as f32 / 8.0;
        assert_eq!(r::size_over_life(&e, at), (k % 2) as f32 * 2.0, "key {k}");
        assert_eq!(r::color_over_life(&e, at).x, k as f32, "key {k}");
        // Halfway to the next key.
        if k < 7 {
            let mid = at + 1.0 / 16.0;
            assert!((r::size_over_life(&e, mid) - 1.0).abs() < 1e-6);
            assert!((r::color_over_life(&e, mid).w - 0.5).abs() < 1e-6);
        }
    }
    assert_eq!(
        r::size_over_life(&e, 9.0),
        2.0,
        "held past the last key (7, odd)"
    );
    assert_eq!(r::color_over_life(&e, 9.0).x, 7.0);
}

#[test]
fn windows_end_and_start_spawns_and_live_particles_finish() {
    let mut d = desc(Shape::Point);
    d.lifetime = [1.0, 1.0];
    let e = gpu(&d).window(Some(10.0), Some(12.0));
    let slots = d.slots_in_use();
    let alive = |t: f32| {
        (0..slots)
            .filter(|&l| r::loop_age(&e, l, t)[0] >= 0.0)
            .count()
    };
    assert_eq!(alive(9.9), 0);
    assert!(alive(10.5) > 5);
    assert!(alive(11.9) > 15);
    assert!(alive(12.5) > 5, "born before 12.0 and still alive");
    assert_eq!(alive(13.5), 0, "all finished");
}

#[test]
fn the_sim_mirror_is_deterministic_and_resets() {
    let mut d = desc(Shape::Box {
        half_extents: Vec3::ONE,
    });
    d.mode = Mode::Simulated;
    d.budget = 40;
    d.spread = 0.3;
    d.drag = 1.5;
    let hooks = World {
        wind: &|p, t| Vec3::new(1.0 + p.y * 0.1, 0.0, t.sin()),
        ground: &|_| NO_GROUND_FOR_TEST,
    };
    let run = |ring: &mut Ring,
               sim: &mut r::SimSlots,
               counter: &mut SpawnCounter,
               frames: u32,
               reset: bool| {
        let mut t = 0.0f32;
        for k in 0..frames {
            let dt = 0.1;
            t += dt;
            let due = counter.due(&d.rate, f64::from(t - dt), f64::from(t), (-3.0e38, 3.0e38));
            let spawn = ring.take(due);
            let e = gpu(&d).with_frame(spawn, reset && k == 0);
            let frame = r::Frame {
                transform: Mat4::from_translation(Vec3::Y),
                time: t,
                dt,
                slots: 40,
                emitter_index: 3,
                world: &hooks,
            };
            sim.step(&e, &frame);
        }
    };
    let (mut ring, mut sim, mut counter) =
        (Ring::new(40), r::SimSlots::new(40), SpawnCounter::default());
    run(&mut ring, &mut sim, &mut counter, 30, true);
    let first = sim.clone();
    let live = first.states.iter().filter(|s| s[21] > 0.0).count();
    assert!(live > 20, "{live} particles in the air after 3 s");
    for s in first.states.iter().filter(|s| s[21] > 0.0) {
        assert!(s[20] * s[21] < 1.0, "age below life");
        assert_eq!(s[23], 3.0, "emitter index");
    }
    // Reset, and the same frames again: the same bits (the stale state is not read).
    ring.reset();
    counter.reset();
    run(&mut ring, &mut sim, &mut counter, 30, true);
    assert_eq!(sim, first);
    // Starting from garbage in the slots changes nothing after a reset frame.
    let mut dirty = r::SimSlots::new(40);
    for (i, s) in dirty.states.iter_mut().enumerate() {
        *s = [i as f32 + 0.5; 24];
    }
    let (mut ring, mut counter) = (Ring::new(40), SpawnCounter::default());
    run(&mut ring, &mut dirty, &mut counter, 30, true);
    assert_eq!(dirty, first);
}

#[test]
fn simulated_particles_keep_their_place_when_the_emitter_moves() {
    let mut d = desc(Shape::Point);
    d.mode = Mode::Simulated;
    d.budget = 8;
    d.velocity = Vec3::ZERO;
    let w = World::calm();
    let mut sim = r::SimSlots::new(8);
    let mut ring = Ring::new(8);
    let frame = |at: Vec3, t: f32| r::Frame {
        transform: Mat4::from_translation(at),
        time: t,
        dt: 0.1,
        slots: 8,
        emitter_index: 0,
        world: &w,
    };
    let e = gpu(&d).with_frame(ring.take(2), true);
    sim.step(&e, &frame(Vec3::ZERO, 0.1));
    let before: Vec<_> = (0..2).map(|l| sim.states[l]).collect();
    let e = gpu(&d).with_frame(ring.take(0), false);
    sim.step(&e, &frame(Vec3::new(50.0, 0.0, 0.0), 0.2));
    for (l, before) in before.iter().enumerate() {
        assert_eq!(
            &sim.states[l][12..15],
            &before[12..15],
            "no velocity, no wind: it stays"
        );
        assert!(sim.states[l][20] > before[20], "but it aged");
    }
}

// ----- States that must not change when a feature is off -----

/// FNV-1a over the bits of the numbers fed to it.
struct Hash(u64);
impl Hash {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn floats(&mut self, values: &[f32]) {
        for v in values {
            for b in v.to_bits().to_le_bytes() {
                self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
}

/// Every looping and simulated state of a fixed set of descriptions, hashed.
/// The descriptions use no ground, no gravity and at most four keys, so the
/// numbers pinned here are the layer's as first shipped: later options must
/// leave them alone when they are off.
fn pinned_states_hash() -> u64 {
    let mut hash = Hash::new();
    let hooks = World {
        wind: &|p, t| Vec3::new(1.0 + p.y * 0.1, 0.0, (t * 3.0).fract()),
        ground: &|_| NO_GROUND_FOR_TEST,
    };
    for (n, shape) in [
        Shape::Point,
        Shape::Disc { radius: 2.0 },
        Shape::Box {
            half_extents: Vec3::new(1.0, 2.0, 0.5),
        },
        Shape::Line { length: 3.0 },
    ]
    .into_iter()
    .enumerate()
    {
        let mut d = desc(shape);
        d.spread = 0.2 * n as f32;
        d.drag = [0.0, 0.5, 1.5, 0.0][n];
        let e = gpu(&d);
        for t in [0.0f32, 0.37, 2.25, 7.7, 100.0, 0.37] {
            let frame = looping_frame(&hooks, t);
            for l in 0..d.slots_in_use() {
                hash.floats(&r::loop_state(&e, &frame, l));
            }
        }
        let mut sim_desc = d.clone();
        sim_desc.mode = Mode::Simulated;
        sim_desc.budget = 40;
        let (mut ring, mut counter, mut sim) =
            (Ring::new(40), SpawnCounter::default(), r::SimSlots::new(40));
        let mut time = 0.0f32;
        for k in 0..30 {
            let dt = 0.1;
            time += dt;
            let due = counter.due(
                &sim_desc.rate,
                f64::from(time - dt),
                f64::from(time),
                (-3.0e38, 3.0e38),
            );
            let e = gpu(&sim_desc).with_frame(ring.take(due), k == 0);
            let frame = r::Frame {
                transform: Mat4::from_translation(Vec3::Y),
                time,
                dt,
                slots: 40,
                emitter_index: 1,
                world: &hooks,
            };
            sim.step(&e, &frame);
        }
        for (state, motion) in sim.states.iter().zip(&sim.motion) {
            hash.floats(state);
            hash.floats(&motion[..4]);
        }
    }
    hash.0
}

#[test]
fn states_with_every_later_option_off_are_the_ones_first_shipped() {
    assert_eq!(
        pinned_states_hash(),
        13_834_374_822_109_014_256,
        "update the pin only on purpose"
    );
}

// ----- Gravity and the ground -----

/// The frames of one simulated emitter, as the table would drive it: the
/// slots after each frame.
fn run_sim(d: &EmitterDesc, world: &World, frames: u32, dt: f32) -> Vec<r::SimSlots> {
    let n = d.slots_in_use();
    let (mut ring, mut counter, mut sim) =
        (Ring::new(n), SpawnCounter::default(), r::SimSlots::new(n));
    let mut history = Vec::new();
    let mut time = 0.0f32;
    for k in 0..frames {
        time += dt;
        let due = counter.due(
            &d.rate,
            f64::from(time - dt),
            f64::from(time),
            (-3.0e38, 3.0e38),
        );
        let e = GpuEmitter::new(d, n).with_frame(ring.take(due), k == 0);
        let frame = r::Frame {
            transform: Mat4::IDENTITY,
            time,
            dt,
            slots: n,
            emitter_index: 0,
            world,
        };
        sim.step(&e, &frame);
        history.push(sim.clone());
    }
    history
}

/// One particle at the origin: a lone slot spawns every 3 s, and the first
/// particle is the one followed.
fn faller(hit: GroundHit) -> EmitterDesc {
    EmitterDesc {
        mode: Mode::Simulated,
        rate: Rate::Constant(1.0 / 3.0),
        lifetime: [100.0, 100.0],
        velocity: Vec3::new(2.0, 0.0, 0.0),
        acceleration: Vec3::new(0.0, -10.0, 0.0),
        ground: Some(0.5),
        ground_hit: hit,
        budget: 1,
        ..EmitterDesc::default()
    }
}

fn flat_ground(height: f32) -> impl Fn(Vec2) -> f32 {
    move |_| height
}

#[test]
fn the_closed_form_is_the_launch_the_drag_and_the_pull() {
    let mut d = desc(Shape::Point);
    d.acceleration = Vec3::new(0.5, -9.0, 0.25);
    d.velocity = Vec3::new(1.0, 6.0, 0.0);
    let e = gpu(&d);
    let w = World::calm();
    for drag in [0.0f32, 1.5] {
        d.drag = drag;
        let e = gpu(&d);
        for t in [3.3f32, 8.1, 40.0] {
            let frame = looping_frame(&w, t);
            for l in 0..d.slots_in_use() {
                let a = r::loop_age(&e, l, t);
                if a[0] < 0.0 {
                    continue;
                }
                let s = r::loop_state(&e, &frame, l);
                let key = r::loop_key(&e, l, a[2]);
                let p0 = r::transform(&frame.transform, r::spawn_point(&e, key), 1.0);
                let v0 = r::transform(&frame.transform, r::spawn_velocity(&e, key), 0.0);
                let age = a[0];
                let t2 = age * age;
                let want =
                    r::drag_move(p0, v0, Vec3::ZERO, drag, age) + d.acceleration * (0.5 * t2);
                for (k, got) in s[12..15].iter().enumerate() {
                    assert!(
                        (got - want[k]).abs() <= 1e-4 * (1.0 + want[k].abs()),
                        "drag {drag} t {t}: {got} vs {}",
                        want[k]
                    );
                }
            }
        }
    }
    let _ = e;
}

#[test]
fn simulated_steps_follow_the_closed_form_without_drag() {
    let mut d = faller(GroundHit::Keep);
    d.ground = None;
    d.velocity = Vec3::new(2.0, 5.0, 0.0);
    let history = run_sim(&d, &World::calm(), 100, 0.05);
    // The particle spawns at time ~1 (rate 1/s) at the origin; every state
    // after is p0 + v t + a t^2 / 2 at its age, whatever the step sizes.
    let mut checked = 0;
    for h in &history {
        let s = h.states[0];
        if s[20] > 0.2 {
            let t = s[20];
            let want = Vec3::new(2.0 * t, 5.0 * t - 5.0 * t * t, 0.0);
            assert!(
                (s[12] - want.x).abs() < 1e-4 && (s[13] - want.y).abs() < 1e-3,
                "{s:?} vs {want}"
            );
            checked += 1;
        }
    }
    assert!(checked > 3, "{checked}");
}

fn heights(history: &[r::SimSlots]) -> Vec<(f32, [f32; 8], f32)> {
    let first = history
        .iter()
        .find(|h| h.states[0][21] > 0.0)
        .map(|h| h.motion[0][3].to_bits());
    history
        .iter()
        .filter(|h| h.states[0][21] > 0.0 && Some(h.motion[0][3].to_bits()) == first)
        .map(|h| (h.states[0][13], h.motion[0], h.states[0][19]))
        .collect()
}

#[test]
fn a_settled_particle_rests_on_the_ground_without_jitter_and_skids_to_a_stop() {
    let mut d = faller(GroundHit::Settle {
        friction: 4.0,
        fade: None,
    });
    d.velocity = Vec3::new(2.0, 6.0, 0.0);
    // Thrown up from y = 0 above a ground at -1 (clearance 0.5, so it rests
    // at -0.5): it falls back onto the ground.
    let ground = flat_ground(-1.0);
    let world = World {
        wind: &|_, _| Vec3::ZERO,
        ground: &ground,
    };
    let history = run_sim(&d, &world, 160, 0.05);
    let seen = heights(&history);
    assert!(seen.iter().any(|(y, ..)| *y > 1.0), "it flew first");
    let mut landed_at = None;
    for (k, (y, m, _)) in seen.iter().enumerate() {
        assert!(*y >= -0.5, "never under the ground plus clearance: {y}");
        if m[7] >= 0.0 && landed_at.is_none() {
            landed_at = Some(k);
        }
        if landed_at.is_some_and(|l| k > l) {
            assert_eq!(
                *y, -0.5,
                "rests exactly on the ground, no bounce or sink (frame {k})"
            );
            assert!(
                m[1] + m[5] <= 0.0 && m[1] == 0.0 && m[5] == 0.0,
                "no vertical velocity kept: {m:?}"
            );
        }
    }
    let last = seen.last().unwrap().1;
    assert!(landed_at.is_some(), "it landed");
    assert!(
        last[0].abs() < 1e-2 && last[4].abs() < 1e-2,
        "friction stopped it: {last:?}"
    );
}

#[test]
fn keep_leaves_the_velocity_alone_and_kill_and_fade_end_the_particle() {
    let ground = flat_ground(-1.0);
    let world = World {
        wind: &|_, _| Vec3::ZERO,
        ground: &ground,
    };
    let run = |hit| {
        let mut d = faller(hit);
        d.velocity = Vec3::new(2.0, 6.0, 0.0);
        heights(&run_sim(&d, &world, 160, 0.05))
    };
    // Keep: the clearance holds the position but the fall goes on.
    let keep = run(GroundHit::Keep);
    let last = keep.last().unwrap();
    assert_eq!(last.0, -0.5);
    assert!(
        last.1[5] < -10.0,
        "still falling in its velocity: {:?}",
        last.1
    );
    assert!(last.1[7] < 0.0, "never marked as landed");
    // Kill: the one particle ends at its landing (about 0.7 s after launch).
    let kill = run(GroundHit::Kill);
    assert!(kill.len() < keep.len(), "{} vs {}", kill.len(), keep.len());
    assert!(kill.iter().all(|(y, ..)| *y > -0.5), "{kill:?}");
    // Fade: colour (alpha) falls linearly over the fade, then the particle ends.
    let fade = run(GroundHit::Settle {
        friction: 4.0,
        fade: Some(0.5),
    });
    let landed: Vec<_> = fade.iter().filter(|(_, m, _)| m[7] >= 0.0).collect();
    assert!(
        landed.len() >= 8 && landed.len() <= 11,
        "{} frames of fading at 20 per second",
        landed.len()
    );
    let alphas: Vec<f32> = landed.iter().map(|(_, _, a)| *a).collect();
    assert!(alphas.windows(2).all(|w| w[1] < w[0]), "{alphas:?}");
    assert!(
        alphas[0] > 0.9 && *alphas.last().unwrap() < 0.2,
        "{alphas:?}"
    );
}

#[test]
fn looping_particles_rest_on_the_ground_or_end_there() {
    let ground = |xz: Vec2| 0.25 * xz.x;
    let world = World {
        wind: &|_, _| Vec3::ZERO,
        ground: &ground,
    };
    for hit in [
        GroundHit::Keep,
        GroundHit::Settle {
            friction: 2.0,
            fade: Some(1.0),
        },
        GroundHit::Kill,
    ] {
        let mut d = desc(Shape::Disc { radius: 1.0 });
        d.velocity = Vec3::new(1.0, 4.0, 0.0);
        d.acceleration = Vec3::new(0.0, -9.0, 0.0);
        d.ground = Some(0.1);
        d.ground_hit = hit;
        let e = gpu(&d);
        let (mut shown, mut resting) = (0, 0);
        for t in [3.0f32, 9.7, 20.25] {
            let frame = looping_frame(&world, t);
            for l in 0..d.slots_in_use() {
                let s = r::loop_state(&e, &frame, l);
                if s[20] <= 0.0 {
                    continue;
                }
                shown += 1;
                let floor = 0.25 * s[12] + 0.1;
                assert!(s[13] >= floor, "{hit:?}: under the ground {s:?}");
                resting += usize::from(s[13] == floor);
                if hit == GroundHit::Kill {
                    assert!(s[13] > floor, "a killed particle shows: {s:?}");
                }
            }
        }
        assert!(shown > 10);
        assert_eq!(
            resting > 0,
            hit != GroundHit::Kill,
            "{hit:?}: {resting} resting of {shown}"
        );
    }
}

// ----- Spawning on the ground -----

#[test]
fn snapped_spawn_points_lie_on_the_ground_plus_the_offset() {
    let ground = |xz: Vec2| 0.25 * xz.x + 0.5 * xz.y;
    let world = World {
        wind: &|_, _| Vec3::ZERO,
        ground: &ground,
    };
    for shape in [
        Shape::Disc { radius: 3.0 },
        Shape::Box {
            half_extents: Vec3::new(2.0, 5.0, 1.0),
        },
        Shape::Line { length: 6.0 },
    ] {
        let mut d = desc(shape);
        // Standing still: a particle is where it was born.
        d.velocity = Vec3::ZERO;
        d.drag = 0.0;
        d.snap_to_ground = Some(0.3);
        d.validate().unwrap();
        let e = gpu(&d);
        let frame = looping_frame(&world, 9.0);
        let (mut spread_x, mut seen) = ((f32::MAX, f32::MIN), 0);
        for l in 0..d.slots_in_use() {
            let s = r::loop_state(&e, &frame, l);
            if s[20] <= 0.0 {
                continue;
            }
            seen += 1;
            assert_eq!(
                s[13],
                ground(Vec2::new(s[12], s[14])) + 0.3,
                "{shape:?}: {s:?}"
            );
            spread_x = (spread_x.0.min(s[12]), spread_x.1.max(s[12]));
        }
        assert!(seen > 10, "{shape:?}: {seen}");
        assert!(spread_x.1 - spread_x.0 > 0.5, "an area, not a point");
        // Off: the shape's own heights (the placement lifts everything by 2).
        d.snap_to_ground = None;
        let e = gpu(&d);
        let all: Vec<f32> = (0..d.slots_in_use())
            .map(|l| r::loop_state(&e, &frame, l))
            .filter(|s| s[20] > 0.0)
            .map(|s| s[13])
            .collect();
        assert!(all.iter().all(|y| (2.0 - 5.0..=2.0 + 5.0).contains(y)));
    }
}

#[test]
fn snapped_spawns_follow_the_ground_in_simulated_mode_and_skip_missing_ground() {
    let ground = |xz: Vec2| 0.25 * xz.x;
    let mut d = faller(GroundHit::Keep);
    d.shape = Shape::Line { length: 8.0 };
    d.velocity = Vec3::ZERO;
    d.acceleration = Vec3::ZERO;
    d.ground = None;
    d.snap_to_ground = Some(1.5);
    d.rate = Rate::Constant(20.0);
    d.budget = 16;
    d.lifetime = [5.0, 5.0];
    let sloped = World {
        wind: &|_, _| Vec3::ZERO,
        ground: &ground,
    };
    let history = run_sim(&d, &sloped, 20, 0.1);
    let last = history.last().unwrap();
    let live: Vec<_> = last.states.iter().filter(|s| s[21] > 0.0).collect();
    assert!(live.len() >= 10, "{}", live.len());
    for s in live {
        assert_eq!(s[13], ground(Vec2::new(s[12], s[14])) + 1.5, "{s:?}");
    }
    // No ground under the emitter: the shape's own height (0), untouched.
    let none = World::calm();
    let last = run_sim(&d, &none, 20, 0.1).pop().unwrap();
    assert!(
        last.states
            .iter()
            .filter(|s| s[21] > 0.0)
            .all(|s| s[13] == 0.0)
    );
}

#[test]
fn spawning_on_the_ground_is_checked() {
    let mut d = EmitterDesc {
        snap_to_ground: Some(f32::NAN),
        ..EmitterDesc::default()
    };
    assert!(d.validate().is_err());
    d.snap_to_ground = Some(0.0);
    assert!(d.validate().is_ok());
    // Killed on touching the ground at 0.2: a particle born at 0.1 or 0.2
    // above it would end as it is born.
    d.ground = Some(0.2);
    d.ground_hit = GroundHit::Kill;
    d.snap_to_ground = Some(0.2);
    assert!(d.validate().is_err());
    d.snap_to_ground = Some(0.5);
    assert!(d.validate().is_ok());
    d.ground_hit = GroundHit::default();
    d.snap_to_ground = Some(0.0);
    assert!(d.validate().is_ok(), "settling lifts it instead");
}
