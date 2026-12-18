//! Sound output on a browser page: short buffers queued a little ahead of
//! what is heard. A slow frame, which holds up the same thread, costs a gap;
//! the queue then starts again from now, so nothing mixed goes unheard.
//! Browsers hold sound back until the player clicks or types; the first
//! such gesture starts it.
use crate::mix::{Command, Extension, Mixer};
use anyhow::{Context, Result, anyhow};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};
use wasm_bindgen::{JsCast, JsValue, closure::Closure};

/// Frames in one queued buffer.
const FRAMES: u32 = 1024;
/// Seconds queued ahead: longer than most frames of a game, short enough
/// that a click sounds at once.
const LEAD: f64 = 0.07;
/// Seconds from now that the queue starts again after running dry.
const RESTART: f64 = 0.005;
/// Milliseconds between looks at the queue.
const POLL: i32 = 10;
/// What browsers accept as the player allowing sound.
const GESTURES: [&str; 5] = ["mousedown", "pointerup", "touchend", "click", "keydown"];

pub struct Page<X: Extension> {
    window: web_sys::Window,
    context: web_sys::AudioContext,
    mixer: Rc<RefCell<Mixer<X>>>,
    /// The player has clicked or typed, so sound may play.
    woken: Rc<Cell<bool>>,
    wake: Closure<dyn FnMut()>,
    timer: i32,
    _fill: Closure<dyn FnMut()>,
}

fn js(e: JsValue) -> anyhow::Error {
    anyhow!("{e:?}")
}

/// What has been queued, and the buffers' scratch space.
struct Queue<X: Extension> {
    context: web_sys::AudioContext,
    mixer: Rc<RefCell<Mixer<X>>>,
    /// The frame on the context's clock where the next buffer starts.
    next: f64,
    stereo: Vec<f32>,
    side: Vec<f32>,
}

impl<X: Extension> Queue<X> {
    fn fill(&mut self) -> Result<(), JsValue> {
        if self.context.state() != web_sys::AudioContextState::Running {
            return Ok(());
        }
        let rate = self.context.sample_rate();
        let now = self.context.current_time() * f64::from(rate);
        if self.next < now {
            self.next = (now + RESTART * f64::from(rate)).ceil();
        }
        while self.next < now + LEAD * f64::from(rate) {
            let buffer = self.context.create_buffer(2, FRAMES, rate)?;
            self.mixer.borrow_mut().render(&mut self.stereo);
            for channel in 0..2 {
                for (out, pair) in self.side.iter_mut().zip(self.stereo.as_chunks::<2>().0) {
                    *out = pair[channel];
                }
                buffer.copy_to_channel(&self.side, channel as i32)?;
            }
            let source = self.context.create_buffer_source()?;
            source.set_buffer(Some(&buffer));
            source.connect_with_audio_node(&self.context.destination())?;
            source.start_with_when(self.next / f64::from(rate))?;
            self.next += f64::from(FRAMES);
        }
        Ok(())
    }
}

impl<X: Extension> Page<X> {
    /// Opens a Web Audio context and mixes with the mixer `make` builds for
    /// its sample rate.
    pub fn open(make: impl FnOnce(f32) -> Mixer<X>) -> Result<Self> {
        let window = web_sys::window().context("No browser window")?;
        let context = web_sys::AudioContext::new().map_err(js)?;
        let mixer = Rc::new(RefCell::new(make(context.sample_rate())));
        let mut queue = Queue {
            context: context.clone(),
            mixer: mixer.clone(),
            next: 0.0,
            stereo: vec![0.0; FRAMES as usize * 2],
            side: vec![0.0; FRAMES as usize],
        };
        let fill = Closure::new(move || {
            let _ = queue.fill();
        });
        let timer = window
            .set_interval_with_callback_and_timeout_and_arguments_0(
                fill.as_ref().unchecked_ref(),
                POLL,
            )
            .map_err(js)?;

        // Browsers hold sound back until the player does something, and some
        // stop it again later, as for a phone call; each gesture starts it.
        let woken = Rc::new(Cell::new(false));
        let (waking, seen) = (context.clone(), woken.clone());
        let wake = Closure::new(move || {
            seen.set(true);
            if waking.state() != web_sys::AudioContextState::Running {
                let _ = waking.resume();
            }
        });
        for gesture in GESTURES {
            window
                .add_event_listener_with_callback_and_bool(
                    gesture,
                    wake.as_ref().unchecked_ref(),
                    true,
                )
                .map_err(js)?;
        }
        Ok(Self {
            window,
            context,
            mixer,
            woken,
            wake,
            timer,
            _fill: fill,
        })
    }
    /// Whether a sound started now would be heard now: false until the
    /// player's first click or keypress.
    pub fn ready(&self) -> bool {
        self.woken.get() || self.context.state() == web_sys::AudioContextState::Running
    }
    pub fn apply(&self, command: Command<X::Message>) {
        // Nothing plays yet: kept, these would all sound together at the first click.
        if !self.ready() && matches!(command, Command::Play(_)) {
            return;
        }
        self.mixer.borrow_mut().apply(command);
    }
    pub fn mixer(&self) -> std::cell::RefMut<'_, Mixer<X>> {
        self.mixer.borrow_mut()
    }
    /// The Web Audio context, to inspect from the page.
    pub fn context(&self) -> &web_sys::AudioContext {
        &self.context
    }
    /// "suspended" until the first gesture, then "running".
    pub fn state(&self) -> &'static str {
        match self.context.state() {
            web_sys::AudioContextState::Running => "running",
            web_sys::AudioContextState::Suspended => "suspended",
            web_sys::AudioContextState::Closed => "closed",
            _ => "unknown",
        }
    }
}

impl<X: Extension> Drop for Page<X> {
    fn drop(&mut self) {
        self.window.clear_interval_with_handle(self.timer);
        for gesture in GESTURES {
            let _ = self.window.remove_event_listener_with_callback_and_bool(
                gesture,
                self.wake.as_ref().unchecked_ref(),
                true,
            );
        }
        let _ = self.context.close();
    }
}
