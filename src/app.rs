//! The window: set-up panel, 3D view, read-outs and plots.

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use bytemuck::Zeroable;
use eframe::egui::{self, Color32, RichText, Slider, Ui};
use eframe::egui_wgpu;
use projectile_cfd::config::*;
use projectile_cfd::import::{Import, Solid};
use projectile_cfd::render::{Camera, Draw, Renderer, ViewUniform};
use projectile_cfd::sim::{Ctrl, Heard, Sim, Trace};
use projectile_cfd::sound::decibels;
use projectile_cfd::units::{Quantity, Units};

const FIELDS: [&str; 7] =
    ["Heat + shock waves", "Temperature", "Pressure", "Gas speed", "Shock waves (schlieren)", "Hot-gas concentration", "Gas flowing back"];

pub struct Options {
    pub scenario: Scenario,
    pub shot: Option<PathBuf>,
    pub shot_time: f32,
    pub field: usize,
    /// Position in `MODELS`.
    pub model: usize,
    pub hide_projectile: bool,
    pub compare: bool,
    pub sound_room: bool,
    pub on_muzzle: bool,
    pub side: bool,
    pub quality: Option<Quality>,
    pub slice: bool,
    pub object: Option<PathBuf>,
    pub projectile: Option<PathBuf>,
    pub library: Option<usize>,
    /// Which of the round's barrels, counted from the shortest.
    pub barrel: Option<usize>,
    pub units: Option<Units>,
    pub review: Option<f32>,
    /// Mouse drags (from x, y to x, y) to replay before the picture, for testing.
    pub drags: Vec<[f32; 4]>,
}

/// Bullet drag is within about 5% of its fine-grid value from here up, and 25% or more
/// too low below 6 cells (measured with the M80 and M855 at Mach 2.5 to 2.8).
const MIN_CELLS: f32 = 8.0;

/// Cells across a channel for the flow through it to be about right.
const GAP_CELLS: f32 = 3.0;

const STEEL: &str = "Set for solid steel when the file was opened. Change it to suit your part.";

/// What an opened file is used for.
#[derive(Clone, Copy, PartialEq)]
enum Target {
    Projectile,
    Object,
}

/// `None` means the file dialog was cancelled.
type Loaded = Option<Result<Solid, String>>;

impl Default for Options {
    fn default() -> Self {
        Self { scenario: Scenario::Muzzle, shot: None, shot_time: 5e-5, field: 0, model: 0, hide_projectile: false, compare: false, sound_room: false, on_muzzle: false, side: false, quality: None, slice: false, object: None, projectile: None, library: None, barrel: None, units: None, review: None, drags: Vec::new() }
    }
}

#[derive(Clone, Copy)]
struct Sample {
    t: f32,
    speed: f32,
    drag: f32,
    push: f32,
    object_speed: f32,
    max_t: f32,
    probe_t: f32,
    probe_p: f32,
    hits: u32,
}

/// Looking back at a recorded moment instead of the live simulation.
struct Review {
    t: f32,
    playing: bool,
    /// Moment on display.
    shown: usize,
}

/// Seconds a whole run takes to play back at normal speed.
const PLAY_SECONDS: f32 = 8.0;

/// How the barrel and the imported object are drawn, and how much of the gas.
#[derive(Clone, Copy, PartialEq)]
enum Model {
    Cutaway,
    Whole,
    XRay,
    Hidden,
    /// Solid, painted with the pressure on it, without the gas in front.
    Pressure,
    /// See-through, coloured by pressure or by gas flowing back.
    BackPressure,
}

const MODELS: [(Model, &str, &str); 6] = [
    (Model::Cutaway, "Cutaway", "The near half of the barrel, part and gas is removed."),
    (Model::Whole, "Whole", "Everything solid, with all of the gas around it."),
    (Model::XRay, "X-ray", "See through the barrel and part to the gas inside them."),
    (Model::Hidden, "Blast only", "The barrel and part are not drawn, but the gas still flows around them."),
    (Model::Pressure, "Pressure on part", "The part and projectile coloured by the gas pressure on them, with the gas left out."),
    (Model::BackPressure, "Back pressure", "See through to the pressure held in the part and barrel, or to the gas flowing back towards the shooter."),
];

struct Look {
    model: Model,
    hide_projectile: bool,
    /// Show gas flowing back instead of pressure in the back pressure view.
    back_flow: bool,
    field: usize,
    opacity: f32,
    volume: bool,
    surface: bool,
    slices: [bool; 3],
    slice_at: [f32; 3],
    t_max: f32,
    t_min: f32,
    p_max: f32,
    v_max: f32,
    gain: f32,
    steps: u32,
    probe: bool,
}

impl Look {
    /// The field used for colours.
    fn shown_field(&self) -> usize {
        match self.model {
            Model::Pressure => 2,
            Model::BackPressure if self.back_flow => 6,
            Model::BackPressure => 2,
            _ => self.field,
        }
    }
}

pub struct App {
    sim: Sim,
    cfg: Config,
    units: Units,
    scenario: Scenario,
    look: Look,
    cam: Camera,
    probe: [f32; 3],
    running: bool,
    auto_steps: bool,
    steps: f32,
    ctrl: Ctrl,
    history: Vec<Sample>,
    last_frame: Instant,
    frame_ms: f32,
    rate: f32, // simulated seconds per real second
    last_time: f32,
    message: String,
    loading: Option<(Target, Receiver<Loaded>)>,
    import_note: Option<(Target, String)>,
    options: Options,
    want_shot: Option<PathBuf>,
    review: Option<Review>,
    play_speed: f32,
    /// Graphics memory for the timeline, GB.
    record_gb: f32,
    /// Wait at t = 0 while a set-up control is being dragged.
    hold: bool,
    settle: u32,
    reached: bool,
    drag_frame: usize,
    /// Run the same case without the part alongside.
    compare: bool,
    bare: Option<Sim>,
    heard: Hearing,
    wave_mic: usize,
}

/// Microphone results, worked out again only when there is more to go on.
#[derive(Default)]
struct Hearing {
    /// Steps known of the run and of the bare barrel.
    seen: [usize; 2],
    mics: [[Option<Heard>; 2]; MICS],
}

/// Bigger grids do not get a comparison unless asked: it doubles the work and the memory.
const COMPARE_CELLS: u64 = 6_000_000;

fn look_for(cfg: &Config) -> Look {
    let hot = cfg.charge != Charge::None || cfg.jet;
    // Stagnation temperature of the incoming air sets the scale when nothing burns.
    let mach = cfg.speed / cfg.sound_speed();
    let stag = cfg.amb_k() * (1.0 + 0.2 * mach * mach);
    let round = |v: f32, s: f32| (v / s).ceil() * s;
    Look {
        model: Model::Cutaway,
        hide_projectile: false,
        back_flow: false,
        field: 0,
        opacity: 1.0,
        volume: true,
        surface: false,
        slices: [false; 3],
        slice_at: [0.5; 3],
        t_max: if hot { round(cfg.gas_k, 100.0) } else { round(stag, 50.0).max(400.0) },
        t_min: 150.0,
        p_max: if cfg.has_barrel() { 100.0 } else { 8.0 },
        v_max: if hot { round(cfg.speed.max(1000.0) * 1.5, 100.0) } else { round(cfg.speed.max(100.0), 50.0) },
        gain: 8.0,
        steps: 220,
        probe: false,
    }
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, options: Options) -> Result<Self, String> {
        let rs = cc.wgpu_render_state.as_ref().ok_or("This program needs a GPU with DirectX 12 or Vulkan.")?;
        cc.egui_ctx.set_theme(egui::Theme::Dark);
        cc.egui_ctx.all_styles_mut(|s| {
            s.spacing.item_spacing = egui::vec2(8.0, 6.0);
            s.spacing.slider_width = 120.0;
        });
        let cfg = Config::preset(options.scenario);
        let mut sim = Sim::new(&rs.device, &rs.queue, &cfg);
        sim.record.set_budget(1_000_000_000);
        sim.reset(&cfg, [0.75, 0.5, 0.5]);
        let renderer = Renderer::new(&rs.device, rs.target_format, &sim);
        rs.renderer.write().callback_resources.insert(renderer);
        let mut look = look_for(&cfg);
        look.field = options.field.min(FIELDS.len() - 1);
        look.model = MODELS[options.model.min(MODELS.len() - 1)].0;
        look.hide_projectile = options.hide_projectile;
        if options.slice {
            (look.slices, look.volume) = ([false, false, true], false);
        }
        Ok(Self {
            sim,
            look,
            units: options.units.unwrap_or_else(saved_units),
            scenario: options.scenario,
            cam: if options.side { Camera::SIDE } else { Camera::PERSPECTIVE },
            probe: [0.75, 0.5, 0.5],
            running: true,
            auto_steps: true,
            steps: 4.0,
            ctrl: Ctrl::zeroed(),
            history: Vec::new(),
            last_frame: Instant::now(),
            frame_ms: 16.0,
            rate: 0.0,
            last_time: 0.0,
            message: String::new(),
            loading: None,
            import_note: None,
            want_shot: None,
            review: None,
            play_speed: 1.0,
            record_gb: 1.0,
            hold: false,
            settle: 0,
            reached: false,
            drag_frame: 0,
            compare: options.compare,
            bare: None,
            heard: Hearing::default(),
            wave_mic: 1,
            cfg,
            options,
        })
    }

    fn restart(&mut self, frame: &eframe::Frame) {
        let cells = self.sim.cell_count();
        let resized = self.sim.reset(&self.cfg, self.probe);
        if self.sim.cfg.quality != self.cfg.quality {
            self.cfg.quality = self.sim.cfg.quality;
            self.message = format!("Not enough graphics memory for that grid. Using {}.", self.cfg.quality.name());
        }
        if self.sim.cell_count() > cells && self.auto_steps {
            self.steps = 1.0; // find the right pace again from the slow end
        }
        if let (true, Some(rs)) = (resized, frame.wgpu_render_state()) {
            if let Some(r) = rs.renderer.write().callback_resources.get_mut::<Renderer>() {
                r.rebind(&rs.device, &self.sim);
            }
        }
        self.review = None;
        self.bare = None;
        self.heard = Hearing::default();
        self.history.clear();
        self.ctrl = Ctrl::zeroed();
        self.last_time = 0.0;
        self.rate = 0.0;
    }

    fn load(&mut self, s: Scenario, frame: &eframe::Frame) {
        self.scenario = s;
        let old = self.cfg.clone();
        self.cfg = Config {
            quality: old.quality,
            body: old.body,
            object: old.object,
            obj_free: old.obj_free,
            obj_mass_g: old.obj_mass_g,
            collide: old.collide,
            bounce: old.bounce,
            mics: old.mics,
            ..Config::preset(s)
        };
        if self.cfg.object.is_some() {
            self.cfg.obj_scale = old.obj_scale;
            self.cfg.fit_workspace(true);
        }
        self.look = Look { field: self.look.field, model: self.look.model, hide_projectile: self.look.hide_projectile, back_flow: self.look.back_flow, ..look_for(&self.cfg) };
        self.running = true;
        self.restart(frame);
    }

    /// Ask for a file (unless one is given) and read it in the background.
    fn open(&mut self, target: Target, path: Option<PathBuf>, ctx: &egui::Context) {
        let (tx, rx) = channel();
        let ctx = ctx.clone();
        self.import_note = None;
        self.loading = Some((target, rx));
        std::thread::spawn(move || {
            let path = path.or_else(|| {
                rfd::FileDialog::new().add_filter("3D shapes (STL, STEP)", &["stl", "step", "stp"]).pick_file()
            });
            let _ = tx.send(path.map(|p| Solid::load(&p)));
            ctx.request_repaint();
        });
    }

    fn finish_loading(&mut self, frame: &eframe::Frame) {
        let Some((target, rx)) = &self.loading else { return };
        let target = *target;
        let result = match rx.try_recv() {
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Some(Err("The file could not be read.".into())),
            Ok(r) => r,
        };
        self.loading = None;
        match result {
            None => {}
            Some(Err(e)) => self.import_note = Some((target, e)),
            Some(Ok(solid)) => {
                let warning = solid.warning.clone();
                let import = Import::new(Arc::new(solid));
                if target == Target::Projectile {
                    self.cfg.set_body(import);
                    self.cfg.fit_workspace(true);
                } else {
                    self.cfg.object = Some(import);
                    self.cfg.obj_scale = 1.0;
                    self.cfg.orient_object();
                    if !self.cfg.has_barrel() || !self.cfg.socket(false).1 {
                        self.cfg.fit_workspace(true);
                    }
                    self.cfg.obj_mass_g = self.cfg.object_steel_grams().max(0.01);
                }
                if std::mem::take(&mut self.options.on_muzzle) {
                    self.cfg.fit_onto_muzzle();
                }
                if let Some(w) = warning {
                    self.import_note = Some((target, w));
                }
                self.restart(frame);
            }
        }
    }

    /// File button, progress and messages, shared by both kinds of import.
    fn import_row(&mut self, ui: &mut Ui, target: Target) {
        let loaded = if target == Target::Projectile { &self.cfg.body } else { &self.cfg.object };
        let label = if loaded.is_some() { "Open another file…" } else { "Open STL or STEP file…" };
        if let Some(i) = loaded {
            ui.label(format!("{} ({} triangles)", i.solid.name, i.solid.triangles));
        }
        let busy = self.loading.is_some();
        ui.horizontal(|ui| {
            if ui.add_enabled(!busy, egui::Button::new(label)).clicked() {
                self.open(target, None, ui.ctx());
            }
            if matches!(self.loading, Some((t, _)) if t == target) {
                ui.spinner();
            } else if target == Target::Object && self.cfg.object.is_some() && ui.button("Remove").clicked() {
                self.cfg.object = None;
                self.import_note = None;
            }
        });
        if let Some((_, n)) = self.import_note.as_ref().filter(|n| n.0 == target) {
            ui.label(RichText::new(n).color(Color32::from_rgb(240, 190, 90)));
        }
    }

    fn object_panel(&mut self, ui: &mut Ui) {
        self.import_row(ui, Target::Object);
        if self.cfg.object.is_none() {
            ui.label(RichText::new("Gas flows around it and the projectile can hit it. You can also drop a file on the window.").weak());
            return;
        }
        let u = self.units;
        let c = &mut self.cfg;
        // The part's own dimensions, which do not depend on how it is turned.
        if let Some(o) = &c.object {
            ui.label(RichText::new(dims(u, o.solid.size.map(|s| s * c.obj_scale * 1e-3))).monospace());
        }
        if let Some(cells) = c.cells_in_gap(c.quality) {
            let width = c.object.as_ref().and_then(|o| o.solid.narrowest).unwrap_or(0.0) * c.obj_scale;
            let width = u.text_to(Quantity::Length, width, if u == Units::Metric { 2 } else { 3 });
            let text = format!("Narrowest gaps about {width}: {cells:.1} cells across");
            let info = "The narrowest channels, slots or holes found in the part. Below 1 cell they may be closed. Below 3 the flow through them is rough.";
            if cells >= GAP_CELLS {
                ui.label(RichText::new(text).weak()).on_hover_text(info);
            } else {
                let effect = if cells < 1.2 { "They may be blocked." } else { "Flow through them is rough." };
                let better = Quality::ALL.into_iter().find(|q| c.cells_in_gap(*q).is_some_and(|n| n >= GAP_CELLS));
                let advice = match better {
                    Some(q) => format!("Grid \"{}\" would give {:.1}.", q.name(), c.cells_in_gap(q).unwrap_or(0.0)),
                    None => {
                        let q = Quality::Maximum;
                        format!("Grid \"{}\" gives the most, {:.1}. A shorter piece of the part would allow more.", q.name(), c.cells_in_gap(q).unwrap_or(0.0))
                    }
                };
                ui.label(RichText::new(format!("{text}. {effect} {advice}")).color(Color32::from_rgb(240, 190, 90))).on_hover_text(info);
            }
        }
        let near_face = c.object_box()[0][0];
        if scale_row(ui, "object units", &mut c.obj_scale) {
            c.obj_mass_g = c.object_steel_grams().max(0.01);
            // Grow away from the projectile, not into it.
            c.obj_mm[0] += (near_face - c.object_box()[0][0]) * 1e3;
        }
        if c.has_barrel() {
            if ui.button("Fit onto muzzle").on_hover_text("Puts the rear of the part over the end of the barrel, in line with the bore, as far as the thread goes in, so that no gas escapes between them. Use it for suppressors and other parts that screw on.").clicked() {
                c.fit_onto_muzzle();
            }
            if let Some(t) = c.thread {
                let ((deep, rear), (_, front)) = (c.socket(false), c.socket(true));
                let text = if rear {
                    format!("Rear opening fits {}, {} deep.", t.name, u.text(Quantity::Length, deep))
                } else if front {
                    format!("The opening for {} is at the front: press Flip.", t.name)
                } else {
                    format!("No opening for {} found on the centre line.", t.name)
                };
                ui.label(RichText::new(text).weak()).on_hover_text("Looks for a round hole about the size of the barrel's thread in the middle of each end of the part.");
            }
        }
        // Sliders stop where the part would leave the workspace, so moving it never resizes anything.
        let (room, at, [lo, hi]) = (c.size(), c.object_centre(), c.object_box());
        for (i, n) in ["X  ahead", "Y  up", "Z  across"].into_iter().enumerate() {
            let mm = &mut c.obj_mm[i];
            let origin = at[i] * 1e3 - *mm;
            let least = (at[i] - lo[i]) * 1e3 - origin;
            let most = (room[i] - (hi[i] - at[i])) * 1e3 - origin;
            let mut slider = slider(u, Quantity::Length, mm, least.min(most)..=most.max(least));
            if u == Units::Metric {
                slider = slider.max_decimals(1); // this rounds the value itself
            }
            ui.add(slider.clamping(egui::SliderClamping::Never).text(RichText::new(n).color(AXIS_COLOURS[i])))
                .on_hover_text("Measured from the projectile's starting point. Type a larger number to extend the workspace.");
        }
        if let Some(o) = &mut c.object {
            turn_row(ui, o);
        }
        ui.checkbox(&mut c.obj_free, "Free to be pushed lengthwise");
        if c.obj_free {
            ui.add(slider(u, Quantity::HeavyMass, &mut c.obj_mass_g, 1.0..=100_000.0).logarithmic(true).clamping(egui::SliderClamping::Edits).text("Mass")).on_hover_text(STEEL);
        }
        ui.checkbox(&mut c.collide, "Projectile can hit it");
        if c.collide {
            ui.add(Slider::new(&mut c.bounce, 0.0..=1.0).text("Bounce"))
                .on_hover_text("0: they stay in contact. 1: perfect bounce. Both are treated as rigid: nothing bends, breaks or is pierced.");
            if c.object_near_start() && !c.has_barrel() {
                ui.label(RichText::new("It may already be touching the projectile at the start.").color(Color32::from_rgb(240, 190, 90)));
            }
        }
    }

    /// Go to a recorded moment. Pauses the simulation, which stays where it is.
    fn review_at(&mut self, t: f32, playing: bool) {
        let nearest = |m: &(usize, f32)| (m.1 - t).abs();
        let times = self.sim.record.moments.iter().enumerate().filter_map(|(i, m)| Some((i, m.ctrl?.time)));
        let Some((shown, _)) = times.min_by(|a, b| nearest(a).total_cmp(&nearest(b))) else { return };
        self.running = false;
        if self.review.as_ref().is_none_or(|r| r.shown != shown) {
            self.sim.show_recorded(shown);
        }
        self.review = Some(Review { t, playing, shown });
    }

    /// Move by whole recorded moments.
    fn review_step(&mut self, by: isize) {
        let last = self.sim.record.moments.len() as isize - 1;
        let from = self.review.as_ref().map_or(last, |r| r.shown as isize);
        let i = (from + by).clamp(0, last.max(0)) as usize;
        if let Some(c) = self.sim.record.moments.get(i).and_then(|m| m.ctrl) {
            self.review_at(c.time, false);
        }
    }

    fn review_play(&mut self) {
        let end = self.recorded_end();
        // From the end, or from the live view, start over.
        let t = self.review.as_ref().map_or(0.0, |r| r.t);
        self.review_at(if t >= 0.999 * end { 0.0 } else { t }, true);
    }

    fn recorded_end(&self) -> f32 {
        self.sim.record.moments.iter().rev().find_map(|m| m.ctrl).map_or(0.0, |c| c.time)
    }

    fn go_live(&mut self) {
        if self.review.take().is_some() {
            self.sim.show_live();
        }
    }

    fn toggle_run(&mut self) {
        match &mut self.review {
            Some(r) if r.playing => r.playing = false,
            Some(_) => self.review_play(),
            None => self.running = !self.running,
        }
    }

    /// Read-outs for what is on display.
    fn shown_ctrl(&self) -> Ctrl {
        self.review.as_ref().and_then(|r| self.sim.record.moments.get(r.shown)?.ctrl).unwrap_or(self.ctrl)
    }

    fn advance(&mut self, pointer_down: bool) {
        let ms = self.last_frame.elapsed().as_secs_f32() * 1e3;
        self.last_frame = Instant::now();
        self.frame_ms += 0.1 * (ms.min(500.0) - self.frame_ms);
        self.hold &= pointer_down;
        if let Some(t) = self.review.as_ref().filter(|r| r.playing).map(|r| r.t) {
            let end = self.recorded_end();
            let t = t + ms.min(200.0) * 1e-3 * self.play_speed * end / PLAY_SECONDS;
            self.review_at(t.min(end), t < end);
        }
        if self.running && !self.hold {
            if self.auto_steps {
                // Do as much work per frame as keeps the window responsive (~25 fps).
                let k = if ms > 45.0 { 0.85 } else if ms < 36.0 { 1.04 } else { 1.0 };
                self.steps = (self.steps * k).clamp(1.0, 60.0);
            }
            self.sim.step(self.steps.round() as u32);
        }
        self.advance_bare();
        if let Some(c) = self.sim.poll_ctrl() {
            let dt = c.time - self.last_time;
            if dt > 0.0 {
                let r = dt / (self.frame_ms * 1e-3).max(1e-3);
                self.rate = if self.rate == 0.0 { r } else { self.rate + 0.05 * (r - self.rate) };
                self.last_time = c.time;
                self.history.push(Sample {
                    t: c.time,
                    speed: c.vx,
                    drag: c.drag,
                    push: c.push[0],
                    object_speed: c.obj_v,
                    max_t: c.max_t(),
                    probe_t: c.probe_t,
                    probe_p: c.probe_p,
                    hits: c.hits,
                });
                if self.history.len() > 6000 {
                    let mut i = 0;
                    self.history.retain(|_| { i += 1; i % 2 == 0 }); // thin out, keep the whole run
                }
            }
            self.ctrl = c;
            if !c.time.is_finite() {
                self.running = false;
                self.message = "The simulation became unstable. Lower the time-step factor and restart.".into();
            }
        }
    }

    fn can_compare(&self) -> bool {
        self.cfg.has_barrel() && self.cfg.object.is_some()
    }

    /// Keep the bare barrel level with the run.
    fn advance_bare(&mut self) {
        if !self.compare || !self.can_compare() || self.hold {
            return;
        }
        if self.bare.is_none() {
            self.bare = self.sim.twin(&self.sim.cfg.bare());
            if self.bare.is_none() {
                self.compare = false;
                self.message = "Not enough graphics memory to run the bare barrel as well. Use a lower grid.".into();
            }
        }
        let Some(bare) = &mut self.bare else { return };
        bare.poll_ctrl();
        if bare.trace.last().map_or(0.0, |t| t.time) < self.ctrl.time {
            bare.step((1.2 * self.steps).ceil() as u32);
        }
    }

    /// The bare barrel still has some way to go.
    fn bare_behind(&self) -> bool {
        let time = |s: &Sim| s.trace.last().map_or(0.0, |t| t.time);
        self.compare && self.can_compare() && self.bare.as_ref().is_none_or(|b| time(b) < self.ctrl.time)
    }

    fn listen(&mut self) {
        let seen = [self.sim.trace.len(), self.bare.as_ref().map_or(0, |b| b.trace.len())];
        let grown = |a: usize, b: usize| a != b && (a > b + b / 50 || !self.running);
        if (0..2).any(|i| grown(seen[i], self.heard.seen[i])) {
            self.heard.seen = seen;
            self.heard.mics = std::array::from_fn(|m| [self.sim.hear(m), self.bare.as_ref().and_then(|b| b.hear(m))]);
        }
    }

    fn mic_name(&self, m: usize) -> String {
        let [x, y, z] = self.cfg.mics[m].unwrap_or_default();
        if m == 0 && x < 0.0 {
            return "Shooter's ear".into();
        }
        let far = self.units.text_to(Quantity::Distance, (x * x + y * y + z * z).sqrt() * 1e-3, 1);
        format!("Mic {}, {far}", m + 1)
    }

    fn mic_panel(&mut self, ui: &mut Ui) {
        let u = self.units;
        let c = &mut self.cfg;
        ui.label(RichText::new("Positions from the muzzle. Y is up; Z is to the right when looking ahead, so left is negative.").weak());
        egui::Grid::new("mics").num_columns(4).spacing([6.0, 4.0]).show(ui, |ui| {
            for (m, mic) in c.mics.iter_mut().enumerate() {
                let mut on = mic.is_some();
                let label = if m == 0 { "Ear".into() } else { format!("Mic {}", m + 1) };
                if ui.checkbox(&mut on, label).changed() {
                    *mic = on.then_some([[-760.0, 60.0, 0.0], [0.0, 0.0, -1000.0], [0.0, 0.0, -5000.0], [1000.0, 0.0, -1000.0]][m]);
                }
                if let Some(at) = mic {
                    for (a, n) in ["X", "Y", "Z"].iter().enumerate() {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 3.0;
                            ui.label(RichText::new(*n).color(AXIS_COLOURS[a]));
                            let mut metres = at[a] * 1e-3;
                            if ui.add(distance_box(u, &mut metres)).changed() {
                                at[a] = metres * 1e3;
                            }
                        });
                    }
                }
                ui.end_row();
            }
        });
        ui.checkbox(&mut c.sound_room, "Wide workspace for sound")
            .on_hover_text("The blast has to be picked up well clear of the muzzle for decibels to be about right. This needs a larger workspace, so its cells are bigger: turn it off to study the flow in the part.");
    }

    /// Read-outs and plots of barrel pressure and sound.
    fn pressure_panel(&mut self, ui: &mut Ui) {
        self.listen();
        let u = self.units;
        let mark = self.review.as_ref().map(|_| self.shown_ctrl().time);
        ui.separator();
        ui.heading("Back pressure");
        if self.can_compare() {
            ui.checkbox(&mut self.compare, "Compare with a bare barrel")
                .on_hover_text("Runs the same shot without the part alongside. Takes about twice the time and memory.");
            if !self.compare {
                self.bare = None;
            }
        } else {
            ui.label(RichText::new("Add a part to compare it with a bare barrel.").weak());
        }
        let now = mark.unwrap_or(f32::MAX);
        let at = |s: &Sim, f: fn(&Trace) -> f32, t: f32| {
            let i = s.trace.partition_point(|v| v.time <= t);
            i.checked_sub(1).map(|i| f(&s.trace[i])).filter(|p| *p >= 0.0)
        };
        let end = self.sim.trace.last().map_or(0.0, |t| t.time).min(now);
        let places: [(&str, &str, fn(&Trace) -> f32); 2] = [
            ("At the breech", "Pressure at the closed end of the barrel. While the gas leaves the muzzle at the speed of sound, nothing in front of it can hold it up, so the part makes no difference here until the barrel has largely emptied.", |t| t.breech),
            ("Around the muzzle", "Pressure beside the jet, just in front of the muzzle: what the part holds for the barrel to empty into. This is where back pressure builds up first.", |t| t.muzzle),
        ];
        for (name, info, f) in places {
            let Some(p) = at(&self.sim, f, end) else { continue };
            let bare = self.bare.as_ref().filter(|b| b.trace.last().is_some_and(|t| t.time >= 0.98 * end)).and_then(|b| at(b, f, end));
            let mut text = format!("{name}: {}", pressure(u, p));
            if let Some(b) = bare {
                text += &format!("\n  bare {}, so {}{}", pressure(u, b), if p >= b { "+" } else { "-" }, pressure(u, (p - b).abs()));
            }
            ui.label(RichText::new(text).monospace()).on_hover_text(info);
            let kpa = |s: &Sim| s.pressures(f).into_iter().map(|[t, p]| [t, u.shown(Quantity::AirPressure, p * 1e-3)]).collect::<Vec<_>>();
            let mut lines = vec![(kpa(&self.sim), BLUE)];
            lines.extend(self.bare.as_ref().map(|b| (kpa(b), ORANGE)));
            curves(ui, &format!("{name} ({})", u.unit(Quantity::AirPressure).name), &lines, mark);
        }

        ui.separator();
        ui.heading("Sound at a distance");
        if (0..MICS).all(|m| self.sim.cfg.pickup(m).is_none()) {
            ui.label(RichText::new("No microphones. Turn them on in the set-up panel.").weak());
            return;
        }
        let amber = Color32::from_rgb(240, 190, 90);
        for m in (0..MICS).filter(|m| self.sim.cfg.pickup(*m).is_some()) {
            let [with, bare] = &self.heard.mics[m];
            let name = self.mic_name(m);
            let Some(h) = with else {
                ui.label(RichText::new(format!("{name}: nothing yet")).weak());
                continue;
            };
            let level = decibels(h.pulse.peak);
            let mut text = format!("{name}: {level:.0} dB, {}", pressure(u, h.pulse.peak));
            if let Some(b) = bare {
                let d = decibels(b.pulse.peak);
                let less = d.round() - level.round();
                text += &match less {
                    0.0 => format!("\n  bare {d:.0} dB, about the same"),
                    _ => format!("\n  bare {d:.0} dB, so {:.0} dB {}", less.abs(), if less > 0.0 { "quieter" } else { "louder" }),
                };
            }
            ui.label(RichText::new(text).monospace());
            let mut warn = Vec::new();
            if h.too_close {
                warn.push("picked up too close to the muzzle, reads low: turn on \"Wide workspace for sound\"");
            }
            if !h.here.complete {
                warn.push("still building up, keep running");
            }
            if h.in_gas {
                warn.push("in the path of the burnt gas, not reliable");
            }
            if !warn.is_empty() {
                ui.label(RichText::new(warn.join("; ")).small().color(amber));
            }
        }
        ui.label(RichText::new("Peak levels, estimated for open air without ground, walls or bullet crack.").weak().small())
            .on_hover_text("The blast is recorded inside the workspace and carried outwards by the way shock waves spread and weaken. For bare 5.56 and 7.62 NATO barrels this comes within about 4 dB of published levels one metre to the side. How a part changes the level has not been checked against measurements, so use it to compare designs. Behind the shooter it is rougher still.");
        ui.horizontal(|ui| {
            ui.label("Wave at");
            egui::ComboBox::from_id_salt("wave").selected_text(self.mic_name(self.wave_mic)).show_ui(ui, |ui| {
                for m in (0..MICS).filter(|m| self.sim.cfg.pickup(*m).is_some()) {
                    let name = self.mic_name(m);
                    ui.selectable_value(&mut self.wave_mic, m, name);
                }
            });
        });
        let m = self.wave_mic;
        let ambient = self.sim.cfg.amb_kpa * 1e3;
        // The recorded wave, stretched and weakened like its strongest pulse.
        let wave = |s: &Sim, h: &Heard| {
            let (k, stretch) = (h.pulse.peak / h.here.peak, h.pulse.duration / h.here.duration.max(1e-9));
            s.pressures(|t| t.mics[m]).into_iter()
                .map(|[t, p]| [h.pulse.arrival + (t - h.here.arrival) * stretch, u.shown(Quantity::AirPressure, (p - ambient) * k * 1e-3)])
                .collect::<Vec<_>>()
        };
        let mut lines = Vec::new();
        if let Some(h) = &self.heard.mics[m][0] {
            lines.push((wave(&self.sim, h), BLUE));
        }
        if let (Some(b), Some(h)) = (&self.bare, &self.heard.mics[m][1]) {
            lines.push((wave(b, h), ORANGE));
        }
        if !lines.is_empty() {
            curves(ui, &format!("Pressure above the surroundings ({})", u.unit(Quantity::AirPressure).name), &lines, None);
        }
        if self.bare.is_some() {
            ui.horizontal(|ui| {
                ui.label(RichText::new("with the part").small().color(BLUE));
                ui.label(RichText::new("bare barrel").small().color(ORANGE));
            });
        }
    }

    fn setup_panel(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        ui.horizontal(|ui| {
            ui.heading("Set-up");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let before = self.units;
                for v in Units::ALL.into_iter().rev() {
                    ui.selectable_value(&mut self.units, v, v.name()).on_hover_text("Units shown and typed everywhere in the window, and saved in CSV files. Changing them does not restart the run.");
                }
                if self.units != before {
                    save_units(self.units);
                }
            });
        });
        let u = self.units;
        let mut pick = None;
        egui::ComboBox::from_id_salt("scenario").width(230.0).selected_text(self.scenario.name()).show_ui(ui, |ui| {
            for s in Scenario::ALL {
                if ui.selectable_label(self.scenario == s, s.name()).clicked() {
                    pick = Some(s);
                }
            }
        });
        ui.label(RichText::new(self.scenario.blurb()).weak());
        if let Some(s) = pick {
            self.load(s, frame);
        }
        ui.label(RichText::new("Changes here restart the run.").weak().small());
        let cells = self.cfg.cells_across();
        if cells < MIN_CELLS && !self.cfg.sound_room {
            let effect = if cells < 2.0 {
                "It may not affect the gas at all, or pass through objects."
            } else {
                "Its drag and wake will be wrong (drag reads too low)."
            };
            let text = format!("The projectile is only {cells:.1} cells wide in this workspace; it needs {MIN_CELLS:.0}. {effect} Use a higher grid or a smaller part.");
            ui.label(RichText::new(text).color(Color32::from_rgb(240, 190, 90)));
        }

        let before = self.cfg.clone();
        egui::CollapsingHeader::new("Projectile").default_open(true).show(ui, |ui| {
            let c = &mut self.cfg;
            let current = LIBRARY.iter().find(|p| p.matches(c)).map_or("Custom projectile", |p| p.name);
            egui::ComboBox::from_id_salt("library").width(230.0).height(420.0).selected_text(current).show_ui(ui, |ui| {
                for p in &LIBRARY {
                    let info = format!("{}, {}, {}", u.text_to(Quantity::Length, p.mm, if u == Units::Metric { 2 } else { 3 }), u.text(Quantity::Mass, p.grams), u.text(Quantity::Speed, p.speed));
                    if ui.selectable_label(p.name == current, p.name).on_hover_text(info).clicked() {
                        p.apply(c);
                    }
                }
            });
            if let Some((p, now)) = LIBRARY.iter().find_map(|p| Some((p, p.barrel_in(c)?))).filter(|f| !f.0.barrels.is_empty()) {
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("barrel length").width(120.0).selected_text(barrel_name(u, now[0])).show_ui(ui, |ui| {
                        for &b in p.barrels {
                            if ui.selectable_label(b == now, barrel_name(u, b[0])).on_hover_text(u.text(Quantity::Speed, b[1])).clicked() {
                                p.apply_barrel(c, b);
                            }
                        }
                    });
                    ui.label("Barrel length").on_hover_text("Sets the muzzle speed and, in the muzzle blast case, the pressure and temperature of the gas behind the bullet. The 3D view shows only the last part of the barrel, so it looks the same for every length.");
                });
            }
            if c.has_barrel() {
                let round = LIBRARY.iter().find(|p| p.matches(c)).map_or(&[][..], |p| p.threads);
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("thread").width(120.0).selected_text(c.thread.map_or("None", |t| t.name)).show_ui(ui, |ui| {
                        // The usual ones for this round first.
                        let others = THREADS.iter().filter(|t| !round.contains(t));
                        for t in round.iter().chain(others) {
                            let name = if round.contains(t) { format!("{}  (common)", t.name) } else { t.name.into() };
                            let info = format!("{} across, {}{:.0} threads per inch", u.text(Quantity::Length, t.major), if t.left_hand { "left-hand, " } else { "" }, 25.4 / t.pitch);
                            if ui.selectable_label(c.thread == Some(*t), name).on_hover_text(info).clicked() {
                                c.thread = Some(*t);
                            }
                        }
                        ui.selectable_value(&mut c.thread, None, "None");
                    });
                    ui.label("Muzzle thread").on_hover_text("Shape of the end of the barrel. The gas sees a smooth end of the thread's size with a shoulder behind it; the ridges are only drawn. On coarse grids the end is drawn thicker than it is, because its wall must be a few cells thick.");
                });
            }
            egui::ComboBox::from_id_salt("shape").width(200.0).selected_text(c.shape.name()).show_ui(ui, |ui| {
                for s in Shape::ALL {
                    ui.selectable_value(&mut c.shape, s, s.name());
                }
            });
            if c.shape == Shape::Imported {
                self.import_row(ui, Target::Projectile);
            }
            let c = &mut self.cfg;
            if c.shape == Shape::Imported {
                match &mut c.body {
                    Some(b) => {
                        turn_row(ui, b);
                        let k = c.body_scale();
                        let mut scale = k * 1e3;
                        ui.label(RichText::new(dims(u, c.body.as_ref().unwrap().solid.size.map(|s| s * k))).monospace());
                        if scale_row(ui, "projectile units", &mut scale) {
                            let ratio = scale / (k * 1e3);
                            c.calibre_mm *= ratio;
                            c.mass_g *= ratio.powi(3);
                        }
                    }
                    None => _ = ui.label(RichText::new("A plain cylinder is used until a file is opened.").weak()),
                }
            }
            ui.add(slider(u, Quantity::Length, &mut c.calibre_mm, 2.0..=200.0).logarithmic(true).clamping(egui::SliderClamping::Edits).text("Diameter"));
            if c.shape != Shape::Sphere && c.active_body().is_none() {
                ui.add(Slider::new(&mut c.length_cal, 1.0..=6.0).custom_formatter(two_decimals).suffix(" ×").text("Length (diameters)"));
            }
            if matches!(c.shape, Shape::Bullet | Shape::RoundNose) {
                ui.add(Slider::new(&mut c.nose_cal, 0.1..=4.0).custom_formatter(two_decimals).suffix(" ×").text("Nose (diameters)"));
            }
            if c.shape == Shape::Bullet {
                ui.add(Slider::new(&mut c.tail_cal, 0.0..=1.5).custom_formatter(two_decimals).suffix(" ×").text("Tapered tail"));
                ui.add(Slider::new(&mut c.tip, 0.0..=0.8).custom_formatter(two_decimals).suffix(" ×").text("Flat tip width"));
            }
            let mass = ui.add(slider(u, u.mass_kind(c.mass_g), &mut c.mass_g, 0.1..=50_000.0).logarithmic(true).clamping(egui::SliderClamping::Edits).text("Mass"));
            if c.shape == Shape::Imported {
                mass.on_hover_text(STEEL);
            }
            ui.add(slider(u, Quantity::Speed, &mut c.speed, 0.0..=2500.0).text("Speed"));
            ui.label(RichText::new(format!("Mach {:.2} in this gas", c.speed / c.sound_speed())).weak());
            ui.add_enabled(!c.has_barrel(), Slider::new(&mut c.aoa_deg, -20.0..=20.0).suffix("°").text("Nose angle"));
            ui.checkbox(&mut c.forces, "Gas forces change its speed")
                .on_hover_text("Off: the projectile keeps a constant speed.");
        });
        egui::CollapsingHeader::new("Object in the flow").default_open(true).show(ui, |ui| self.object_panel(ui));
        let c = &mut self.cfg;
        egui::CollapsingHeader::new("Hot gas").default_open(true).show(ui, |ui| {
            let name = |k| match k {
                Charge::Barrel => "Sealed in a barrel",
                Charge::Fireball => "Fireball in the path",
                _ => "None",
            };
            egui::ComboBox::from_id_salt("charge").width(200.0).selected_text(name(c.charge)).show_ui(ui, |ui| {
                for k in [Charge::None, Charge::Barrel, Charge::Fireball] {
                    ui.selectable_value(&mut c.charge, k, name(k));
                }
            });
            if c.charge != before.charge {
                match c.charge {
                    Charge::Barrel => (c.start, c.follow, c.jet, c.gas_mpa, c.domain_cal) = (0.28, false, false, 30.0, 18.0),
                    Charge::Fireball => (c.start, c.follow, c.gas_mpa, c.domain_cal) = (0.16, false, 1.5, 16.0),
                    _ => {}
                }
                if let (Charge::Barrel, Some((p, b))) = (c.charge, LIBRARY.iter().find_map(|p| Some((p, p.barrel_in(c)?)))) {
                    p.apply_gas(c, b);
                }
            }
            if c.charge != Charge::None {
                ui.add(slider(u, Quantity::GasPressure, &mut c.gas_mpa, 0.1..=150.0).logarithmic(true).text("Pressure"));
            }
            if let (Charge::Barrel, Some((p, b))) = (c.charge, LIBRARY.iter().find_map(|p| Some((p, p.barrel_in(c)?)))) {
                let [mpa, k] = p.muzzle_gas(b);
                let (mpa, k) = (u.text_to(Quantity::GasPressure, mpa, 0), u.text(Quantity::Kelvin, k));
                ui.label(RichText::new(format!("Estimate for this round: {mpa}, {k}")).weak())
                    .on_hover_text(format!(
                        "Gas pressure and temperature as the bullet leaves a {} barrel, worked out from typical powder charges. Pick the round or barrel again to go back to it.",
                        barrel_name(u, b[0])
                    ));
            }
            if c.charge == Charge::Fireball {
                ui.add(Slider::new(&mut c.fireball_cal, 0.5..=2.5).suffix(" ×").text("Radius (diameters)"));
                ui.add(Slider::new(&mut c.fireball_at, 0.3..=0.9).clamping(egui::SliderClamping::Edits).text("Position"));
            }
            ui.add_enabled(!c.has_barrel(), egui::Checkbox::new(&mut c.jet, "Rocket motor in the base"));
            if c.jet {
                ui.add(slider(u, Quantity::GasPressure, &mut c.jet_mpa, 0.05..=5.0).logarithmic(true).text("Exit pressure"));
                ui.add(Slider::new(&mut c.jet_mach, 1.0..=3.5).text("Exit Mach"));
            }
            if c.jet || c.charge != Charge::None {
                ui.add(slider(u, Quantity::Kelvin, &mut c.gas_k, 300.0..=4000.0).text("Temperature"));
                if c.has_barrel() {
                    ui.add(slider(u, Quantity::Length, &mut c.gas_length_mm, 0.0..=800.0).text("Gas in barrel"))
                        .on_hover_text("Length of the column of gas behind the bullet, case included. What does not fit in the workspace is simulated as well, along the barrel only. Set by the barrel length list. With 0 the barrel is only as long as drawn and empties far too soon.");
                }
                ui.add(Slider::new(&mut c.gas_molar, 4.0..=45.0).suffix(" g/mol").text("Molar mass"));
                ui.add(Slider::new(&mut c.gas_gamma, 1.1..=1.67).custom_formatter(two_decimals).text("Heat capacity ratio"))
                    .on_hover_text("Powder gas about 1.24.");
                ui.add(slider(u, Quantity::Covolume, &mut c.gas_covolume, 0.0..=1.5).text("Molecule volume"))
                    .on_hover_text(format!("Space taken up by the gas molecules (covolume). Matters at high pressure. Powder gas about {}; 0 for an ideal gas.", u.text(Quantity::Covolume, 1.0)));
                ui.add(slider(u, Quantity::PerLength, &mut c.radiation, 0.0..=50.0).text("Radiative cooling"))
                    .on_hover_text("Absorption coefficient of the hot gas. Sooty gas is higher.");
            }
        });
        if self.cfg.mic_origin().is_some() {
            egui::CollapsingHeader::new("Microphones").default_open(true).show(ui, |ui| self.mic_panel(ui));
        }
        let c = &mut self.cfg;
        egui::CollapsingHeader::new("Surrounding gas").show(ui, |ui| {
            ui.add(slider(u, Quantity::AirPressure, &mut c.amb_kpa, 5.0..=1000.0).logarithmic(true).text("Pressure"));
            ui.add(slider(u, Quantity::Celsius, &mut c.amb_c, -80.0..=200.0).text("Temperature"));
            ui.add(Slider::new(&mut c.amb_molar, 4.0..=80.0).suffix(" g/mol").text("Molar mass"));
            ui.add(Slider::new(&mut c.gamma, 1.1..=1.67).text("Heat capacity ratio"))
                .on_hover_text("Air 1.40. The hot gas has its own.");
        });
        egui::CollapsingHeader::new("Workspace and accuracy").show(ui, |ui| {
            egui::ComboBox::from_id_salt("quality").width(200.0).selected_text(format!("Grid: {}", c.quality.name())).show_ui(
                ui,
                |ui| {
                    for q in Quality::ALL {
                        let d = c.dims_at(q);
                        let gb = d.iter().map(|&n| n as f32).product::<f32>() * 112e-9;
                        ui.selectable_value(&mut c.quality, q, format!("{}  ({}×{}×{})", q.name(), d[0], d[1], d[2]))
                            .on_hover_text(format!("Needs about {gb:.1} GB of graphics memory, besides the timeline."));
                    }
                },
            );
            ui.add(Slider::new(&mut c.domain_cal, 6.0..=40.0).clamping(egui::SliderClamping::Edits).suffix(" ×").text("Length (diameters)"));
            ui.add(Slider::new(&mut c.start, 0.15..=0.85).clamping(egui::SliderClamping::Edits).text("Projectile start"));
            if self.record_gb > 0.0 && self.sim.record.capacity() < 4 {
                ui.label(RichText::new("The timeline is off: this grid needs more timeline memory.").color(Color32::from_rgb(240, 190, 90)));
            }
            if ui.add(Slider::new(&mut self.record_gb, 0.0..=4.0).custom_formatter(two_decimals).suffix(" GB").text("Timeline memory"))
                .on_hover_text("Graphics memory for reviewing a run. More gives finer steps. Does not affect the simulation.")
                .changed()
            {
                self.sim.record.set_budget((self.record_gb * 1e9) as u64);
            }
            ui.checkbox(&mut c.follow, "Workspace moves with the projectile");
            ui.checkbox(&mut c.ground, "Solid ground (reflects blast)");
            ui.add(Slider::new(&mut c.turbulence, 0.0..=0.3).text("Turbulent mixing"));
            ui.add(Slider::new(&mut c.cfl, 0.2..=0.9).text("Time-step factor"));
        });
        let c = &self.cfg;
        ui.label(RichText::new(format!("Workspace {}", dims(u, c.size()))).weak());
        ui.label(RichText::new(format!("{:.1} cells across the projectile", c.cells_across())).weak());
        if self.cfg != before {
            if self.cfg.has_barrel() {
                self.cfg.jet = false;
            }
            // Changing a size refits the workspace around imported parts. Moving or turning
            // the object does not, unless it no longer fits.
            let sizes = |c: &Config| {
                (
                    (c.shape, c.calibre_mm, c.length_cal, c.body.clone()),
                    (c.object.as_ref().map(|o| Arc::as_ptr(&o.solid)), c.obj_scale, c.charge, c.jet, c.fireball_cal),
                    c.has_barrel().then_some(c.quality),
                )
            };
            let imported = |c: &Config| c.object.is_some() || c.active_body().is_some();
            let sound = self.cfg.sound_room != before.sound_room || self.cfg.sound_room && sizes(&self.cfg) != sizes(&before);
            if sound || (imported(&self.cfg) || imported(&before)) && sizes(&self.cfg) != sizes(&before) {
                self.cfg.fit_workspace(self.cfg.charge != before.charge);
                // A bigger projectile may now reach the object: move it ahead, keep Y and Z.
                if self.cfg.object_near_start() && !before.object_near_start() && !self.cfg.has_barrel() {
                    let [_, y, z] = self.cfg.obj_mm;
                    self.cfg.fit_workspace(true);
                    (self.cfg.obj_mm[1], self.cfg.obj_mm[2]) = (y, z);
                    self.cfg.grow_workspace();
                }
            } else {
                self.cfg.grow_workspace();
            }
            self.restart(frame);
            self.hold = true;
        }
    }

    fn look_panel(&mut self, ui: &mut Ui) {
        ui.heading("View");
        let u = self.units;
        let could = self.can_compare() && self.sim.cell_count() < COMPARE_CELLS;
        let l = &mut self.look;
        ui.horizontal_wrapped(|ui| {
            for (m, name, info) in MODELS {
                if ui.selectable_value(&mut l.model, m, name).on_hover_text(info).clicked() && m == Model::BackPressure && could {
                    self.compare = true;
                }
            }
        });
        ui.checkbox(&mut l.hide_projectile, "Hide projectile");
        if l.model == Model::BackPressure {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut l.back_flow, false, "Pressure held");
                ui.selectable_value(&mut l.back_flow, true, "Gas flowing back");
            });
        } else if l.model != Model::Pressure {
            egui::ComboBox::from_id_salt("field").width(230.0).selected_text(FIELDS[l.field]).show_ui(ui, |ui| {
                for (i, f) in FIELDS.iter().enumerate() {
                    ui.selectable_value(&mut l.field, i, *f);
                }
            });
        }
        match l.shown_field() {
            0 | 1 => {
                ui.add(slider(u, Quantity::Kelvin, &mut l.t_max, 320.0..=4000.0).logarithmic(true).text("Hottest colour"));
                ui.add(slider(u, Quantity::Kelvin, &mut l.t_min, 50.0..=270.0).text("Coldest colour"));
            }
            2 => {
                ui.add(Slider::new(&mut l.p_max, 1.5..=1000.0).logarithmic(true).suffix(" ×").text("Highest colour"));
            }
            3 | 6 => {
                ui.add(slider(u, Quantity::Speed, &mut l.v_max, 50.0..=4000.0).logarithmic(true).text("Fastest colour"));
            }
            _ => {}
        }
        if matches!(l.shown_field(), 0 | 4) {
            ui.add(Slider::new(&mut l.gain, 1.0..=60.0).logarithmic(true).text("Shock contrast"));
        }
        if l.model != Model::Pressure {
            ui.checkbox(&mut l.volume, "Show gas as a volume");
            if l.volume {
                ui.add(Slider::new(&mut l.opacity, 0.05..=6.0).logarithmic(true).text("Density"));
            }
            ui.checkbox(&mut l.surface, "Colour solids by the gas on them").on_hover_text("The projectile, and the part when it is drawn solid.");
        }
        for (i, name) in ["Cross slice", "Level slice", "Lengthwise slice"].iter().enumerate() {
            ui.horizontal(|ui| {
                ui.checkbox(&mut l.slices[i], *name);
                if l.slices[i] {
                    ui.add(Slider::new(&mut l.slice_at[i], 0.0..=1.0).show_value(false));
                }
            });
        }
        ui.add(Slider::new(&mut l.steps, 80..=600).text("Render detail"));
    }

    fn readouts(&mut self, ui: &mut Ui) {
        let c = self.shown_ctrl();
        let u = self.units;
        let (force, pressure) = (|n| force(u, n), |p| pressure(u, p));
        let cs = self.cfg.sound_speed();
        ui.separator();
        ui.heading(if self.review.is_some() { "Read-outs (reviewing)" } else { "Read-outs" });
        egui::Grid::new("readouts").num_columns(2).spacing([14.0, 4.0]).show(ui, |ui| {
            let mut row = |a: &str, b: String| {
                ui.label(RichText::new(a).weak());
                ui.label(RichText::new(b).monospace());
                ui.end_row();
            };
            row("Time", format!("{:.2} µs", c.time * 1e6));
            row("Speed", format!("{} (Mach {:.2})", u.text(Quantity::Speed, c.vx), c.vx / cs));
            let moved = c.px + c.shift as f32 * self.sim.cfg.dx() - self.sim.cfg.start_x();
            row("Distance", u.text(Quantity::Length, if c.steps == 0 { 0.0 } else { moved * 1e3 }));
            if self.cfg.has_barrel() || self.cfg.jet {
                row("Net push", force(-c.drag));
            } else {
                row("Drag", force(c.drag));
                if self.cfg.cells_across() < MIN_CELLS {
                    row("Drag coefficient", "grid too coarse".into());
                } else if c.vx > 0.1 * cs {
                    row("Drag coefficient", format!("{:.3}", self.cfg.drag_coefficient(c.drag, c.vx)));
                }
                if self.cfg.aoa() != 0.0 {
                    row("Lift", force(c.lift));
                }
            }
            if self.cfg.object.is_some() {
                row("Push on object", force(c.push[0]));
                if self.cfg.obj_free {
                    row("Object speed", u.text_to(Quantity::Speed, c.obj_v, 2));
                }
                if c.hits > 0 {
                    row("Hit object at", u.text_to(Quantity::Speed, c.hit_speed, 0));
                }
            }
            if c.steps > 0 {
                row("Hottest gas", u.text(Quantity::Kelvin, c.max_t()));
                row("Coldest gas", u.text(Quantity::Kelvin, c.min_t()));
                row("Peak pressure", pressure(c.max_p()));
            }
        });
        if c.repairs > 0 {
            ui.label(RichText::new(format!("{} cell fix-ups near vacuum", c.repairs)).weak().small())
                .on_hover_text("Cells where density or pressure fell below 0.1% of the surrounding gas and was reset. A few are harmless; a fast-growing number means the result there is unreliable.");
        }

        ui.add_space(6.0);
        ui.checkbox(&mut self.look.probe, "Probe a point");
        if self.look.probe {
            let mut moved = false;
            for (i, n) in ["Along", "Up", "Across"].iter().enumerate() {
                moved |= ui
                    .add_enabled(self.review.is_none(), Slider::new(&mut self.probe[i], 0.0..=1.0).text(*n))
                    .on_disabled_hover_text("Probe values are recorded as the simulation runs. Go back to live to move it.")
                    .changed();
            }
            if moved {
                self.sim.set_probe(self.probe);
            }
            ui.label(RichText::new(format!("{}   {}   {}", u.text(Quantity::Kelvin, c.probe_t), pressure(c.probe_p), u.text_to(Quantity::Speed, c.probe_v, 0))).monospace());
            ui.label(RichText::new(format!("{:.0}% hot gas", 100.0 * c.probe_y)).monospace());
        }

        ui.separator();
        let h = &self.history;
        let mark = self.review.as_ref().map(|_| c.time);
        let plot = |ui: &mut Ui, title: &str, q: Quantity, f: fn(&Sample) -> f32| {
            plot(ui, &format!("{title} ({})", u.unit(q).name), h, mark, |s| u.shown(q, f(s)));
        };
        plot(ui, "Projectile speed", Quantity::Speed, |s| s.speed);
        if self.cfg.has_barrel() || self.cfg.jet {
            plot(ui, "Net push", Quantity::Force, |s| -s.drag);
        } else {
            plot(ui, "Drag", Quantity::Force, |s| s.drag);
        }
        if self.cfg.object.is_some() {
            plot(ui, "Push on object", Quantity::Force, |s| s.push);
            if self.cfg.obj_free {
                plot(ui, "Object speed", Quantity::Speed, |s| s.object_speed);
            }
        }
        plot(ui, "Hottest gas", Quantity::Kelvin, |s| s.max_t);
        if self.look.probe {
            plot(ui, "Probe temperature", Quantity::Kelvin, |s| s.probe_t);
            plot(ui, "Probe pressure", Quantity::AirPressure, |s| s.probe_p * 1e-3);
        }
    }

    /// Barrel pressure and what the microphones picked up, at every step.
    fn save_pressures(&self, name: &str) -> std::io::Result<()> {
        let ambient = self.sim.cfg.amb_kpa * 1e3;
        let mut out = String::from("run,time_s,breech_pa,muzzle_pa,pickup1_over_pa,pickup2_over_pa,pickup3_over_pa,pickup4_over_pa\n");
        for (run, s) in [("with", Some(&self.sim)), ("bare", self.bare.as_ref())].into_iter().filter_map(|(n, s)| Some((n, s?))) {
            for t in &s.trace {
                let cell = |p: f32, base: f32| if p >= 0.0 { format!("{}", p - base) } else { String::new() };
                out += &format!("{run},{},{},{}", t.time, cell(t.breech, 0.0), cell(t.muzzle, 0.0));
                t.mics.iter().for_each(|p| { out.push(','); out += &cell(*p, ambient) });
                out.push('\n');
            }
        }
        std::fs::write(name, out)
    }

    fn transport(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        ui.horizontal(|ui| {
            if ui.add_sized([74.0, 26.0], egui::Button::new(if self.running { "Pause" } else { "Run" })).clicked() {
                self.go_live();
                self.running = !self.running;
            }
            if ui.add_enabled(!self.running, egui::Button::new("Step")).clicked() {
                self.go_live();
                self.sim.step(1);
            }
            if ui.button("Restart").clicked() {
                self.restart(frame);
            }
            ui.separator();
            for (n, c) in [("3D", Camera::PERSPECTIVE), ("Side", Camera::SIDE), ("Top", Camera::TOP), ("Front", Camera::FRONT)] {
                if ui.button(n).clicked() {
                    self.cam = c;
                }
            }
            ui.separator();
            ui.checkbox(&mut self.auto_steps, "Auto speed");
            if !self.auto_steps {
                ui.add(Slider::new(&mut self.steps, 1.0..=60.0).fixed_decimals(0).text("steps per frame"));
            }
            ui.separator();
            if ui.button("Save picture").clicked() {
                self.want_shot = Some(format!("cfd-{}.png", stamp()).into());
                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
            }
            if ui.add_enabled(!self.history.is_empty(), egui::Button::new("Save data (CSV)")).clicked() {
                self.message = self.save_csv();
            }
            ui.label(RichText::new(&self.message).weak());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let slow = if self.running && self.rate > 0.0 { format!("{:.1} µs per second", self.rate * 1e6) } else { "paused".into() };
                ui.label(
                    RichText::new(format!(
                        "{slow}   {:.0} fps   {:.1} M cells   {:.0} MB",
                        1000.0 / self.frame_ms,
                        self.sim.cell_count() as f32 / 1e6,
                        self.sim.memory_mb() + self.sim.record.memory() as f32 / 1e6
                    ))
                    .weak(),
                );
            });
        });
    }

    /// Scrub bar over the whole run, with playback of what was recorded.
    fn timeline(&mut self, ui: &mut Ui) {
        let end = self.recorded_end();
        let ready = end > 0.0;
        ui.horizontal_centered(|ui| {
            let playing = self.review.as_ref().is_some_and(|r| r.playing);
            if ui.add_enabled(ready, egui::Button::new("◀")).on_hover_text("One moment back (left arrow)").clicked() {
                self.review_step(-1);
            }
            let play = egui::Button::new(if playing { "Pause review" } else { "Play review" });
            if ui.add_enabled(ready, play.min_size(egui::vec2(92.0, 24.0))).clicked() {
                if playing { self.toggle_run() } else { self.review_play() }
            }
            if ui.add_enabled(ready, egui::Button::new("▶")).on_hover_text("One moment on (right arrow)").clicked() {
                self.review_step(1);
            }
            egui::ComboBox::from_id_salt("play speed").width(62.0).selected_text(format!("{}×", self.play_speed)).show_ui(ui, |ui| {
                for v in [0.1, 0.25, 0.5, 1.0, 2.0, 4.0] {
                    ui.selectable_value(&mut self.play_speed, v, format!("{v}×"));
                }
            });
            let shown = self.shown_ctrl().time;
            ui.add_sized([150.0, 20.0], egui::Label::new(RichText::new(format!("{:.1} / {:.1} µs", shown * 1e6, self.ctrl.time * 1e6)).monospace()));
            let live = egui::Button::new(if self.review.is_some() { "Back to live" } else { "Live" }).min_size(egui::vec2(88.0, 24.0));
            if ui.add_enabled(self.review.is_some(), live).clicked() {
                self.go_live();
            }

            let size = egui::vec2((ui.available_width() - 10.0).max(60.0), 28.0);
            let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
            let p = ui.painter_at(rect.expand(2.0));
            let bar = egui::Rect::from_center_size(rect.center(), egui::vec2(rect.width() - 16.0, 8.0));
            p.rect_filled(bar, 4.0, Color32::from_gray(48));
            if !ready {
                return;
            }
            let span = self.ctrl.time.max(end);
            let x = |t: f32| bar.left() + bar.width() * (t / span).clamp(0.0, 1.0);
            let blue = Color32::from_rgb(110, 180, 255);
            p.rect_filled(egui::Rect::from_min_max(bar.min, egui::pos2(x(shown), bar.bottom())), 4.0, blue.gamma_multiply(0.55));
            for c in self.sim.record.moments.iter().filter_map(|m| m.ctrl) {
                p.vline(x(c.time), egui::Rangef::new(bar.bottom() + 2.0, bar.bottom() + 6.0), egui::Stroke::new(1.0_f32, Color32::from_gray(95)));
            }
            // Whichever noticed the first hit sooner: the plots or the recording.
            let moments = self.sim.record.moments.iter().filter_map(|m| m.ctrl).map(|c| (c.time, c.hits));
            let hit = self.history.iter().map(|s| (s.t, s.hits)).chain(moments).filter(|h| h.1 > 0).map(|h| h.0).reduce(f32::min);
            if let Some(hit) = hit {
                let at = egui::pos2(x(hit), bar.top() - 2.0);
                p.vline(at.x, bar.y_range(), egui::Stroke::new(2.0_f32, Color32::from_rgb(250, 160, 60)));
                let align = if at.x > bar.right() - 30.0 { egui::Align2::RIGHT_BOTTOM } else { egui::Align2::LEFT_BOTTOM };
                p.text(at, align, "hit", egui::FontId::proportional(10.0), Color32::from_rgb(250, 160, 60));
            }
            p.circle_filled(egui::pos2(x(shown), bar.center().y), 7.0, if self.review.is_some() { Color32::WHITE } else { blue });

            let time_at = |pos: egui::Pos2| span * ((pos.x - bar.left()) / bar.width()).clamp(0.0, 1.0);
            if let (true, Some(pos)) = (resp.is_pointer_button_down_on(), resp.interact_pointer_pos()) {
                self.review_at(time_at(pos), false);
            } else if let Some(pos) = resp.hover_pos() {
                resp.on_hover_text_at_pointer(format!("{:.1} µs. Drag to review.", time_at(pos) * 1e6));
            }
        });
    }

    fn save_csv(&self) -> String {
        let mut out = String::from(match self.units {
            Units::Metric => "time_s,speed_m_s,drag_n,object_push_n,object_speed_m_s,max_temperature_k,probe_temperature_k,probe_pressure_pa\n",
            Units::Imperial => "time_s,speed_ft_s,drag_lbf,object_push_lbf,object_speed_ft_s,max_temperature_f,probe_temperature_f,probe_pressure_psi\n",
        });
        let show = |q, v| self.units.shown(q, v);
        for s in &self.history {
            let [speed, object_speed] = [s.speed, s.object_speed].map(|v| show(Quantity::Speed, v));
            let [drag, push] = [s.drag, s.push].map(|v| show(Quantity::Force, v));
            let [max_t, probe_t] = [s.max_t, s.probe_t].map(|v| show(Quantity::Kelvin, v));
            let probe_p = if self.units == Units::Metric { s.probe_p } else { show(Quantity::AirPressure, s.probe_p * 1e-3) };
            out += &format!("{},{speed},{drag},{push},{object_speed},{max_t},{probe_t},{probe_p}\n", s.t);
        }
        let stamp = stamp();
        let name = format!("cfd-{stamp}.csv");
        if self.cfg.has_barrel() {
            if let Err(e) = self.save_pressures(&format!("cfd-{stamp}-pressures.csv")) {
                return format!("Could not save the pressures: {e}");
            }
        }
        match std::fs::write(&name, out) {
            Ok(()) => format!("Saved {}", full(&name)),
            Err(e) => format!("Could not save the data: {e}"),
        }
    }

    fn view(&mut self, ui: &mut Ui) {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
        let drag = resp.drag_delta();
        let shift = ui.input(|i| i.modifiers.shift);
        if resp.dragged_by(egui::PointerButton::Primary) && !shift {
            self.cam.yaw -= drag.x * 0.008;
            self.cam.pitch = (self.cam.pitch + drag.y * 0.008).clamp(-1.55, 1.55);
        } else if resp.dragged() {
            let [r, u, _] = self.cam.axes();
            let k = 0.72 * self.cam.dist / rect.height();
            for i in 0..3 {
                self.cam.target[i] = (self.cam.target[i] - (r[i] * drag.x - u[i] * drag.y) * k).clamp(-1.0, 1.0);
            }
        }
        if resp.hovered() {
            let s = ui.input(|i| i.smooth_scroll_delta.y);
            self.cam.dist = (self.cam.dist * (-s * 0.002).exp()).clamp(0.1, 5.0);
        }

        let size = self.sim.cfg.size();
        let l = &self.look;
        let mut v = ViewUniform::zeroed();
        v.set_camera(&self.cam, size, rect.width() / rect.height().max(1.0));
        // Looking from behind, "near half" would be the far one: leave the volume whole.
        let cut = l.model == Model::Cutaway && self.cam.axes()[2][2] <= 0.0;
        let painted = l.surface || l.model == Model::Pressure;
        let no_gas = !l.volume || l.model == Model::Pressure;
        let no_body = self.sim.cfg.no_body || l.hide_projectile;
        let flags = cut as u32 | (painted as u32) << 1 | (no_body as u32) << 2 | (no_gas as u32) << 3 | (l.probe as u32) << 4;
        let solids = match l.model {
            Model::XRay | Model::BackPressure => 1,
            Model::Hidden => 2,
            _ => 0,
        };
        v.mode = [l.shown_field() as u32, flags, l.steps, solids];
        let at = |i: usize| if l.slices[i] { l.slice_at[i] * size[i] } else { -1.0 };
        v.slices = [at(0), at(1), at(2), l.opacity];
        let amb = self.sim.cfg.amb_k();
        v.temp = [l.t_min.min(amb - 5.0), amb, l.t_max.max(amb + 5.0), grid_spacing(self.units, size[0])];
        v.press = [0.1, l.p_max, l.v_max, l.gain];
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, Draw(v)));
        self.legend(ui, rect);
        self.axes(ui, rect);
        if self.review.is_some() {
            ui.painter().text(
                rect.left_top() + egui::vec2(14.0, 12.0),
                egui::Align2::LEFT_TOP,
                format!("Reviewing {:.1} µs", self.shown_ctrl().time * 1e6),
                egui::FontId::proportional(16.0),
                Color32::WHITE,
            );
        }
        ui.painter().text(
            rect.left_bottom() + egui::vec2(12.0, -10.0),
            egui::Align2::LEFT_BOTTOM,
            format!(
                "Grid squares are {} {}.  Drag to rotate, right-drag to pan, scroll to zoom",
                (self.units.shown(Quantity::Length, grid_spacing(self.units, size[0]) * 1e3) * 1e3).round() / 1e3,
                self.units.unit(Quantity::Length).name
            ),
            egui::FontId::proportional(12.0),
            Color32::from_gray(140),
        );
    }

    /// Direction of the workspace axes. These never change; only the camera turns them.
    fn axes(&self, ui: &Ui, rect: egui::Rect) {
        let [right, up, _] = self.cam.axes();
        let o = rect.right_bottom() + egui::vec2(-70.0, -64.0);
        let p = ui.painter();
        for (i, n) in ["X", "Y", "Z"].into_iter().enumerate() {
            let d = egui::vec2(right[i], -up[i]);
            p.line_segment([o, o + 36.0 * d], egui::Stroke::new(2.0_f32, AXIS_COLOURS[i]));
            // An axis pointing at the viewer has no length; leave its label off centre.
            let label = if d.length() < 0.2 { egui::vec2(-10.0, 10.0) } else { 47.0 * d };
            p.text(o + label, egui::Align2::CENTER_CENTER, n, egui::FontId::proportional(14.0), AXIS_COLOURS[i]);
        }
    }

    fn legend(&self, ui: &Ui, rect: egui::Rect) {
        let l = &self.look;
        let amb = self.sim.cfg.amb_k();
        let geo = |a: f32, b: f32| (a * b).sqrt();
        let k = |v: f32| self.units.text(Quantity::Kelvin, v);
        let speed = |v: f32| self.units.text_to(Quantity::Speed, v, 0);
        // (label at each position), positions in [0, 1]
        let (title, ticks, diverge): (&str, Vec<(f32, String)>, bool) = match l.shown_field() {
            0 | 1 => {
                let lo = l.t_min.min(amb - 5.0);
                let hi = l.t_max.max(amb + 5.0);
                ("Gas temperature", vec![(0.0, k(lo)), (0.5, k(amb)), (0.75, k(geo(amb, hi))), (1.0, k(hi))], true)
            }
            2 => {
                let r = |v: f32| format!("{v:.1}×");
                ("Pressure / surrounding", vec![(0.0, r(0.1)), (0.5, r(1.0)), (0.75, r(l.p_max.sqrt())), (1.0, r(l.p_max))], true)
            }
            3 | 6 => (if l.shown_field() == 3 { "Gas speed" } else { "Gas flowing back" }, vec![(0.0, "0".into()), (0.5, speed(l.v_max / 2.0)), (1.0, speed(l.v_max))], false),
            5 => ("Hot-gas share", vec![(0.0, "0%".into()), (0.5, "50%".into()), (1.0, "100%".into())], false),
            _ => return,
        };
        let p = ui.painter();
        let w = 260.0;
        let o = rect.right_top() + egui::vec2(-w - 28.0, 14.0);
        let font = egui::FontId::proportional(12.0);
        p.rect_filled(egui::Rect::from_min_size(o - egui::vec2(16.0, 8.0), egui::vec2(w + 32.0, 58.0)), 6.0, Color32::from_black_alpha(150));
        p.text(o, egui::Align2::LEFT_TOP, title, font.clone(), Color32::from_gray(220));
        let n = 65;
        for i in 0..n {
            let s = i as f32 / (n - 1) as f32;
            let c = if diverge { diverging(2.0 * s - 1.0) } else { sequential(s) };
            let x = o.x + w * i as f32 / n as f32;
            p.rect_filled(egui::Rect::from_min_size(egui::pos2(x, o.y + 18.0), egui::vec2(w / n as f32 + 0.6, 9.0)), 0.0, c);
        }
        for (s, t) in ticks {
            let align = if s == 0.0 { egui::Align2::LEFT_TOP } else if s == 1.0 { egui::Align2::RIGHT_TOP } else { egui::Align2::CENTER_TOP };
            p.text(egui::pos2(o.x + w * s, o.y + 30.0), align, t, font.clone(), Color32::from_gray(190));
        }
    }

    fn screenshots(&mut self, ctx: &egui::Context) {
        self.reached |= self.loading.is_none() && self.ctrl.time >= self.options.shot_time && !self.bare_behind();
        if self.options.shot.is_some() && self.want_shot.is_none() && self.reached {
            if self.drag_frame == 0 {
                self.running = false;
            }
            // Let the last recorded read-outs arrive, then look back if asked to.
            self.settle += 1;
            if self.settle < 10 {
                return;
            }
            if let Some(part) = self.options.review.take() {
                self.review_at(part * self.ctrl.time, false);
                self.settle = 0;
                return;
            }
            if self.drag_frame < self.options.drags.len() * DRAG_FRAMES {
                self.drag_frame += 1; // raw_input_hook moves the mouse
                self.settle = 9;
                if self.drag_frame == self.options.drags.len() * DRAG_FRAMES {
                    self.settle = 0;
                }
                return;
            }
            self.want_shot = self.options.shot.clone();
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
        }
        let image = ctx.input(|i| {
            i.raw.events.iter().find_map(|e| if let egui::Event::Screenshot { image, .. } = e { Some(image.clone()) } else { None })
        });
        let Some(img) = image else { return };
        if let Some(path) = self.want_shot.take() {
            self.message = match save_png(&path, &img) {
                Ok(()) => format!("Saved {}", full(&path.to_string_lossy())),
                Err(e) => format!("Could not save the picture: {e}"),
            };
            if self.options.shot.is_some() {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }
}

/// Frames per replayed drag: four to hover, then press, eight moves, release.
const DRAG_FRAMES: usize = 14;

impl eframe::App for App {
    fn raw_input_hook(&mut self, _ctx: &egui::Context, raw: &mut egui::RawInput) {
        if self.options.drags.is_empty() {
            return;
        }
        raw.events.retain(|e| !matches!(e, egui::Event::PointerMoved(_) | egui::Event::PointerGone | egui::Event::PointerButton { .. }));
        let Some(frame) = self.drag_frame.checked_sub(1) else { return };
        let (Some(d), step) = (self.options.drags.get(frame / DRAG_FRAMES), frame % DRAG_FRAMES) else { return };
        let k = (step.saturating_sub(4) as f32 / 8.0).min(1.0);
        let pos = egui::pos2(d[0] + (d[2] - d[0]) * k, d[1] + (d[3] - d[1]) * k);
        raw.events.push(egui::Event::PointerMoved(pos));
        if step == 4 || step == DRAG_FRAMES - 1 {
            raw.events.push(egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: step == 4,
                modifiers: Default::default(),
            });
        }
    }

    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if let Some(q) = self.options.quality.take() {
            self.cfg.quality = q;
            self.restart(frame);
        }
        if let Some(i) = self.options.library.take() {
            let p = &LIBRARY[i.min(LIBRARY.len() - 1)];
            p.apply(&mut self.cfg);
            if let Some(b) = self.options.barrel.and_then(|b| p.barrels.get(b)) {
                p.apply_barrel(&mut self.cfg, *b);
            }
            self.restart(frame);
        }
        if std::mem::take(&mut self.options.sound_room) {
            self.cfg.sound_room = true;
            self.cfg.fit_workspace(false);
            self.restart(frame);
        }
        if let Some(p) = ctx.input(|i| i.raw.dropped_files.iter().find_map(|f| f.path.clone())) {
            if self.loading.is_none() {
                self.open(Target::Object, Some(p), ctx);
            }
        }
        // Files named on the command line, one at a time.
        if self.loading.is_none() {
            if let Some(p) = self.options.projectile.take() {
                self.open(Target::Projectile, Some(p), ctx);
            } else if let Some(p) = self.options.object.take() {
                self.open(Target::Object, Some(p), ctx);
            }
        }
        self.finish_loading(frame);
        self.advance(ctx.input(|i| i.pointer.any_down()));
        if ctx.memory(|m| m.focused().is_none()) {
            let key = |k| ctx.input(|i| i.key_pressed(k));
            if key(egui::Key::Space) {
                self.toggle_run();
            }
            if key(egui::Key::ArrowLeft) {
                self.review_step(-1);
            }
            if key(egui::Key::ArrowRight) {
                self.review_step(1);
            }
        }
        egui::TopBottomPanel::bottom("transport").exact_height(40.0).show(ctx, |ui| {
            ui.centered_and_justified(|ui| self.transport(ui, frame));
        });
        egui::TopBottomPanel::bottom("timeline").exact_height(44.0).show(ctx, |ui| self.timeline(ui));
        egui::SidePanel::left("setup").exact_width(336.0).resizable(false).show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| self.setup_panel(ui, frame));
        });
        egui::SidePanel::right("look").exact_width(300.0).resizable(false).show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                self.look_panel(ui);
                self.readouts(ui);
                if self.cfg.has_barrel() {
                    self.pressure_panel(ui);
                }
            });
        });
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ctx, |ui| self.view(ui));
        self.screenshots(ctx);
        let playing = self.review.as_ref().is_some_and(|r| r.playing);
        if self.running || playing || self.bare_behind() || self.options.shot.is_some() {
            ctx.request_repaint();
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(100)); // leave the GPU alone when paused
        }
    }
}

/// Slider for a value stored in metric and shown in the chosen units.
fn slider<'a>(u: Units, q: Quantity, value: &'a mut f32, range: std::ops::RangeInclusive<f32>) -> Slider<'a> {
    let (unit, now) = (u.unit(q), *value as f64);
    let s = Slider::new(value, range).suffix(format!(" {}", unit.name));
    match u {
        Units::Metric if q == Quantity::Covolume => s.custom_formatter(two_decimals),
        Units::Metric => s,
        Units::Imperial => s.custom_formatter(move |v, _| unit.edit_text(v)).custom_parser(move |t| unit.parse(t, now)),
    }
}

/// Edit box for metres, shown in metres or feet.
fn distance_box(u: Units, metres: &mut f32) -> egui::DragValue<'_> {
    let (unit, now) = (u.unit(Quantity::Distance), *metres as f64);
    egui::DragValue::new(metres)
        .range(-100.0..=100.0)
        .speed(0.02)
        .suffix(format!(" {}", unit.name))
        .custom_formatter(move |v, _| unit.edit_text(v))
        .custom_parser(move |t| unit.parse(t, now))
}

/// Barrels are sold in inches, so those are always shown.
fn barrel_name(u: Units, inches: f32) -> String {
    if u == Units::Metric { format!("{:.0} mm ({inches}\")", inches * 25.4) } else { format!("{inches}\"") }
}

/// The choice of units is kept next to the program.
fn units_file() -> Option<PathBuf> {
    Some(std::env::current_exe().ok()?.with_file_name("units.txt"))
}

fn saved_units() -> Units {
    let text = units_file().and_then(|f| std::fs::read_to_string(f).ok()).unwrap_or_default();
    Units::ALL.into_iter().find(|u| u.name() == text.trim()).unwrap_or(Units::Metric)
}

fn save_units(u: Units) {
    // Not being able to remember the choice is no reason to interrupt.
    if let Some(f) = units_file() {
        let _ = std::fs::write(f, u.name());
    }
}

/// Spacing in metres of the background grid: 1, 2 or 5 times a power of ten in mm or inches.
fn grid_spacing(u: Units, length: f32) -> f32 {
    let mm = if u == Units::Metric { 1.0 } else { 25.4 };
    let raw = length * 1e3 / mm / 14.0;
    let p = 10f32.powf(raw.log10().floor());
    let k = [1.0, 2.0, 5.0].into_iter().find(|k| k * p >= raw).unwrap_or(10.0);
    k * p * mm * 1e-3
}

fn dims(u: Units, size: [f32; 3]) -> String {
    let [x, y, z] = size.map(|s| u.shown(Quantity::Length, s * 1e3));
    let most = x.max(y).max(z);
    let d = match u {
        Units::Metric => if most < 100.0 { 1 } else { 0 },
        Units::Imperial => if most < 10.0 { 3 } else { 2 },
    };
    let name = u.unit(Quantity::Length).name;
    format!("{x:.d$} × {y:.d$} × {z:.d$} {name}")
}

/// Units of the file (STL files do not say) and free scaling. True when changed.
fn scale_row(ui: &mut Ui, id: &str, scale: &mut f32) -> bool {
    const UNITS: [(&str, f32); 4] = [("mm", 1.0), ("cm", 10.0), ("inches", 25.4), ("metres", 1000.0)];
    let before = *scale;
    let is = |v: f32, s: f32| (s / v - 1.0).abs() < 1e-4;
    ui.horizontal(|ui| {
        let current = UNITS.iter().find(|u| is(u.1, *scale)).map_or("scaled", |u| u.0);
        egui::ComboBox::from_id_salt(id).width(80.0).selected_text(current).show_ui(ui, |ui| {
            for (n, v) in UNITS {
                if ui.selectable_label(is(v, *scale), n).clicked() {
                    *scale = v;
                }
            }
        });
        let mut percent = *scale * 100.0;
        if ui.add(egui::DragValue::new(&mut percent).range(0.1..=1e6).speed(0.5).max_decimals(1).suffix("%")).changed() {
            *scale = percent / 100.0;
        }
        ui.label("File units / scale").on_hover_text("STEP files state their units, so leave them at mm (true size). STL files do not: pick the unit the part was drawn in.");
    });
    *scale != before
}

/// Shorter text only; `fixed_decimals` would round the value itself.
fn two_decimals(v: f64, _: std::ops::RangeInclusive<usize>) -> String {
    format!("{v:.2}")
}

/// X red, Y green, Z blue, as in most CAD programs.
const AXIS_COLOURS: [Color32; 3] =
    [Color32::from_rgb(240, 100, 90), Color32::from_rgb(120, 205, 100), Color32::from_rgb(100, 160, 255)];

/// Turn an imported shape about the fixed workspace axes.
fn turn_row(ui: &mut Ui, i: &mut Import) {
    ui.horizontal(|ui| {
        for (a, n) in ["X", "Y", "Z"].iter().enumerate() {
            let before = i.turns()[a];
            let mut now = before;
            ui.label(RichText::new(*n).color(AXIS_COLOURS[a]));
            ui.spacing_mut().item_spacing.x = 5.0;
            ui.add(egui::DragValue::new(&mut now).range(-360.0..=360.0).speed(1.0).max_decimals(1).suffix("°"))
                .on_hover_text("Turns the part about this workspace axis. The axes stay put however the part is turned.");
            if now != before {
                i.turn(a, now - before);
            }
        }
        ui.menu_button("90°", |ui| {
            for (a, n) in ["about X (roll)", "about Y (left or right)", "about Z (up or down)"].iter().enumerate() {
                if ui.button(RichText::new(*n).color(AXIS_COLOURS[a])).clicked() {
                    i.turn(a, 90.0);
                    ui.close();
                }
            }
        })
        .response
        .on_hover_text("Quarter turn");
        if ui.button("Flip").on_hover_text("Turn it end for end").clicked() {
            i.turn(1, if i.turns()[1] > 0.0 { -180.0 } else { 180.0 });
        }
        if ui.button("Reset").on_hover_text("Back to how it was turned when opened: lengthwise").clicked() {
            i.reset_turn();
        }
    });
}

fn stamp() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn full(name: &str) -> String {
    std::env::current_dir().map_or(name.into(), |d| d.join(name).display().to_string())
}

fn save_png(path: &std::path::Path, img: &egui::ColorImage) -> Result<(), Box<dyn std::error::Error>> {
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut enc = png::Encoder::new(file, img.size[0] as u32, img.size[1] as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(img.as_raw())?;
    Ok(())
}

fn force(u: Units, n: f32) -> String {
    if u == Units::Imperial { u.text(Quantity::Force, n) } else if n.abs() >= 1000.0 { format!("{:.2} kN", n / 1000.0) } else { format!("{n:.2} N") }
}

fn pressure(u: Units, p: f32) -> String {
    if u == Units::Imperial { u.text_to(Quantity::AirPressure, p * 1e-3, if p < 1e6 { 1 } else { 0 }) } else if p >= 1e6 { format!("{:.2} MPa", p * 1e-6) } else { format!("{:.0} kPa", p * 1e-3) }
}

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t.clamp(0.0, 1.0))
}

fn rgb(c: [f32; 3]) -> Color32 {
    let b = c.map(|v| (v * 255.0) as u8);
    Color32::from_rgb(b[0], b[1], b[2])
}

// Same maps as render.wgsl.
fn diverging(s: f32) -> Color32 {
    let n = [0.23, 0.25, 0.29];
    let (red, orange) = ([0.78, 0.14, 0.10], [1.0, 0.58, 0.10]);
    rgb(if s < 0.0 {
        mix(mix(n, [0.12, 0.42, 0.95], -2.0 * s), [0.55, 0.92, 1.0], -2.0 * s - 1.0)
    } else if s < 0.33 {
        mix(n, red, s / 0.33)
    } else if s < 0.66 {
        mix(red, orange, (s - 0.33) / 0.33)
    } else {
        mix(orange, [1.0, 0.98, 0.80], (s - 0.66) / 0.34)
    })
}

fn sequential(s: f32) -> Color32 {
    let c = [[0.18, 0.12, 0.34], [0.20, 0.38, 0.55], [0.13, 0.62, 0.55], [0.55, 0.82, 0.32], [0.99, 0.91, 0.20]];
    let x = s.clamp(0.0, 1.0) * 4.0;
    let i = (x as usize).min(3);
    rgb(mix(c[i], c[i + 1], x - i as f32))
}

const BLUE: Color32 = Color32::from_rgb(110, 180, 255);
const ORANGE: Color32 = Color32::from_rgb(250, 160, 60);

/// Small line plot against time with a hover read-out.
fn plot(ui: &mut Ui, title: &str, data: &[Sample], mark: Option<f32>, f: impl Fn(&Sample) -> f32) {
    curves(ui, title, &[(data.iter().map(|s| [s.t, f(s)]).collect(), BLUE)], mark);
}

/// Several lines of [time, value] on the same axes.
fn curves(ui: &mut Ui, title: &str, lines: &[(Vec<[f32; 2]>, Color32)], mark: Option<f32>) {
    ui.label(RichText::new(title).small());
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width() - 4.0, 64.0), egui::Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 3.0, Color32::from_gray(20));
    let all = || lines.iter().flat_map(|l| &l.0).filter(|v| v[1].is_finite());
    let range = |a: usize| all().fold((f32::MAX, f32::MIN), |s, v| (s.0.min(v[a]), s.1.max(v[a])));
    let ((first, last), (mut lo, mut hi)) = (range(0), range(1));
    if lo > hi {
        return;
    }
    let pad = (0.08 * (hi - lo)).max(1e-3 * hi.abs()).max(1e-6);
    lo -= pad;
    hi += pad;
    let span = (last - first).max(1e-12);
    let at = |v: &[f32; 2]| {
        egui::pos2(
            rect.left() + 48.0 + (rect.width() - 52.0) * (v[0] - first) / span,
            rect.bottom() - 3.0 - (rect.height() - 6.0) * (v[1] - lo) / (hi - lo),
        )
    };
    for (data, colour) in lines.iter().rev().filter(|l| !l.0.is_empty()) {
        // Highest and lowest of each stretch, so that short peaks are not skipped.
        let mut pts = Vec::new();
        for part in data.chunks((data.len() / 300).max(1)) {
            let least = part.iter().min_by(|a, b| a[1].total_cmp(&b[1])).unwrap();
            let most = part.iter().max_by(|a, b| a[1].total_cmp(&b[1])).unwrap();
            let (a, b) = if least[0] <= most[0] { (least, most) } else { (most, least) };
            pts.push(at(a));
            if a != b {
                pts.push(at(b));
            }
        }
        pts.push(at(data.last().unwrap()));
        p.add(egui::Shape::line(pts, egui::Stroke::new(1.5_f32, *colour)));
    }
    let font = egui::FontId::proportional(10.5);
    let grey = Color32::from_gray(150);
    p.text(rect.left_top() + egui::vec2(4.0, 2.0), egui::Align2::LEFT_TOP, short(hi - pad, hi - lo), font.clone(), grey);
    p.text(rect.left_bottom() + egui::vec2(4.0, -2.0), egui::Align2::LEFT_BOTTOM, short(lo + pad, hi - lo), font, grey);
    let nearest = |data: &[[f32; 2]], t: f32| data[data.partition_point(|v| v[0] < t).min(data.len() - 1)];
    let filled = || lines.iter().filter(|l| !l.0.is_empty());
    if let Some(t) = mark {
        p.vline(at(&[t.clamp(first, last), lo]).x, rect.y_range(), egui::Stroke::new(1.0_f32, Color32::WHITE));
        filled().for_each(|l| _ = p.circle_filled(at(&nearest(&l.0, t)), 3.0, Color32::WHITE));
    }
    if let Some(m) = resp.hover_pos() {
        let t = first + span * ((m.x - rect.left() - 48.0) / (rect.width() - 52.0)).clamp(0.0, 1.0);
        p.vline(at(&[t, lo]).x, rect.y_range(), egui::Stroke::new(1.0_f32, Color32::from_gray(90)));
        filled().for_each(|l| _ = p.circle_filled(at(&nearest(&l.0, t)), 3.0, Color32::WHITE));
        let values: Vec<_> = filled().map(|l| short(nearest(&l.0, t)[1], hi - lo)).collect();
        resp.on_hover_text_at_pointer(format!("{} at {:.2} us", values.join(" / "), t * 1e6).replace(" us", " \u{b5}s"));
    }
}
/// Enough decimals to tell values apart across `range`.
fn short(v: f32, range: f32) -> String {
    let decimals = (2.0 - range.abs().max(1e-6).log10().ceil()).clamp(0.0, 4.0) as usize;
    format!("{v:.decimals$}")
}