//! The three window layouts, the two simpler ones' panels, and the settings.

use super::*;

const AMBER: Color32 = Color32::from_rgb(240, 190, 90);
const LIST: f32 = 210.0;

/// A name on the left and a control beside it.
fn row<R>(ui: &mut Ui, name: &str, info: &str, f: impl FnOnce(&mut Ui) -> R) -> R {
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(egui::vec2(52.0, 20.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.set_min_width(52.0);
            let label = ui.label(RichText::new(name).weak());
            if !info.is_empty() {
                label.on_hover_text(info);
            }
        });
        f(ui)
    })
    .inner
}

fn title(ui: &mut Ui, text: &str) {
    ui.add_space(8.0);
    ui.label(RichText::new(text).strong().size(15.0));
    ui.add_space(2.0);
}

fn fold(ui: &mut Ui, name: &str, f: impl FnOnce(&mut Ui)) {
    egui::CollapsingHeader::new(name).show(ui, f);
}

fn scroll(ui: &mut Ui, f: impl FnOnce(&mut Ui)) {
    egui::ScrollArea::vertical().auto_shrink(false).show(ui, f);
}

/// Shorten a long file name for a button.
fn clip(name: &str) -> String {
    if name.chars().count() <= 22 { name.into() } else { name.chars().take(21).chain(['…']).collect() }
}

impl App {
    /// Everything around the 3D view.
    pub(super) fn panels(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        if self.layout == Layout::Original {
            egui::TopBottomPanel::bottom("transport").exact_height(40.0).show(ctx, |ui| {
                ui.centered_and_justified(|ui| self.transport(ui, frame));
            });
            egui::TopBottomPanel::bottom("timeline").exact_height(44.0).show(ctx, |ui| self.timeline(ui));
            egui::SidePanel::left("setup").exact_width(336.0).resizable(false).show(ctx, |ui| scroll(ui, |ui| self.setup_panel(ui, frame)));
            egui::SidePanel::right("look").exact_width(300.0).resizable(false).show(ctx, |ui| {
                scroll(ui, |ui| {
                    self.look_panel(ui);
                    self.readouts(ui);
                    if self.cfg.has_barrel() {
                        self.pressure_panel(ui);
                    }
                });
            });
        } else {
            egui::TopBottomPanel::bottom("bar").exact_height(46.0).show(ctx, |ui| self.bar(ui, frame));
            if self.layout == Layout::OnePanel { self.one_panel(ctx, frame) } else { self.top_bar(ctx, frame) }
            if !self.message.is_empty() {
                let shown = egui::Area::new("message".into()).anchor(egui::Align2::CENTER_BOTTOM, [0.0, -60.0]).show(ctx, |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| ui.horizontal(|ui| {
                        ui.label(&self.message);
                        ui.small_button("Close").clicked()
                    }).inner).inner
                });
                if shown.inner {
                    self.message.clear();
                }
            }
        }
        self.keep_settings(ctx);
    }

    fn one_panel(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        egui::SidePanel::left("one panel").exact_width(340.0).resizable(false).show(ctx, |ui| {
            if !matches!(self.tab, Tab::View | Tab::Results | Tab::Settings) {
                self.tab = Tab::Setup;
            }
            ui.add_space(8.0);
            ui.columns(4, |cols| {
                for (ui, (tab, name)) in cols.iter_mut().zip([(Tab::Setup, "Set up"), (Tab::View, "View"), (Tab::Results, "Results"), (Tab::Settings, "Settings")]) {
                    let button = egui::Button::selectable(self.tab == tab, RichText::new(name).size(14.0).strong());
                    if ui.add_sized([ui.available_width(), 30.0], button).clicked() {
                        self.tab = tab;
                    }
                }
            });
            ui.separator();
            scroll(ui, |ui| match self.tab {
                Tab::View => self.look_panel(ui),
                Tab::Results => self.results_tab(ui),
                Tab::Settings => self.settings_panel(ui),
                _ => self.edits(ui, frame, |s, ui, before| {
                    s.shot(ui);
                    title(ui, "Part");
                    s.part(ui);
                    title(ui, "Accuracy");
                    s.accuracy(ui);
                    title(ui, "More");
                    s.details(ui, before);
                }),
            });
        });
    }

    fn top_bar(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let c = &self.cfg;
        let round = LIBRARY.iter().find(|p| p.matches(c)).map_or("Custom projectile", |p| p.name);
        let barrel = LIBRARY.iter().filter(|p| !p.barrels.is_empty()).find_map(|p| p.barrel_in(c)).map_or(String::new(), |b| format!(", {}\"", b[0]));
        let part = c.object.as_ref().map_or("None".into(), |o| clip(&o.solid.name));
        let model = MODELS.iter().find(|m| m.0 == self.look.model).map_or("", |m| m.1);
        let buttons = [
            (Tab::Setup, "Shot", format!("{round}{barrel}")),
            (Tab::Part, "Part", part),
            (Tab::View, "View", model.into()),
            (Tab::Results, "Results", "Numbers, graphs".into()),
            (Tab::Details, "Details", "Fine tuning".into()),
            (Tab::Settings, "Settings", self.layout.name().into()),
        ];
        egui::TopBottomPanel::top("top bar").exact_height(52.0).show(ctx, |ui| {
            egui::ScrollArea::horizontal().show(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    for (tab, name, now) in buttons {
                        let mut text = egui::text::LayoutJob::default();
                        let style = |size, grey| egui::TextFormat { font_id: egui::FontId::proportional(size), color: Color32::from_gray(grey), ..Default::default() };
                        let on = self.tab == tab;
                        text.append(&format!("{name}\n"), 0.0, style(11.0, if on { 215 } else { 150 }));
                        text.append(&now, 0.0, style(14.0, 235));
                        if ui.add(egui::Button::selectable(on, text)).on_hover_text(if on { "Close" } else { "Open" }).clicked() {
                            self.tab = if on { Tab::Closed } else { tab };
                        }
                    }
                });
            });
        });
        if self.tab != Tab::Closed {
            egui::SidePanel::left("drawer").exact_width(340.0).resizable(false).show(ctx, |ui| {
                ui.add_space(8.0);
                scroll(ui, |ui| match self.tab {
                    Tab::View => self.look_panel(ui),
                    Tab::Results => self.results_tab(ui),
                    Tab::Settings => self.settings_panel(ui),
                    Tab::Part => self.edits(ui, frame, |s, ui, _| s.part(ui)),
                    Tab::Details => self.edits(ui, frame, |s, ui, before| s.details(ui, before)),
                    _ => self.edits(ui, frame, |s, ui, _| {
                        s.shot(ui);
                        title(ui, "Accuracy");
                        s.accuracy(ui);
                    }),
                });
            });
        }
    }

    /// The main numbers on the 3D view, for when the results are not open.
    pub(super) fn number_card(&self, ctx: &egui::Context, view: egui::Rect) {
        if self.layout != Layout::TopBar || self.tab == Tab::Results {
            return;
        }
        let below = if self.review.is_some() { 40.0 } else { 14.0 };
        egui::Area::new("numbers".into()).fixed_pos(view.left_top() + egui::vec2(14.0, below)).interactable(false).show(ctx, |ui| {
            egui::Frame::new().fill(Color32::from_black_alpha(150)).corner_radius(6.0).inner_margin(10.0).show(ui, |ui| {
                let (c, u) = (self.shown_ctrl(), self.units);
                egui::Grid::new("main numbers").num_columns(2).spacing([14.0, 5.0]).show(ui, |ui| {
                    let mut line = |a: &str, b: String| {
                        ui.label(RichText::new(a).weak());
                        ui.label(RichText::new(b).monospace());
                        ui.end_row();
                    };
                    line("Speed", u.text(Quantity::Speed, c.vx));
                    if self.cfg.object.is_some() {
                        line("Push on object", force(u, c.push[0]));
                    }
                    if c.steps > 0 {
                        line("Hottest gas", u.text(Quantity::Kelvin, c.max_t()));
                        line("Peak pressure", pressure(u, c.max_p()));
                    }
                });
            });
        });
    }

    /// Set-up controls go in here, so that a change restarts the run.
    fn edits(&mut self, ui: &mut Ui, frame: &eframe::Frame, f: impl FnOnce(&mut Self, &mut Ui, &Config)) {
        let before = self.cfg.clone();
        let case = self.scenario;
        f(self, ui, &before);
        self.apply_edits(before, frame);
        if self.scenario != case {
            self.load(self.scenario, frame);
        }
    }

    fn shot(&mut self, ui: &mut Ui) {
        row(ui, "Case", self.scenario.blurb(), |ui| {
            egui::ComboBox::from_id_salt("case").width(LIST).selected_text(self.scenario.name()).show_ui(ui, |ui| {
                for s in Scenario::ALL {
                    ui.selectable_value(&mut self.scenario, s, s.name()).on_hover_text(s.blurb());
                }
            });
        });
        row(ui, "Round", "", |ui| self.round_list(ui, LIST));
        if self.has_barrels() {
            row(ui, "Barrel", BARREL_INFO, |ui| self.barrel_list(ui, LIST));
        }
        if self.cfg.has_barrel() {
            row(ui, "Thread", THREAD_INFO, |ui| self.thread_list(ui, LIST));
        }
    }

    fn part(&mut self, ui: &mut Ui) {
        self.import_row(ui, Target::Object);
        if self.cfg.object.is_none() {
            ui.label(RichText::new("Or drop a file on the window.").weak());
            return;
        }
        self.part_info(ui);
        self.part_fit(ui);
        self.part_turn(ui);
        fold(ui, "Size, position, collisions", |ui| {
            self.part_scale(ui);
            self.part_position(ui);
            self.part_motion(ui);
        });
    }

    fn accuracy(&mut self, ui: &mut Ui) {
        self.quality_list(ui);
        self.cells_warning(ui);
    }

    /// What is seldom changed.
    fn details(&mut self, ui: &mut Ui, before: &Config) {
        fold(ui, "Projectile shape, mass, speed", |ui| self.projectile_details(ui));
        fold(ui, "Hot gas", |ui| self.gas_details(ui, before));
        if self.cfg.mic_origin().is_some() {
            fold(ui, "Microphones", |ui| self.mic_panel(ui));
        }
        fold(ui, "Surrounding gas", |ui| self.air_details(ui));
        fold(ui, "Workspace", |ui| {
            self.space_details(ui);
            self.space_size(ui);
        });
    }

    /// All the numbers and every graph together.
    fn results_tab(&mut self, ui: &mut Ui) {
        self.numbers(ui);
        if self.cfg.has_barrel() {
            title(ui, "Back pressure and sound");
            self.comparison(ui);
        }
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Graphs").strong().size(15.0));
            if self.bare.is_some() {
                ui.label(RichText::new("with the part").small().color(BLUE));
                ui.label(RichText::new("bare barrel").small().color(ORANGE));
            }
        });
        self.all_graphs(ui);
        if self.cfg.mic_origin().is_some() {
            self.sound_note(ui);
        }
        ui.add_space(6.0);
        self.probe_panel(ui);
    }

    /// Back pressure and sound as a table.
    fn comparison(&mut self, ui: &mut Ui) {
        self.listen();
        let u = self.units;
        if self.can_compare() {
            ui.checkbox(&mut self.compare, "Compare with a bare barrel")
                .on_hover_text("Runs the same shot without the part alongside. Takes about twice the time and memory.");
            if !self.compare {
                self.bare = None;
            }
        }
        let now = self.review.as_ref().map_or(f32::MAX, |_| self.shown_ctrl().time);
        let end = self.sim.trace.last().map_or(0.0, |t| t.time).min(now);
        let at = |s: &Sim, f: fn(&Trace) -> f32| {
            let i = s.trace.partition_point(|v| v.time <= end);
            i.checked_sub(1).map(|i| f(&s.trace[i])).filter(|p| *p >= 0.0)
        };
        let level = self.bare.as_ref().filter(|b| b.trace.last().is_some_and(|t| t.time >= 0.98 * end));
        let versus = self.can_compare() && self.compare;
        let mut rough = false;
        egui::Grid::new("comparison").num_columns(4).spacing([12.0, 5.0]).striped(true).show(ui, |ui| {
            let value = |ui: &mut Ui, v: Option<String>| _ = ui.label(RichText::new(v.unwrap_or("…".into())).monospace());
            let mut heads = vec!["", if self.cfg.object.is_some() { "With part" } else { "Now" }];
            if versus {
                heads.extend(["Bare", "Change"]);
            }
            heads.into_iter().for_each(|h| _ = ui.label(RichText::new(h).weak().small()));
            ui.end_row();
            let change = |d: f32, unit: &str| if d.round() == 0.0 { "same".into() } else { format!("{d:+.0}{unit}") };
            let places: [(&str, &str, fn(&Trace) -> f32); 2] = [
                ("Breech", "Pressure at the closed end of the barrel. The part makes no difference here until the barrel has largely emptied.", |t| t.breech),
                ("Muzzle", "Pressure beside the jet, just in front of the muzzle. Back pressure builds up here first.", |t| t.muzzle),
            ];
            for (name, info, f) in places {
                let Some(p) = at(&self.sim, f) else { continue };
                ui.label(name).on_hover_text(info);
                value(ui, Some(pressure(u, p)));
                if versus {
                    let b = level.and_then(|b| at(b, f));
                    value(ui, b.map(|b| pressure(u, b)));
                    value(ui, b.map(|b| change(100.0 * (p / b.max(1.0) - 1.0), "%")));
                }
                ui.end_row();
            }
            for m in (0..MICS).filter(|m| self.sim.cfg.pickup(*m).is_some()) {
                ui.label(self.mic_name(m));
                let [with, bare] = &self.heard.mics[m];
                let bare = bare.as_ref().map(|b| decibels(b.pulse.peak).round());
                let Some(h) = with else {
                    value(ui, None);
                    if versus {
                        value(ui, bare.map(|b| format!("{b:.0} dB")));
                    }
                    ui.end_row();
                    continue;
                };
                let mut why = Vec::new();
                if h.too_close {
                    why.push("Picked up too close to the muzzle, so it reads low. Turn on \"Wide workspace for sound\" under Microphones.");
                }
                if !h.here.complete {
                    why.push("Still building up: keep running.");
                }
                if h.in_gas {
                    why.push("In the path of the burnt gas, so not reliable.");
                }
                let d = decibels(h.pulse.peak).round();
                let text = RichText::new(format!("{d:.0} dB")).monospace();
                if why.is_empty() {
                    ui.label(text).on_hover_text(pressure(u, h.pulse.peak));
                } else {
                    rough = true;
                    ui.label(text.color(AMBER)).on_hover_text(why.join("\n"));
                }
                if versus {
                    value(ui, bare.map(|b| format!("{b:.0} dB")));
                    let less = RichText::new(bare.map_or("…".into(), |b| change(d - b, " dB"))).monospace();
                    ui.label(if why.is_empty() { less } else { less.color(AMBER) });
                }
                ui.end_row();
            }
        });
        if rough {
            ui.label(RichText::new("Amber: a rough value. Point at it to see why.").small().color(AMBER));
        }
    }

    /// Two to a row, so that they all fit without searching.
    fn all_graphs(&self, ui: &mut Ui) {
        let u = self.units;
        let mark = self.review.as_ref().map(|_| self.shown_ctrl().time);
        let named = |name: &str, q: Quantity| format!("{name} ({})", u.unit(q).name);
        let run = |name: &str, q: Quantity, f: fn(&Sample) -> f32| {
            (named(name, q), vec![(self.history.iter().map(|s| [s.t, u.shown(q, f(s))]).collect::<Vec<_>>(), BLUE)], mark)
        };
        let barrel = self.cfg.has_barrel();
        let mut graphs = vec![run("Projectile speed", Quantity::Speed, |s| s.speed)];
        graphs.push(if barrel || self.cfg.jet { run("Net push", Quantity::Force, |s| -s.drag) } else { run("Drag", Quantity::Force, |s| s.drag) });
        if self.cfg.object.is_some() {
            graphs.push(run("Push on object", Quantity::Force, |s| s.push));
            if self.cfg.obj_free {
                graphs.push(run("Object speed", Quantity::Speed, |s| s.object_speed));
            }
        }
        graphs.push(run("Hottest gas", Quantity::Kelvin, |s| s.max_t));
        if barrel {
            graphs.push((named("Breech", Quantity::AirPressure), self.gas_lines(|t| t.breech), mark));
            graphs.push((named("Muzzle", Quantity::AirPressure), self.gas_lines(|t| t.muzzle), mark));
            for m in (0..MICS).filter(|m| self.sim.cfg.pickup(*m).is_some()) {
                // Heard later than it is made, so the reviewed moment is not marked.
                graphs.push((named(&self.mic_name(m), Quantity::AirPressure), self.wave_lines(m), None));
            }
        }
        if self.look.probe {
            graphs.push(run("Probe", Quantity::Kelvin, |s| s.probe_t));
            graphs.push(run("Probe", Quantity::AirPressure, |s| s.probe_p * 1e-3));
        }
        for pair in graphs.chunks(2) {
            ui.columns(2, |cols| {
                for (ui, (name, lines, mark)) in cols.iter_mut().zip(pair) {
                    curves(ui, 56.0, name, lines, *mark);
                }
            });
        }
    }

    /// One bar with the run, the timeline and the camera.
    fn bar(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        ui.horizontal_centered(|ui| {
            let back = self.review.is_some();
            let moving = if let Some(r) = &self.review { r.playing } else { self.running };
            let name = if moving { "Pause" } else if back { "Play" } else { "Run" };
            if ui.add_sized([70.0, 28.0], egui::Button::new(RichText::new(name).strong())).on_hover_text("Space").clicked() {
                self.toggle_run();
            }
            if ui.button("Restart").clicked() {
                self.restart(frame);
            }
            if back {
                if ui.button("Back to live").clicked() {
                    self.go_live();
                }
            } else {
                let replay = ui.add_enabled(self.recorded_end() > 0.0, egui::Button::new("Replay"));
                if replay.on_hover_text("Play back what has been recorded. The left and right arrow keys step through it.").clicked() {
                    self.review_play();
                }
            }
            ui.label(RichText::new(format!("{:6.1} µs", self.shown_ctrl().time * 1e6)).monospace());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.menu_button("Save", |ui| {
                    if ui.button("Picture").clicked() {
                        self.save_picture(ui.ctx());
                    }
                    if ui.add_enabled(!self.history.is_empty(), egui::Button::new("Data (CSV)")).clicked() {
                        self.message = self.save_csv();
                    }
                });
                for (name, cam) in [("Front", Camera::FRONT), ("Top", Camera::TOP), ("Side", Camera::SIDE), ("3D", Camera::PERSPECTIVE)] {
                    if ui.button(name).clicked() {
                        self.cam = cam;
                    }
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| self.scrub(ui));
            });
        });
    }

    pub(super) fn settings_panel(&mut self, ui: &mut Ui) {
        title(ui, "Layout");
        for l in Layout::ALL {
            ui.radio_value(&mut self.layout, l, RichText::new(l.name()).strong());
            ui.indent(l.name(), |ui| ui.label(RichText::new(l.blurb()).weak()));
        }
        title(ui, "Units");
        ui.horizontal(|ui| {
            for v in Units::ALL {
                ui.radio_value(&mut self.units, v, v.name()).on_hover_text(UNITS_INFO);
            }
        });
        title(ui, "Simulation speed");
        ui.checkbox(&mut self.auto_steps, "Automatic").on_hover_text("Does as much work as keeps the window responsive.");
        if !self.auto_steps {
            ui.add(Slider::new(&mut self.steps, 1.0..=60.0).fixed_decimals(0).text("steps per frame"));
        }
        title(ui, "Replay speed");
        ui.horizontal(|ui| {
            for v in PLAY_SPEEDS {
                ui.selectable_value(&mut self.play_speed, v, format!("{v}×"));
            }
        });
        title(ui, "Timeline");
        self.timeline_memory(ui);
        ui.add_space(10.0);
        ui.separator();
        if ui.button("Back to the usual settings").on_hover_text("Everything on this page except the layout and units").clicked() {
            let usual = Settings::default();
            (self.auto_steps, self.play_speed, self.record_gb) = (true, usual.play_speed, usual.record_gb);
            self.sim.record.set_budget((self.record_gb * 1e9) as u64);
        }
        ui.label(RichText::new("Changes are saved as you make them and used the next time the program opens. They do not restart the run.").weak());
        ui.add_space(6.0);
        let info = format!("{:.0} fps, {:.1} million cells, {:.0} MB of graphics memory", 1000.0 / self.frame_ms, self.sim.cell_count() as f32 / 1e6, self.sim.memory_mb() + self.sim.record.memory() as f32 / 1e6);
        ui.label(RichText::new(info).weak().small());
    }

    /// Write the settings file when something in it has changed.
    fn keep_settings(&mut self, ctx: &egui::Context) {
        let now = Settings {
            layout: self.layout,
            units: self.units,
            play_speed: self.play_speed,
            steps: (!self.auto_steps).then_some(self.steps.round()),
            record_gb: self.record_gb,
        };
        // Not at every step of a slider being dragged.
        if now == self.saved || ctx.input(|i| i.pointer.any_down()) {
            return;
        }
        self.saved = now;
        let done = settings_file().ok_or_else(|| "unknown folder".to_string()).and_then(|f| std::fs::write(f, now.to_text()).map_err(|e| e.to_string()));
        if let Err(e) = done {
            self.message = format!("The settings could not be saved: {e}");
        }
    }
}
