//! Pieces of the panels that every layout uses.

use super::*;

impl App {
    pub(super) fn quality_list(&mut self, ui: &mut Ui) {
        let c = &mut self.cfg;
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
    }

    pub(super) fn round_list(&mut self, ui: &mut Ui, width: f32) {
        let u = self.units;
        let c = &mut self.cfg;
            let current = LIBRARY.iter().find(|p| p.matches(c)).map_or("Custom projectile", |p| p.name);
            egui::ComboBox::from_id_salt("library").width(width).height(420.0).selected_text(current).show_ui(ui, |ui| {
                for p in &LIBRARY {
                    let info = format!("{}, {}, {}", u.text_to(Quantity::Length, p.mm, if u == Units::Metric { 2 } else { 3 }), u.text(Quantity::Mass, p.grams), u.text(Quantity::Speed, p.speed));
                    if ui.selectable_label(p.name == current, p.name).on_hover_text(info).clicked() {
                        p.apply(c);
                    }
                }
            });
    }

    /// Whether this round has barrels to choose from.
    pub(super) fn has_barrels(&self) -> bool {
        LIBRARY.iter().any(|p| !p.barrels.is_empty() && p.barrel_in(&self.cfg).is_some())
    }

    pub(super) fn barrel_list(&mut self, ui: &mut Ui, width: f32) {
        let u = self.units;
        let c = &mut self.cfg;
        let Some((p, now)) = LIBRARY.iter().find_map(|p| Some((p, p.barrel_in(c)?))) else { return };
                egui::ComboBox::from_id_salt("barrel length").width(width).selected_text(barrel_name(u, now[0])).show_ui(ui, |ui| {
                    for &b in p.barrels {
                        if ui.selectable_label(b == now, barrel_name(u, b[0])).on_hover_text(u.text(Quantity::Speed, b[1])).clicked() {
                            p.apply_barrel(c, b);
                        }
                    }
                });
    }

    pub(super) fn thread_list(&mut self, ui: &mut Ui, width: f32) {
        let u = self.units;
        let c = &mut self.cfg;
                let round = LIBRARY.iter().find(|p| p.matches(c)).map_or(&[][..], |p| p.threads);
                egui::ComboBox::from_id_salt("thread").width(width).selected_text(c.thread.map_or("None", |t| t.name)).show_ui(ui, |ui| {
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
    }

    pub(super) fn projectile_details(&mut self, ui: &mut Ui) {
        let u = self.units;
        let c = &mut self.cfg;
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
    }

    pub(super) fn gas_details(&mut self, ui: &mut Ui, before: &Config) {
        let u = self.units;
        let c = &mut self.cfg;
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
    }

    pub(super) fn air_details(&mut self, ui: &mut Ui) {
        let u = self.units;
        let c = &mut self.cfg;
        ui.add(slider(u, Quantity::AirPressure, &mut c.amb_kpa, 5.0..=1000.0).logarithmic(true).text("Pressure"));
        ui.add(slider(u, Quantity::Celsius, &mut c.amb_c, -80.0..=200.0).text("Temperature"));
        ui.add(Slider::new(&mut c.amb_molar, 4.0..=80.0).suffix(" g/mol").text("Molar mass"));
        ui.add(Slider::new(&mut c.gamma, 1.1..=1.67).text("Heat capacity ratio"))
            .on_hover_text("Air 1.40. The hot gas has its own.");
    }

    pub(super) fn space_details(&mut self, ui: &mut Ui) {
        let c = &mut self.cfg;
        ui.add(Slider::new(&mut c.domain_cal, 6.0..=40.0).clamping(egui::SliderClamping::Edits).suffix(" ×").text("Length (diameters)"));
        ui.add(Slider::new(&mut c.start, 0.15..=0.85).clamping(egui::SliderClamping::Edits).text("Projectile start"));
        self.timeline_memory(ui);
        let c = &mut self.cfg;
        ui.checkbox(&mut c.follow, "Workspace moves with the projectile");
        ui.checkbox(&mut c.ground, "Solid ground (reflects blast)");
        ui.add(Slider::new(&mut c.turbulence, 0.0..=0.3).text("Turbulent mixing"));
        ui.add(Slider::new(&mut c.cfl, 0.2..=0.9).text("Time-step factor"));
    }

    pub(super) fn timeline_memory(&mut self, ui: &mut Ui) {
        if self.record_gb > 0.0 && self.sim.record.capacity() < 4 {
            ui.label(RichText::new("The timeline is off: this grid needs more timeline memory.").color(Color32::from_rgb(240, 190, 90)));
        }
        if ui.add(Slider::new(&mut self.record_gb, 0.0..=4.0).custom_formatter(two_decimals).suffix(" GB").text("Timeline memory"))
            .on_hover_text("Graphics memory for reviewing a run. More gives finer steps. Does not affect the simulation.")
            .changed()
        {
            self.sim.record.set_budget((self.record_gb * 1e9) as u64);
        }
    }

    pub(super) fn space_size(&self, ui: &mut Ui) {
        let u = self.units;
        let c = &self.cfg;
        ui.label(RichText::new(format!("Workspace {}", dims(u, c.size()))).weak());
        ui.label(RichText::new(format!("{:.1} cells across the projectile", c.cells_across())).weak());
    }

    pub(super) fn cells_warning(&self, ui: &mut Ui) {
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
    }

    pub(super) fn part_info(&mut self, ui: &mut Ui) {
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
    }

    pub(super) fn part_scale(&mut self, ui: &mut Ui) {
        let c = &mut self.cfg;
        let near_face = c.object_box()[0][0];
        if scale_row(ui, "object units", &mut c.obj_scale) {
            c.obj_mass_g = c.object_steel_grams().max(0.01);
            // Grow away from the projectile, not into it.
            c.obj_mm[0] += (near_face - c.object_box()[0][0]) * 1e3;
        }
    }

    pub(super) fn part_fit(&mut self, ui: &mut Ui) {
        let u = self.units;
        let c = &mut self.cfg;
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
    }

    pub(super) fn part_position(&mut self, ui: &mut Ui) {
        let u = self.units;
        let c = &mut self.cfg;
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
    }

    pub(super) fn part_turn(&mut self, ui: &mut Ui) {
        let c = &mut self.cfg;
        if let Some(o) = &mut c.object {
            turn_row(ui, o);
        }
    }

    pub(super) fn part_motion(&mut self, ui: &mut Ui) {
        let u = self.units;
        let c = &mut self.cfg;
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

    /// Refit the workspace if needed and restart, when something was changed.
    pub(super) fn apply_edits(&mut self, before: Config, frame: &eframe::Frame) {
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

    pub(super) fn view_details(&mut self, ui: &mut Ui) {
        let u = self.units;
        let l = &mut self.look;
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

    pub(super) fn numbers(&self, ui: &mut Ui) {
        let c = self.shown_ctrl();
        let u = self.units;
        let (force, pressure) = (|n| force(u, n), |p| pressure(u, p));
        let cs = self.cfg.sound_speed();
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
    }

    pub(super) fn probe_panel(&mut self, ui: &mut Ui) {
        let (c, u) = (self.shown_ctrl(), self.units);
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
            ui.label(RichText::new(format!("{}   {}   {}", u.text(Quantity::Kelvin, c.probe_t), pressure(u, c.probe_p), u.text_to(Quantity::Speed, c.probe_v, 0))).monospace());
            ui.label(RichText::new(format!("{:.0}% hot gas", 100.0 * c.probe_y)).monospace());
        }
    }

    /// A barrel pressure over time, for the run and the bare barrel if there is one.
    pub(super) fn gas_lines(&self, f: fn(&Trace) -> f32) -> Vec<(Vec<[f32; 2]>, Color32)> {
        let kpa = |s: &Sim| s.pressures(f).into_iter().map(|[t, p]| [t, self.units.shown(Quantity::AirPressure, p * 1e-3)]).collect::<Vec<_>>();
        let mut lines = vec![(kpa(&self.sim), BLUE)];
        lines.extend(self.bare.as_ref().map(|b| (kpa(b), ORANGE)));
        lines
    }

    /// The sound wave at a microphone, likewise.
    pub(super) fn wave_lines(&self, m: usize) -> Vec<(Vec<[f32; 2]>, Color32)> {
        let u = self.units;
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
        lines
    }

    pub(super) fn sound_note(&self, ui: &mut Ui) {
        ui.label(RichText::new("Peak levels, estimated for open air without ground, walls or bullet crack.").weak().small())
            .on_hover_text("The blast is recorded inside the workspace and carried outwards by the way shock waves spread and weaken. For bare 5.56 and 7.62 NATO barrels this comes within about 4 dB of published levels one metre to the side. How a part changes the level has not been checked against measurements, so use it to compare designs. Behind the shooter it is rougher still.");
    }

    /// The bar that is dragged to look back.
    pub(super) fn scrub(&mut self, ui: &mut Ui) {
        let end = self.recorded_end();
        let ready = end > 0.0;
        let shown = self.shown_ctrl().time;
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
    }
}
