//! What the user sets up: projectile, gases, domain. Everything in here is plain
//! data; `to_params` turns it into the numbers the GPU solver needs.

use bytemuck::{Pod, Zeroable};

use crate::import::Import;

pub const R_UNIVERSAL: f32 = 8.314_463;
pub const MAX_PTS: usize = 32;
const STEEL_G_MM3: f32 = 7.85e-3;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Shape {
    Bullet,
    RoundNose,
    Sphere,
    Cone,
    Cylinder,
    /// Read from an STL or STEP file.
    Imported,
}

impl Shape {
    pub const ALL: [Shape; 5] = [Shape::Bullet, Shape::RoundNose, Shape::Sphere, Shape::Cone, Shape::Cylinder];
    pub fn name(self) -> &'static str {
        match self {
            Shape::Bullet => "Pointed bullet (boat-tail)",
            Shape::RoundNose => "Round nose",
            Shape::Sphere => "Sphere",
            Shape::Cone => "Cone",
            Shape::Cylinder => "Flat cylinder",
            Shape::Imported => "Imported shape",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Charge {
    None,
    /// Hot gas sealed in the barrel behind the projectile.
    Barrel,
    /// Ball of hot gas in the flight path.
    Fireball,
    /// Left half of the domain (shock-tube, used by the tests).
    HalfSpace,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Quality {
    Low,
    Medium,
    High,
    Ultra,
    Extreme,
    Maximum,
}

impl Quality {
    pub const ALL: [Quality; 6] =
        [Quality::Low, Quality::Medium, Quality::High, Quality::Ultra, Quality::Extreme, Quality::Maximum];
    pub fn dims(self) -> [u32; 3] {
        match self {
            Quality::Low => [128, 64, 64],
            Quality::Medium => [192, 96, 96],
            Quality::High => [256, 128, 128],
            Quality::Ultra => [320, 160, 160],
            Quality::Extreme => [448, 224, 224],
            Quality::Maximum => [512, 256, 256],
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Quality::Low => "Low",
            Quality::Medium => "Medium",
            Quality::High => "High",
            Quality::Ultra => "Ultra",
            Quality::Extreme => "Extreme",
            Quality::Maximum => "Maximum",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Scenario {
    Flight,
    Muzzle,
    Fireball,
    Rocket,
    Sphere,
}

impl Scenario {
    pub const ALL: [Scenario; 5] =
        [Scenario::Muzzle, Scenario::Flight, Scenario::Fireball, Scenario::Rocket, Scenario::Sphere];
    pub fn name(self) -> &'static str {
        match self {
            Scenario::Muzzle => "Muzzle blast",
            Scenario::Flight => "Supersonic bullet",
            Scenario::Fireball => "Through a fireball",
            Scenario::Rocket => "Rocket exhaust",
            Scenario::Sphere => "Supersonic sphere",
        }
    }
    pub fn blurb(self) -> &'static str {
        match self {
            Scenario::Muzzle => "Hot, high-pressure gas drives a projectile down a barrel, then bursts out behind it, expanding and cooling.",
            Scenario::Flight => "A bullet in still air. Air heats where it is compressed at the nose and cools where it expands around the tail.",
            Scenario::Fireball => "A projectile meets an expanding ball of burnt gas.",
            Scenario::Rocket => "A projectile with a motor: hot exhaust leaves the base and mixes with the wake.",
            Scenario::Sphere => "A ball at Mach 2 with a detached bow shock. Its drag coefficient should settle near 1.0.",
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Config {
    // Projectile
    pub shape: Shape,
    pub calibre_mm: f32,
    pub length_cal: f32,
    /// Nose and boat-tail lengths, and flat tip width, in diameters.
    pub nose_cal: f32,
    pub tail_cal: f32,
    pub tip: f32,
    /// Used when `shape` is `Imported`.
    pub body: Option<Import>,
    pub mass_g: f32,
    pub speed: f32,
    pub aoa_deg: f32,
    pub forces: bool,
    /// Starting position of the projectile's centre, as a fraction of the domain length.
    pub start: f32,
    // Surrounding gas
    pub amb_kpa: f32,
    pub amb_c: f32,
    pub amb_molar: f32,
    pub gamma: f32,
    // Hot gas
    pub charge: Charge,
    pub gas_mpa: f32,
    pub gas_k: f32,
    pub gas_molar: f32,
    /// Heat capacity ratio of the hot gas.
    pub gas_gamma: f32,
    /// Space taken up by the molecules of the hot gas, cm³/g.
    pub gas_covolume: f32,
    pub fireball_cal: f32,
    pub fireball_at: f32,
    pub radiation: f32,
    pub barrel_end: f32, // fraction of the domain, used with Charge::Barrel
    /// Length of the gas behind the bullet as it nears the muzzle, mm of bore, the case
    /// included. What does not fit in the workspace is simulated in one dimension. With 0
    /// the barrel is only as long as drawn.
    pub gas_length_mm: f32,
    /// Thread on the end of the barrel.
    pub thread: Option<Thread>,
    pub jet: bool,
    pub jet_mpa: f32,
    pub jet_mach: f32,
    // Imported object in the flow
    pub object: Option<Import>,
    /// Size relative to the file read as millimetres; 1 is true size.
    pub obj_scale: f32,
    /// Centre in mm from where the projectile's centre starts: ahead (x), up (y), across (z).
    pub obj_mm: [f32; 3],
    /// Pushed around by gas and impacts; otherwise fixed in place.
    pub obj_free: bool,
    pub obj_mass_g: f32,
    pub collide: bool,
    pub bounce: f32,
    // Domain
    pub quality: Quality,
    pub dims_override: Option<[u32; 3]>,
    pub domain_cal: f32,
    /// Height and width of the workspace as a share of its length. Long parts get a slimmer
    /// one, which leaves smaller cells for the same number.
    pub slim: f32,
    pub follow: bool,
    pub ground: bool,
    // Numerics
    pub cfl: f32,
    pub turbulence: f32,
    /// Remove the projectile entirely (used by the tests).
    pub no_body: bool,
    /// Microphones: mm from the muzzle (or the fireball): ahead (x), up (y), across (z).
    pub mics: [Option<[f32; 3]>; MICS],
    /// Workspace wide enough to pick up the blast away from the muzzle.
    pub sound_room: bool,
}

pub const MICS: usize = 4;
/// Most cells for the part of the barrel behind the workspace.
pub const COLUMN: usize = 256;
/// Ear to breech, and arm's length to a pistol's muzzle, roughly, mm.
const EAR_BEHIND_BREECH: f32 = 200.0;
const EAR_BEHIND_PISTOL: f32 = 650.0;

/// Where in the workspace a microphone's sound is picked up, and how far it still has to go.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Pickup {
    /// Position in the workspace, m.
    pub at: [f32; 3],
    /// Distances from the source of the blast to there and to the microphone, m.
    pub near: f32,
    pub far: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            shape: Shape::Bullet,
            calibre_mm: 7.62,
            length_cal: 4.0,
            nose_cal: 2.1,
            tail_cal: 0.6,
            tip: 0.08,
            body: None,
            mass_g: 9.5,
            speed: 820.0,
            aoa_deg: 0.0,
            forces: true,
            start: 0.55,
            amb_kpa: 101.325,
            amb_c: 15.0,
            amb_molar: 28.97,
            gamma: 1.4,
            charge: Charge::None,
            gas_mpa: 30.0,
            gas_k: 2000.0,
            gas_molar: 24.0,
            gas_gamma: 1.24,
            gas_covolume: 1.0,
            fireball_cal: 1.5,
            fireball_at: 0.6,
            radiation: 2.0,
            barrel_end: 0.45,
            gas_length_mm: 0.0,
            thread: None,
            jet: false,
            jet_mpa: 0.5,
            jet_mach: 2.0,
            object: None,
            obj_scale: 1.0,
            obj_mm: [30.0, 0.0, 0.0],
            obj_free: false,
            obj_mass_g: 100.0,
            collide: true,
            bounce: 0.2,
            quality: Quality::Medium,
            dims_override: None,
            domain_cal: 14.0,
            slim: 0.5,
            follow: true,
            ground: false,
            cfl: 0.6,
            turbulence: 0.15,
            no_body: false,
            mics: [Some([-760.0, 60.0, 0.0]), Some([0.0, 0.0, -1000.0]), None, None],
            sound_room: false,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Params {
    pub dims: [u32; 4],
    pub grid: [f32; 4],
    pub amb: [f32; 4],
    pub gas: [f32; 4],
    pub charge: [f32; 4],
    pub body: [f32; 4],
    pub body2: [f32; 4],
    pub barrel: [f32; 4],
    pub jet: [f32; 4],
    pub follow: [f32; 4],
    pub probe: [u32; 4],
    pub pts: [[f32; 4]; MAX_PTS],
    pub body_mesh: MeshSlot,
    pub obj_mesh: MeshSlot,
    pub obj: [f32; 4],
    pub hit: [f32; 4],
    pub column: [f32; 4],
    pub thread: [f32; 4],
    pub mics: [[f32; 4]; MICS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MeshSlot {
    pub rows: [[f32; 4]; 3],
    pub off: [f32; 4],
}

impl MeshSlot {
    /// `scale` is metres per millimetre of the file; `tilt` is a further turn about z.
    /// `recentre` holds the rotated bounding box in place; otherwise the part turns about
    /// its own centre.
    fn new(i: Option<&Import>, scale: f32, tilt: f32, recentre: bool) -> Self {
        let Some(i) = i else { return Self::zeroed() };
        let m = i.matrix();
        let (s, c) = tilt.sin_cos();
        let t = [
            std::array::from_fn::<f32, 3, _>(|k| c * m[0][k] - s * m[1][k]),
            std::array::from_fn(|k| s * m[0][k] + c * m[1][k]),
            m[2],
        ];
        // The transpose turns workspace directions back into file directions.
        let row = |a: usize, w: f32| [t[0][a], t[1][a], t[2][a], w];
        let shift = if recentre { i.centre } else { [0.0; 3] };
        let off = |a: usize| m[0][a] * shift[0] + m[1][a] * shift[1] + m[2][a] * shift[2];
        Self { rows: [row(0, scale), row(1, i.solid.voxel), row(2, 1.0)], off: [off(0), off(1), off(2), 0.0] }
    }
}

/// A real projectile. Mass and muzzle speed are nominal published values; lengths and
/// nose shapes of the bullets are approximate.
pub struct Projectile {
    pub name: &'static str,
    pub shape: Shape,
    pub mm: f32,
    pub length_mm: f32,
    pub grams: f32,
    pub speed: f32,
    /// Nose length, boat-tail length and flat tip width, in diameters.
    pub form: [f32; 3],
    /// Usual barrel length in inches, powder charge in g, and free space in the case behind
    /// the seated bullet in cm³. Round figures, used only to estimate the muzzle gas.
    pub load: [f32; 3],
    /// Barrels to choose from: length in inches and muzzle speed. Empty: only the usual one.
    pub barrels: &'static [[f32; 2]],
    /// Muzzle threads found on such barrels, the most common first.
    pub threads: &'static [Thread],
    /// How much of the powder has burnt after the bullet has gone `x` calibres:
    /// `burn[0] * x / (x + burn[1])`, at most all of it.
    burn: [f32; 2],
}

/// A muzzle thread.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Thread {
    pub name: &'static str,
    /// Outside diameter and pitch, mm.
    pub major: f32,
    pub pitch: f32,
    pub left_hand: bool,
}

const fn inch(name: &'static str, major: f32, per_inch: f32) -> Thread {
    Thread { name, major: major * 25.4, pitch: 25.4 / per_inch, left_hand: false }
}
const fn metric(name: &'static str, major: f32, pitch: f32, left_hand: bool) -> Thread {
    Thread { name, major, pitch, left_hand }
}
pub const HALF_28: Thread = inch("1/2-28", 0.5, 28.0);
pub const HALF_36: Thread = inch("1/2-36", 0.5, 36.0);
pub const FIVE_EIGHTHS_24: Thread = inch("5/8-24", 0.625, 24.0);
pub const THREE_QUARTERS_24: Thread = inch("3/4-24", 0.75, 24.0);
pub const M13_5_LH: Thread = metric("M13.5x1 LH", 13.5, 1.0, true);
pub const M14_LH: Thread = metric("M14x1 LH", 14.0, 1.0, true);
pub const THREADS: [Thread; 6] = [HALF_28, HALF_36, M13_5_LH, M14_LH, FIVE_EIGHTHS_24, THREE_QUARTERS_24];

/// Length of the threaded end, and the least radius of the barrel behind it, mm.
pub const THREAD_LENGTH: f32 = 15.0;
const BARREL_RADIUS: f32 = 9.5;

impl Thread {
    /// Radius to the bottom of the grooves, mm.
    fn root(&self) -> f32 {
        0.5 * self.major - 0.61 * self.pitch
    }
}

// Speeds follow published chronograph tests, shifted to agree with the nominal speed from
// the usual barrel. README.md lists the sources and which lengths are filled in.
const B556: &[[f32; 2]] = &[[10.3, 790.0], [11.5, 820.0], [14.5, 878.0], [16.0, 905.0], [18.0, 925.0], [20.0, 940.0]];
const B65: &[[f32; 2]] = &[[16.0, 770.0], [18.0, 784.0], [20.0, 798.0], [22.0, 811.0], [24.0, 825.0], [26.0, 839.0]];
const B300: &[[f32; 2]] = &[[7.5, 550.0], [10.5, 622.0], [16.0, 675.0]];
const B300_SUB: &[[f32; 2]] = &[[7.5, 287.0], [10.5, 306.0], [16.0, 308.0]];
const B762X39: &[[f32; 2]] = &[[10.5, 673.0], [12.5, 689.0], [16.3, 715.0], [20.0, 729.0]];
const B762: &[[f32; 2]] = &[[12.5, 762.0], [16.0, 799.0], [18.0, 821.0], [20.0, 840.0], [22.0, 850.0], [24.0, 872.0]];

/// Fast powder: all burnt in any of these barrels.
const FAST: [f32; 2] = [1.0, 0.0];
/// Fitted to muzzle pressures measured with M855 in barrels from 24 down to 7 inches.
const BURN_556: [f32; 2] = [0.835, 16.3];
/// Rifle powders without such measurements: the same fall-off in short barrels, all burnt
/// in the usual one.
const fn rifle(usual_travel: f32) -> [f32; 2] {
    [1.0 + BURN_556[1] / usual_travel, BURN_556[1]]
}

/// Flame temperature (K), energy (J/g), heat capacity ratio and covolume (cm³/g) of a
/// typical rifle powder, and the share of the energy lost to the barrel as heat (assumed).
const POWDER: [f32; 4] = [2928.0, 1019.0, 1.244, 1.022];
const HEAT_LOSS: f32 = 0.2;

#[rustfmt::skip]
pub const LIBRARY: [Projectile; 10] = {
    use Shape::*;
    const fn p(name: &'static str, shape: Shape, mm: f32, length_mm: f32, grams: f32, speed: f32, form: [f32; 3], load: [f32; 3], barrels: &'static [[f32; 2]], burn: [f32; 2], threads: &'static [Thread]) -> Projectile {
        Projectile { name, shape, mm, length_mm, grams, speed, form, load, barrels, burn, threads }
    }
    [
        p(".22 LR, 40 gr",                     RoundNose,  5.7,  11.7,     2.6,   330.0, [0.9, 0.0, 0.0], [16.0, 0.08, 0.2], &[], FAST, &[HALF_28]),
        p("9 mm NATO M882, 124 gr",            RoundNose,  9.017, 15.0,    8.04,  375.0, [0.9, 0.0, 0.0], [5.0, 0.39, 0.6], &[], FAST, &[HALF_28, HALF_36, M13_5_LH]),
        p("9 mm subsonic, 147 gr FMJ",         RoundNose,  9.017, 17.2,    9.53,  302.0, [1.0, 0.0, 0.0], [5.0, 0.23, 0.5], &[], FAST, &[HALF_28, HALF_36, M13_5_LH]),
        p(".357 Magnum, 158 gr soft point",    Bullet,     9.07, 17.5,    10.24,  376.0, [0.8, 0.0, 0.5], [4.0, 0.5, 1.3], &[], FAST, &[FIVE_EIGHTHS_24, HALF_28]),
        p("5.56 NATO M855, 62 gr",             Bullet,     5.70, 23.0,     4.02,  940.0, [2.0, 0.45, 0.1], [20.0, 1.7, 1.7], B556, BURN_556, &[HALF_28]),
        p("6.5 Creedmoor, 140 gr match",       Bullet,     6.71, 35.0,     9.07,  825.0, [2.9, 0.65, 0.06], [24.0, 2.7, 3.1], B65, rifle(84.0), &[FIVE_EIGHTHS_24, THREE_QUARTERS_24]),
        p("300 Blackout supersonic, 125 gr",   Bullet,     7.82, 25.0,     8.10,  675.0, [1.9, 0.0, 0.12], [16.0, 1.2, 1.4], B300, FAST, &[FIVE_EIGHTHS_24]),
        p("300 Blackout subsonic, 220 gr",     Bullet,     7.82, 37.7,    14.26,  308.0, [2.1, 0.55, 0.1], [16.0, 0.65, 0.9], B300_SUB, FAST, &[FIVE_EIGHTHS_24]),
        p("7.62x39 M43, 123 gr",               Bullet,     7.90, 26.8,     7.97,  715.0, [1.8, 0.5, 0.1], [16.3, 1.6, 2.0], B762X39, rifle(50.0), &[M14_LH, FIVE_EIGHTHS_24]),
        p("7.62 NATO M80, 147 gr",             Bullet,     7.82, 29.0,     9.53,  850.0, [2.0, 0.55, 0.08], [22.0, 3.0, 3.3], B762, rifle(67.0), &[FIVE_EIGHTHS_24]),
    ]
};

impl Projectile {
    pub fn matches(&self, c: &Config) -> bool {
        self.barrel_in(c).is_some()
    }
    /// The usual barrel: length in inches and muzzle speed.
    pub fn usual(&self) -> [f32; 2] {
        [self.load[0], self.speed]
    }
    /// The barrel `c` is set up for, when `c` is this round. Its speed tells which one.
    pub fn barrel_in(&self, c: &Config) -> Option<[f32; 2]> {
        let usual = [self.usual()];
        let all = if self.barrels.is_empty() { &usual[..] } else { self.barrels };
        all.iter().copied().find(|b| self.fits(c, b[1]))
    }
    fn fits(&self, c: &Config, speed: f32) -> bool {
        let near = |a: f32, b: f32| (a - b).abs() <= 1e-3 * b.abs().max(1e-3);
        let long = |on: bool, a, b| !on || near(a, b);
        let ogive = self.shape == Shape::Bullet;
        self.shape == c.shape
            && near(c.calibre_mm, self.mm)
            && near(c.mass_g, self.grams)
            && near(c.speed, speed)
            && long(self.shape != Shape::Sphere, c.length_cal, self.length_mm / self.mm)
            && long(self.shape != Shape::Sphere, c.nose_cal, self.form[0])
            && long(ogive, c.tail_cal, self.form[1])
            && long(ogive, c.tip, self.form[2])
    }
    /// Pressure (MPa) and temperature (K) of the powder gas as the bullet reaches the
    /// muzzle of a barrel (inches, speed): the energy of the powder burnt so far, less what
    /// the bullet, the moving gas and the barrel took, spread over the case and the bore.
    pub fn muzzle_gas(&self, [inches, speed]: [f32; 2]) -> [f32; 2] {
        let [_, charge, space] = self.load;
        let [flame, force, gamma, covolume] = POWDER;
        // Barrels are measured from the breech, so the case takes up some of the length.
        let travel = inches * 25.4 - space / self.bore_cm2() * 10.0 * 0.5;
        let calibres = travel / self.mm;
        let burnt = (self.burn[0] * calibres / (calibres + self.burn[1])).min(1.0);
        let total = burnt * charge * force / (gamma - 1.0);
        let moving = 0.5 * (self.grams + charge / 3.0) * 1e-3 * speed * speed;
        let left = total * (1.0 - HEAT_LOSS) - moving;
        // Powder still unburnt takes up about as much room as its gas molecules would.
        let volume = space + self.bore_cm2() * travel * 0.1 - charge * covolume;
        [(gamma - 1.0) * left / volume, flame * left / total]
    }
    fn bore_cm2(&self) -> f32 {
        std::f32::consts::PI * (0.1 * self.mm).powi(2) / 4.0
    }
    pub fn apply_gas(&self, c: &mut Config, barrel: [f32; 2]) {
        let [mpa, k] = self.muzzle_gas(barrel);
        let [inches, _] = barrel;
        c.gas_length_mm = (inches * 25.4 + 0.5 * self.load[2] / self.bore_cm2() * 10.0).round();
        (c.gas_mpa, c.gas_k) = ((mpa * 10.0).round() / 10.0, (k / 10.0).round() * 10.0);
    }
    /// Muzzle speed of this barrel and, when there is a barrel in the case, its gas.
    pub fn apply_barrel(&self, c: &mut Config, barrel: [f32; 2]) {
        c.speed = barrel[1];
        if c.has_barrel() {
            self.apply_gas(c, barrel);
        }
        // The first microphone is the shooter's ear, unless it was moved elsewhere.
        if let Some([x, ..]) = c.mics[0].as_mut().filter(|m| m[0] < 0.0) {
            *x = if barrel[0] < 6.0 { -EAR_BEHIND_PISTOL } else { -(barrel[0] * 25.4 + EAR_BEHIND_BREECH) };
        }
    }
    pub fn apply(&self, c: &mut Config) {
        c.thread = self.threads.first().copied();
        self.apply_barrel(c, self.usual());
        c.shape = self.shape;
        c.calibre_mm = self.mm;
        c.length_cal = self.length_mm / self.mm;
        c.mass_g = self.grams;
        [c.nose_cal, c.tail_cal, c.tip] = self.form;
    }
}

impl Config {
    pub fn preset(s: Scenario) -> Self {
        let d = Self::default();
        match s {
            Scenario::Flight => d,
            Scenario::Muzzle => Self {
                charge: Charge::Barrel,
                gas_length_mm: 550.0,
                thread: Some(FIVE_EIGHTHS_24),
                gas_k: 1500.0,
                speed: 600.0,
                domain_cal: 18.0,
                start: 0.28,
                follow: false,
                ..d
            },
            Scenario::Fireball => Self {
                charge: Charge::Fireball,
                gas_mpa: 1.5,
                gas_k: 2500.0,
                start: 0.16,
                domain_cal: 16.0,
                fireball_at: 0.62,
                follow: false,
                ..d
            },
            Scenario::Rocket => Self {
                shape: Shape::RoundNose,
                nose_cal: 0.5,
                calibre_mm: 70.0,
                length_cal: 4.0,
                mass_g: 6000.0,
                speed: 500.0,
                jet: true,
                start: 0.72,
                domain_cal: 16.0,
                gas_k: 1800.0,
                ..d
            },
            Scenario::Sphere => Self {
                shape: Shape::Sphere,
                calibre_mm: 20.0,
                mass_g: 33.0,
                speed: 680.0,
                forces: false,
                start: 0.45,
                domain_cal: 8.0,
                ..d
            },
        }
    }

    /// The part of the barrel behind the workspace: number of cells and their length, m.
    pub fn column(&self) -> Option<(usize, f32)> {
        if !self.has_barrel() {
            return None;
        }
        let dx = self.dx();
        let drawn = self.start_x() - 0.5 * self.length() - self.barrel_wall(dx) - 2.0 * dx;
        let rest = self.gas_length_mm * 1e-3 - drawn;
        // Longer than the cells of the workspace, so that the time step suits both.
        let n = ((rest / (1.5 * dx)) as usize).min(COLUMN);
        (n >= 8).then(|| (n, rest / n as f32))
    }
    /// Contents of those cells at the start: density, momentum and energy.
    pub fn column_start(&self) -> Vec<[f32; 4]> {
        let Some((n, h)) = self.column() else { return Vec::new() };
        let p = self.gas_mpa * 1e6;
        let rho = self.gas_rho(p);
        let e = p * (1.0 - rho * self.gas_covolume * 1e-3).max(0.2) / (self.gas_gamma - 1.0);
        let whole = self.gas_length_mm * 1e-3;
        (0..n)
            .map(|i| {
                let u = self.speed * (i as f32 + 0.5) * h / whole;
                [rho, rho * u, e + 0.5 * rho * u * u, 0.0]
            })
            .collect()
    }
    /// Where microphone positions are measured from, m: the muzzle or the fireball.
    pub fn mic_origin(&self) -> Option<[f32; 3]> {
        let s = self.size();
        match self.charge {
            Charge::Barrel => Some([self.barrel_end * s[0], 0.5 * s[1], 0.5 * s[2]]),
            Charge::Fireball => Some([self.fireball_at * s[0], 0.5 * s[1], 0.5 * s[2]]),
            _ => None,
        }
    }
    /// Where the blast spreads from: the muzzle, or the front of a part the bullet passes
    /// through on leaving it.
    pub fn blast_source(&self) -> Option<[f32; 3]> {
        let mut o = self.mic_origin()?;
        if self.object.is_some() && self.has_barrel() {
            let [lo, hi] = self.object_box();
            let ahead = lo[0] < o[0] + 2.0 * self.calibre() && hi[0] > o[0];
            if ahead && (1..3).all(|a| lo[a] < o[a] && hi[a] > o[a]) {
                o[0] = hi[0];
            }
        }
        Some(o)
    }
    pub fn pickup(&self, mic: usize) -> Option<Pickup> {
        // A workspace that moves along leaves the place behind.
        let (from, source, m) = (self.mic_origin()?, self.blast_source()?, self.mics[mic]?);
        if self.follow && !self.no_body {
            return None;
        }
        let v: [f32; 3] = std::array::from_fn(|a| from[a] + m[a] * 1e-3 - source[a]);
        let far = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if far < 1e-4 {
            return None;
        }
        let (size, edge) = (self.size(), 3.0 * self.dx());
        let inside = (0..3).all(|a| { let p = source[a] + v[a]; p > edge && p < size[a] - edge });
        if inside {
            return Some(Pickup { at: std::array::from_fn(|a| source[a] + v[a]), near: far, far });
        }
        let mut d = v.map(|x| x / far);
        // Straight back the barrel is in the way: listen beside it, 35 degrees off.
        let (sin, cos) = 35f32.to_radians().sin_cos();
        if self.has_barrel() && -d[0] > cos {
            let side = d[1].hypot(d[2]);
            let out = if side > 1e-6 { [d[1] / side, d[2] / side] } else { [1.0, 0.0] };
            d = [-cos, sin * out[0], sin * out[1]];
        }
        let room = |a: usize| if d[a] > 1e-6 { (size[a] - edge - source[a]) / d[a] } else if d[a] < -1e-6 { (edge - source[a]) / d[a] } else { f32::MAX };
        let near = (0..3).map(room).fold(far, f32::min);
        (near > 0.0).then(|| Pickup { at: std::array::from_fn(|a| source[a] + d[a] * near), near, far })
    }
    /// The same case without the imported part, in the very same workspace.
    pub fn bare(&self) -> Config {
        Config { object: None, dims_override: Some(self.dims()), ..self.clone() }
    }
    pub fn dims(&self) -> [u32; 3] {
        self.dims_override.unwrap_or_else(|| self.dims_at(self.quality))
    }
    /// Cells along each side for a grid setting: about the same number whatever the proportions.
    pub fn dims_at(&self, q: Quality) -> [u32; 3] {
        let [x, y, z] = q.dims();
        if self.slim >= 0.5 {
            return [x, y, z];
        }
        let long = ((x * y * z) as f32 / (self.slim * self.slim)).cbrt();
        let long = (long / 32.0).floor().max(1.0) * 32.0;
        let side = ((long * self.slim / 8.0).ceil() as u32 * 8).max(16);
        [long as u32, side, side]
    }
    /// Cells across the narrowest gap of the object at a grid setting.
    pub fn cells_in_gap(&self, q: Quality) -> Option<f32> {
        let dx = self.domain_cal * self.calibre() / self.dims_at(q)[0] as f32;
        Some(self.object.as_ref()?.solid.narrowest? * self.object_scale() / dx)
    }
    pub fn calibre(&self) -> f32 {
        self.calibre_mm * 1e-3
    }
    pub fn dx(&self) -> f32 {
        self.domain_cal * self.calibre() / self.dims()[0] as f32
    }
    pub fn size(&self) -> [f32; 3] {
        self.dims().map(|n| n as f32 * self.dx())
    }
    pub fn length(&self) -> f32 {
        if let Some(b) = self.active_body() {
            return b.size[0] * self.body_scale();
        }
        if self.shape == Shape::Sphere { self.calibre() } else { self.length_cal * self.calibre() }
    }
    /// The imported projectile, when one is loaded and selected.
    pub fn active_body(&self) -> Option<&Import> {
        self.body.as_ref().filter(|_| self.shape == Shape::Imported && !self.no_body)
    }
    /// Metres per mm of the file: the widest cross-section becomes the calibre.
    pub fn body_scale(&self) -> f32 {
        self.body.as_ref().map_or(1e-3, |b| self.calibre() / b.size[1].max(b.size[2]))
    }
    pub fn set_body(&mut self, mut i: Import) {
        i.align_longest();
        self.calibre_mm = i.size[1].max(i.size[2]); // true size
        self.shape = Shape::Imported;
        self.mass_g = (i.solid.volume() * STEEL_G_MM3).max(0.01);
        self.body = Some(i);
    }
    /// Mass of the object at its present size if it were solid steel.
    pub fn object_steel_grams(&self) -> f32 {
        self.object.as_ref().map_or(0.0, |o| o.solid.volume() * (self.object_scale() * 1e3).powi(3) * STEEL_G_MM3)
    }
    fn object_scale(&self) -> f32 {
        self.obj_scale * 1e-3
    }
    /// Object size in the workspace, metres.
    pub fn object_size(&self) -> [f32; 3] {
        self.object.as_ref().map_or([0.0; 3], |o| o.size.map(|v| v * self.object_scale()))
    }
    fn barrel_wall(&self, dx: f32) -> f32 {
        (0.4 * self.calibre()).max(4.5 * dx)
    }
    /// Outside radius of the threaded end as simulated, m: true size unless the wall would be
    /// too thin for the cells.
    pub fn thread_radius(&self, dx: f32) -> f32 {
        let true_size = self.thread.map_or(0.0, |t| 0.5e-3 * t.major);
        // Two layers of cells for each side of the wall.
        true_size.max(0.5 * self.calibre() + 3.2 * dx)
    }
    fn barrel_radius(&self, dx: f32) -> f32 {
        let plain = 0.5 * self.calibre() + self.barrel_wall(dx);
        // A shoulder for the part to rest against.
        if self.thread.is_some() { plain.max(BARREL_RADIUS * 1e-3).max(self.thread_radius(dx) + 1.5e-3) } else { plain }
    }
    /// How far the threaded end of the barrel goes into the object, mm, up to its shoulder,
    /// and whether the opening is about the size of the thread. `front` looks at the other
    /// end of the object.
    pub fn socket(&self, front: bool) -> (f32, bool) {
        let (Some(o), Some(t)) = (&self.object, self.thread) else { return (0.0, false) };
        let k = self.obj_scale;
        // In mm of the file, from the part's centre.
        let half = 0.5 * o.size[0];
        let end = o.centre[0] + if front { half } else { -half };
        let into = if front { -1.0 } else { 1.0 };
        let ring = |depth: f32, r: f32, open: bool| {
            (0..12).all(|i| {
                let a = std::f32::consts::TAU * i as f32 / 12.0;
                let d = o.distance([end + into * depth / k, o.centre[1] + r / k * a.cos(), o.centre[2] + r / k * a.sin()]);
                (d > 0.0) == open
            })
        };
        // Parts are drawn with the hole anywhere between the root and the crest of the thread.
        let (inner, outer) = (0.95 * t.root(), 0.5 * t.major + 1.0);
        let mut depth = 0.0;
        while depth < THREAD_LENGTH && depth / k < o.size[0] && ring(depth + 0.25, inner, true) {
            depth += 0.5;
        }
        // Near the mouth there may be a chamfer or a recess.
        let snug = depth >= 3.0 && ring(0.6 * depth, outer, false);
        (depth, snug)
    }
    /// The built-in case whose layout suits the present set-up.
    fn layout(&self) -> Config {
        Self::preset(match self.charge {
            Charge::Barrel => Scenario::Muzzle,
            Charge::Fireball => Scenario::Fireball,
            _ if self.jet => Scenario::Rocket,
            _ if self.shape == Shape::Sphere => Scenario::Sphere,
            _ => Scenario::Flight,
        })
    }
    /// Centre of the object in the workspace at the start, metres.
    pub fn object_centre(&self) -> [f32; 3] {
        let room = self.size();
        let from = [self.start * room[0], 0.5 * room[1], 0.5 * room[2]];
        std::array::from_fn(|a| from[a] + self.obj_mm[a] * 1e-3)
    }
    /// Corners of the box around the object, metres.
    pub fn object_box(&self) -> [[f32; 3]; 2] {
        let (at, size) = (self.object_centre(), self.object_size());
        let off = self.object.as_ref().map_or([0.0; 3], |o| o.centre.map(|v| v * self.object_scale()));
        [-0.5, 0.5].map(|k| std::array::from_fn(|a| at[a] + off[a] + k * size[a]))
    }
    /// Size the workspace around the projectile and the imported object, both at true
    /// scale. Barrel, gas and gaps keep their real sizes. With `place`, also move the
    /// object to just ahead of the projectile; otherwise it stays exactly where it is.
    pub fn fit_workspace(&mut self, place: bool) {
        self.fit(place, 0.0);
    }
    /// Turn a freshly opened part the right way round, and screw it on if its thread fits.
    /// True when it does.
    pub fn orient_object(&mut self) -> bool {
        let Some(o) = &mut self.object else { return false };
        o.align_with_flight();
        if !self.has_barrel() {
            return false;
        }
        let (rear, front) = (self.socket(false).1, self.socket(true).1);
        if front && !rear {
            if let Some(o) = &mut self.object {
                o.flip_home();
            }
        }
        if rear || front {
            self.fit_onto_muzzle();
        }
        rear || front
    }
    /// Put the object over the end of the barrel as far as the thread goes in, in line with
    /// the bore, or against the muzzle if it does not go in.
    pub fn fit_onto_muzzle(&mut self) {
        let into = self.socket(false).0 * 1e-3;
        // Twice, because the size of the workspace and its cells may change.
        for _ in 0..2 {
            let muzzle = self.barrel_end * self.size()[0];
            self.obj_mm = [self.obj_mm[0] + (muzzle - into - self.dx() - self.object_box()[0][0]) * 1e3, 0.0, 0.0];
            self.fit_workspace(false);
        }
    }
    /// Extend the workspace if the object sticks out of it. Changes nothing otherwise.
    pub fn grow_workspace(&mut self) {
        let ([_, y0, z0], hi) = { let b = self.object_box(); (b[0], b[1]) };
        let room = self.size();
        if self.object.is_some() && (y0 < 0.0 || z0 < 0.0 || (0..3).any(|a| hi[a] > room[a])) {
            self.fit(false, room[0]);
        }
    }
    fn fit(&mut self, place: bool, min_len: f32) {
        if place {
            self.obj_mm = [0.0; 3];
        }
        let mut base = self.layout();
        let sound = self.sound_room && self.has_barrel();
        if sound {
            let k = base.domain_cal / 60.0;
            (base.domain_cal, base.start, base.barrel_end) = (60.0, base.start * k + 0.12, base.barrel_end * k + 0.12);
        }
        let cal = self.calibre();
        let base_len = base.domain_cal * cal;
        // Room for projectiles longer than the usual four diameters.
        let extra = (self.length() - 4.0 * cal).max(0.0);
        let breech = |c: &Config, len: f32| {
            let dx = len / c.dims()[0] as f32;
            c.barrel_wall(dx) + 2.0 * dx
        };
        self.slim = 0.5;
        let base_breech = breech(self, base_len);
        // Reach of the object from the projectile's starting point.
        let lo_hi = |c: &Config| {
            let (b, o) = (c.object_box(), c.object_centre());
            b.map(|p| std::array::from_fn::<f32, 3, _>(|a| p[a] - o[a] + c.obj_mm[a] * 1e-3))
        };
        let [lo, hi] = lo_hi(self);
        // The object may fill 70% of the height.
        let reach = (1..3).map(|a| hi[a].max(-lo[a])).fold(0.0, f32::max);
        let tall = if self.object.is_some() { 2.0 * reach / 0.7 } else { 0.0 };
        let mut len = (base_len + 1.5 * extra).max(2.0 * tall).max(min_len);
        let (mut start, mut muzzle, mut fireball, mut ahead) = (0.0, 0.0, 0.0, 0.0);
        // The breech is a few cells thick, so its position depends on the length found.
        for _ in 0..20 {
            if self.object.is_some() {
                // Never narrower than the usual case, so that the blast has room to spread.
                self.slim = (tall.max(0.5 * base_len) / len).clamp(0.2, 0.5);
            }
            let shift = 0.5 * extra + if self.has_barrel() { (breech(self, len) - base_breech).max(0.0) } else { 0.0 };
            start = base.start * base_len + shift;
            muzzle = base.barrel_end * base_len + shift;
            fireball = base.fireball_at * base_len + shift;
            let nose = start + 0.5 * self.length();
            let front = match self.charge {
                Charge::Barrel => nose.max(muzzle) + 0.55 * cal,
                Charge::Fireball => nose.max(fireball + self.fireball_cal * cal) + 0.5 * cal,
                _ => nose + 2.0 * cal,
            };
            ahead = if place { front - start - lo[0] } else { 0.0 };
            if self.object.is_some() {
                len = len.max(start + ahead + hi[0] + if sound { 16.0 } else { 4.0 } * cal);
            }
        }
        // With an object the workspace stays around it instead of trailing the projectile.
        self.follow = base.follow && self.object.is_none();
        self.domain_cal = len / cal;
        self.start = start / len;
        self.barrel_end = muzzle / len;
        self.fireball_at = fireball / len;
        self.obj_mm[0] += ahead * 1e3;
    }
    pub fn cells_across(&self) -> f32 {
        self.calibre() / self.dx()
    }
    /// True when the object would start on top of the projectile (by bounding boxes).
    pub fn object_near_start(&self) -> bool {
        let (b, o) = (self.object_box(), self.object_centre());
        let half = [0.5 * self.length(), 0.5 * self.calibre(), 0.5 * self.calibre()];
        let from = |k: usize, a: usize| b[k][a] - o[a] + self.obj_mm[a] * 1e-3;
        self.object.is_some() && (0..3).all(|a| from(0, a) < half[a] && from(1, a) > -half[a])
    }
    pub fn amb_k(&self) -> f32 {
        self.amb_c + 273.15
    }
    pub fn amb_r(&self) -> f32 {
        R_UNIVERSAL / (self.amb_molar * 1e-3)
    }
    pub fn gas_r(&self) -> f32 {
        R_UNIVERSAL / (self.gas_molar * 1e-3)
    }
    /// Density of the hot gas at pressure `p` (Pa), allowing for its covolume.
    pub fn gas_rho(&self, p: f32) -> f32 {
        p / (self.gas_r() * self.gas_k + p * self.gas_covolume * 1e-3)
    }
    pub fn sound_speed(&self) -> f32 {
        (self.gamma * self.amb_r() * self.amb_k()).sqrt()
    }
    pub fn amb_rho(&self) -> f32 {
        self.amb_kpa * 1e3 / (self.amb_r() * self.amb_k())
    }
    pub fn start_x(&self) -> f32 {
        if self.no_body {
            return -1e3;
        }
        self.start * self.size()[0]
    }
    pub fn has_barrel(&self) -> bool {
        self.charge == Charge::Barrel
    }
    /// The barrel is straight, so the projectile must be too.
    pub fn aoa(&self) -> f32 {
        if self.has_barrel() { 0.0 } else { self.aoa_deg.to_radians() }
    }
    /// Drag coefficient from a drag force, using the frontal area of the calibre.
    pub fn drag_coefficient(&self, drag: f32, v: f32) -> f32 {
        let area = std::f32::consts::PI * self.calibre().powi(2) / 4.0;
        drag / (0.5 * self.amb_rho() * v * v * area).max(1e-9)
    }

    /// Outline from the tail to the nose, both on the axis.
    fn profile(&self) -> Vec<[f32; 2]> {
        let r = 0.5 * self.calibre();
        let l = self.length();
        let h = 0.5 * l;
        match self.shape {
            // The outline is unused for imported shapes; the distance field replaces it.
            Shape::Cylinder | Shape::Imported => vec![[-h, 0.0], [-h, r], [h, r], [h, 0.0]],
            Shape::Cone => vec![[-h, 0.0], [-h, r], [h, 0.0]],
            Shape::Sphere => (0..MAX_PTS)
                .map(|i| {
                    let a = std::f32::consts::PI * i as f32 / (MAX_PTS - 1) as f32;
                    // exact zero at the poles keeps the axis closed
                    let s = if i == 0 || i == MAX_PTS - 1 { 0.0 } else { a.sin() };
                    [-r * a.cos(), r * s]
                })
                .collect(),
            Shape::RoundNose => {
                let mut p = vec![[-h, 0.0], [-h, r]];
                let nose = (self.nose_cal * 2.0 * r).clamp(0.2 * r, 0.9 * l);
                for i in 0..=16 {
                    let a = std::f32::consts::FRAC_PI_2 * i as f32 / 16.0;
                    p.push([h - nose + nose * a.sin(), if i == 16 { 0.0 } else { r * a.cos() }]);
                }
                p
            }
            Shape::Bullet => {
                // Shorten nose and tail together if they do not fit.
                let k = (0.95 * l / (2.0 * r * (self.nose_cal + self.tail_cal)).max(1e-9)).min(1.0);
                let tail = self.tail_cal * 2.0 * r * k;
                let nose = (self.nose_cal * 2.0 * r * k).max(0.2 * r);
                let mut p = vec![[-h, 0.0]];
                if tail > 0.02 * r {
                    p.push([-h, r - 0.14 * tail]); // 8 degree boat-tail
                }
                p.push([-h + tail, r]);
                // Tangent ogive with a flat tip.
                let drop = r * (1.0 - self.tip.clamp(0.0, 0.9));
                let rho = (drop * drop + nose * nose) / (2.0 * drop);
                for i in 0..=18 {
                    let x = nose * i as f32 / 18.0;
                    let y = (rho * rho - x * x).sqrt() - (rho - r);
                    p.push([h - nose + x, y.max(0.0)]);
                }
                let end = p.last().unwrap()[0];
                p.push([end, 0.0]);
                p
            }
        }
    }

    pub fn to_params(&self, probe: [f32; 3]) -> Params {
        let n = self.dims();
        let dx = self.dx();
        let size = self.size();
        let cal = self.calibre();
        let g = self.gamma;
        let (cos, sin) = (self.aoa().cos(), self.aoa().sin());
        let pts = self.profile();
        let mut arr = [[0.0; 4]; MAX_PTS];
        for (a, p) in arr.iter_mut().zip(&pts) {
            *a = [p[0], p[1], 0.0, 0.0];
        }
        let gas_p = self.gas_mpa * 1e6;
        let rt = self.gas_r() * self.gas_k;
        let (kind, at, rad) = match self.charge {
            Charge::None => (0.0, 0.0, 0.0),
            Charge::Barrel => (1.0, 0.0, 0.0),
            Charge::Fireball => (2.0, self.fireball_at * size[0], self.fireball_cal * cal),
            Charge::HalfSpace => (3.0, 0.5 * size[0], 0.0),
        };
        let barrel = if self.has_barrel() {
            let wall = self.barrel_wall(dx);
            [wall + 2.0 * dx, self.barrel_end * size[0], 0.5 * cal, self.barrel_radius(dx)]
        } else {
            [0.0; 4]
        };
        let jet = if self.jet {
            let p = self.jet_mpa * 1e6;
            [self.gas_rho(p), p, self.jet_mach * (self.gas_gamma * rt).sqrt(), 0.36 * cal]
        } else {
            [0.0; 4]
        };
        Params {
            dims: [n[0], n[1], n[2], self.ground as u32],
            grid: [dx, self.cfl, g, self.turbulence],
            amb: [self.amb_rho(), self.amb_kpa * 1e3, self.amb_r(), self.amb_k()],
            gas: [self.gas_rho(gas_p), gas_p, self.gas_r(), self.radiation],
            charge: [kind, at, rad, self.gas_gamma],
            body: [0.5 * size[1], 0.5 * size[2], cos, sin],
            body2: [self.mass_g * 1e-3, pts.len() as f32, 0.5 * cal, self.length()],
            barrel,
            jet,
            follow: [
                self.start_x(),
                (self.follow && !self.no_body) as u32 as f32,
                (self.forces && !self.no_body) as u32 as f32,
                self.gas_covolume * 1e-3,
            ],
            probe: [
                ((probe[0] * n[0] as f32) as u32).min(n[0] - 1),
                ((probe[1] * n[1] as f32) as u32).min(n[1] - 1),
                ((probe[2] * n[2] as f32) as u32).min(n[2] - 1),
                0,
            ],
            pts: arr,
            body_mesh: MeshSlot::new(self.active_body(), self.body_scale(), self.aoa(), true),
            obj_mesh: MeshSlot::new(self.object.as_ref(), self.object_scale(), 0.0, false),
            obj: [self.object_centre()[1], self.object_centre()[2], self.obj_mass_g * 1e-3, self.obj_free as u32 as f32],
            column: self.column().map_or([0.0, 0.0, 0.0, self.barrel_wall(dx)], |(n, h)| [n as f32, h, n as f32 * h, self.barrel_wall(dx)]),
            thread: self.thread.filter(|_| self.has_barrel()).map_or([0.0; 4], |t| {
                let hand = if t.left_hand { -1.0 } else { 1.0 };
                [self.thread_radius(dx), THREAD_LENGTH * 1e-3, hand * t.pitch * 1e-3, 0.61 * t.pitch * 1e-3]
            }),
            mics: std::array::from_fn(|i| self.pickup(i).map_or([0.0; 4], |p| [p.at[0], p.at[1], p.at[2], 1.0])),
            hit: [(self.collide && self.object.is_some() && !self.no_body) as u32 as f32, self.bounce, 0.0, 0.0],
        }
    }
}
