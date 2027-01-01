# Projectile CFD

A desktop program that simulates a projectile moving through gas in a 3D
workspace, including gas that expands, heats up and cools down. The flow is
solved on the graphics card and drawn live while it runs.

## Run it

Double-click `Projectile CFD.exe`. It needs Windows and a GPU with DirectX 12
or Vulkan, and no other files: the rounds, barrels, threads and units are inside it. To build it again after changing the code (needs Rust):

    cargo build --release
    copy target\release\projectile-cfd.exe "Projectile CFD.exe"

## Use it

- **Real projectiles**: the first list under "Projectile" has ready-made
  pistol and rifle bullets from .22 LR to 7.62 mm NATO. Changing any value makes a custom one.
- **Barrel length**: rifle rounds have a second list with common barrel lengths. It
  sets the muzzle speed and the gas behind the bullet. The
  3D view shows only the last part of the barrel, so it looks the same for every length.
- **Muzzle thread**: picking a round puts its usual thread on the end of the barrel, 15 mm
  long with a shoulder behind it. Others, or none, are in the list. The gas sees a smooth
  end of the right size; the ridges are only drawn. On coarse grids the end is drawn
  thicker than it is, because its wall must be about 3 cells thick.
- **Settings**: a tab at the top of the left panel, or a button in the top bar. Choose the
  layout, units, simulation speed, replay speed and timeline memory. Changes are saved at
  once and do not restart the run. Windows keeps them for your account (in the registry,
  under `HKEY_CURRENT_USER\Software\Projectile CFD`), so no file is written and they stay
  when the program is moved or replaced. A `settings.txt` from an earlier version is read
  once and can then be deleted.
- **Layouts**: *Original* has every control in view, as described below. *One panel* has
  tabs for set-up, view, results and settings. *Top bar* opens one panel at a time and can
  give the 3D view the whole window. In both, less-used controls are folded away, "Replay"
  is the same as "Play review", and the results show all numbers and graphs together.
- **Metric or imperial**: in the settings, and at the top left in the original layout. They
  change every slider, read-out, plot and saved CSV file, not the simulation. In imperial, type values in the unit shown (in, gr, ft/s, psi, °F, lbf).
- **STL and STEP files**: open one as an "Object in the flow", or choose "Imported
  shape" as the projectile. Dropping a file on the window adds it as an object.
  Parts keep the size in the file and the workspace grows around them. STL files
  do not state their units; if a part is not in mm, choose its unit in the panel.
  Parts to try are in `samples/`.

- **Which way round**: an opened part is turned with its longest side along the barrel. If
  its two longest sides are alike, as for a plate or a short wide brake, the third side is
  used instead. If one end has an opening for the barrel's thread, that end goes to the
  barrel and the part is screwed on. "Flip", "90°" and "Reset" correct it if needed.
- **Placing an object**: X (ahead), Y (up) and Z (across) are measured from where the
  projectile starts. Turns are about these same fixed axes, through the middle of
  the part. Moving or turning a part never changes the axes, and the workspace only
  grows if you type a position outside it. The axes are drawn in the 3D view.
- **Timeline (bottom)**: drag it to look back at any part of the run, or press
  "Play review". Views, slices and colours all work while reviewing, and the plots
  and read-outs follow. "Back to live" returns; "Run" carries on from where the
  simulation had got to. Left and right arrows move one recorded moment.
- **Set-up (left)**: change the round, the part, the hot gas, the surrounding
  gas or the workspace. Any change restarts the run.
- **3D view**: drag to rotate, right-drag (or Shift-drag) to pan, scroll to zoom.
- **Ways to look at it (top right)**: *Cutaway* removes the near half; *Whole* shows
  everything solid; *X-ray* shows the barrel and part as faint outlines with the gas inside
  them; *Blast only* leaves them out, though the gas still flows around them; *Pressure on
  part* paints the part and projectile by the gas pressure on them. "Hide projectile" works
  with all of these. Changing the view never restarts the run, and works in review too.
- **Back pressure**: the *Back pressure* view shows the pressure held in the part and
  barrel, or only the gas flowing back towards the shooter. "Compare with a bare barrel"
  runs the same shot without the part alongside (twice the time and memory) and plots
  both. Use "Fit onto muzzle" for suppressors; otherwise gas escapes behind them.
- **Sound at a distance**: up to four microphones, placed from the muzzle in the set-up
  panel, show peak pressure and decibels. Turn on "Wide workspace for sound" first. Run
  until the "still building up" note goes. "Save data" also writes the pressures.
- **View (right)**: what to colour by, slices through the gas, cutaway, read-outs
  and plots. "Probe a point" records temperature and pressure at one place.
- **Bottom bar**: run/pause (or Space), single step, restart, save a picture or
  the plotted data as CSV. Files go in the folder the program was started from.

If it is slow, use a lower grid under "Workspace and accuracy". On integrated graphics
start with "Low": about 17 ms per step on an Intel UHD 630, where "Medium" needs over three
times that. When the 3D view itself is slow to draw it has fewer pixels while things move, and
all of them as soon as they stop. If you want finer
detail, use a higher one.

**Parts with small channels**: the panel shows the narrowest gaps found in the part and
how many cells of the grid fit across them. Below 1 they may be blocked, below 3 the flow
through them is rough; the program then says which grid would do. "Extreme" and "Maximum"
need about 2.5 and 3.8 GB of graphics memory and are slow (roughly 0.07 and 0.1 s per step
on an RTX 2060, so a whole run can take 10 minutes). With 1 GB of "Timeline memory" the
timeline keeps only about 5 moments on Extreme and is off on Maximum. If
even Maximum is too coarse, cut the part down to the piece you care about.

The program simulates a muzzle blast: hot gas pushes a bullet out of a barrel, then
expands and cools. The supersonic bullet, fireball, rocket and sphere that earlier
versions offered are only used by the checks below.

## What is being solved

- 3D compressible Navier-Stokes equations for two gases (surrounding gas and hot
  gas, each with its own molar mass and heat capacity ratio; the hot gas also
  allows for the space its molecules take up), finite volume, second order
  (MUSCL + HLLC, blended to HLL inside strong shocks, two-stage Runge-Kutta).
- Viscosity, heat conduction and mixing, with a Smagorinsky-type turbulence model.
- Radiative cooling of the hot gas (optically thin).
- The projectile is a solid moving through the grid. Gas pressure on it gives
  drag, lift and thrust, and those change its speed.

- No gas can cross a wall of an imported part, however thin the wall is and
  whether the part is fixed or moving.

## Gas values

The surrounding gas is standard sea-level air. The barrel gas is powder gas as the
bullet nears the muzzle, not the much higher peak pressure in the chamber. Its
default heat capacity ratio (1.24) and molecule volume (1.0 cm3/g) are rounded from
published data for one rifle powder.

Picking a round sets an **estimated** muzzle pressure and
temperature. The estimate is an energy balance: energy of the powder burnt so far, less
20% lost to the barrel as heat (assumed) and the energy of the bullet and moving gas,
spread over the case and bore. Powder charges and case volumes are typical round
figures (`LIBRARY` in `src/config.rs`), not measurements of a particular load. If you
know the pressure for your round and barrel, type it in.

- 5.56 NATO: the share of powder burnt is fitted to pressures measured while a barrel was
  cut down: 4,800 psi at 24 in, 8,150 at 14.5, 11,500 at 10.5 and 17,140 at 7
  ([Dater and Wong](https://sadefensejournal.com/barrel-length-studies-in-5-56mm-nato-weapons/)).
  The estimate is within 9% of all four.
- 7.62 NATO, 6.5 Creedmoor and 7.62x39: no such measurements were found. All the powder is
  taken as burnt in the usual barrel, with the 5.56 fall-off in shorter ones. Without
  that fit 5.56 came out nearly twice too high, so these may be too high as well.
- 300 Blackout and the pistol rounds: fast powder, taken as all burnt.

Muzzle speeds by barrel length are shifted to agree with the nominal speed of the usual
barrel:

| Round | From |
|---|---|
| 5.56 NATO | chronograph tests of M855 collected from several sites; 10.3 and 11.5 in from the loss per inch |
| 7.62 NATO | [cut-down test](https://rifleshooter.com/2014/12/308-winchester-7-62x51mm-nato-barrel-length-versus-velocity-28-to-16-5/) of a 147 gr load, 28 to 16.5 in; 16 and 12.5 in extended from it |
| 6.5 Creedmoor | [cut-down test](https://rifleshooter.com/2019/03/6-5-creedmoor-effects-of-barrel-length-on-velocity-2019/) of a 140 gr load, 26 and 17 in, with an even loss between; 16 in extended |
| 300 Blackout | [forum figures](https://snipershide.com/shooting/posts/12059840) for one brand at all three lengths, seen only in search results |
| 7.62x39 | average loss from 16.5 to 10.5 in from a Lucky Gunner test, seen only in search results; 12.5 in filled in, 20 in from the gain per inch in another test |

## How far to trust it

`cargo test --release -- --nocapture` compares the solver with known results:

| Check | Result |
|---|---|
| Shock tube, against the exact solution | pressure, speed, density within 0.1%; shock speed within 1% |
| Mass and energy in an expanding fireball | conserved to better than 0.1% |
| Sphere drag coefficient at Mach 2 (about 1.0) | within 4% |
| Nose pressure at Mach 2 (exact 5.64) | 7%, 5%, 4% low on Low, Medium, High grids |
| Gas force on a projectile in a barrel | within 2% |
| Pressure of sealed gas as it expands | within 2% of theory |
| Sealed box with walls down to 0.05 cells thick | no gas gets out, mass kept to 0.1% |
| The same box pushed along by a blast | under 0.1% gets in, mass kept to 0.1% |
| 5.56 muzzle pressure, against measurements at four barrel lengths | within 9% (fitted to them) |
| 1.5 mm slots between 0.6 mm walls, 1 mm cells | 66% of ideal flow; a 4 mm slot passes 79% |
| 5.56 NATO, 14.5 in barrel, 1 m to the side | 161 dB; published 163 to 164 |
| 7.62 NATO, 22 in barrel, 1 m to the side | 164 dB; published about 166 |
| Gas in the barrel behind the workspace, as it expands | within 2% of theory |
| Threaded barrel ends, all rounds, Medium grid | true size (9 mm: 14.4 instead of 12.7 mm); no gas through the wall |
| Hot and cold gas at equal pressure | stay at rest, pressure within 0.1% |
| Imported sphere against the built-in one | same drag within 1% |
| Impact with a movable object | momentum conserved |
| The same run on every graphics card in the computer | same within 0.1% |
| Barrel gas at 30,000 times the surrounding pressure | force within 2% |
| Timeline against what was first shown | temperature and pressure identical |
| Volume and size of STEP and STL parts | within 1% |

Known limits:

- Walls are frictionless and do not absorb heat, so skin friction and heating of
  the projectile itself are not modelled. Expect drag of slender shapes to be low.
- Heat capacity ratios do not change with temperature. There is no combustion: the
  hot gas starts already burnt, and does not burn again in the air (no flash).
- Only the last part of the barrel is drawn and simulated in 3D. The rest is simulated
  along its length only, without friction or heat loss.
- Threads by round are the common ones, not all there are. The one for .357 Magnum was not
  confirmed by a source. Thread and bore must lie on the centre line of the part.
- Sound is an estimate. The blast is recorded inside the workspace and carried outwards
  by weak-shock theory, for open air: no ground, walls, bullet crack or action noise. In
  the normal workspace it reads about 10 dB low; with "Wide workspace for sound" about 2
  to 3 dB low for the two rounds checked. How much a part changes the level has not been
  checked against measurements. At the shooter's ear, behind the muzzle, it is rougher.
  Published levels: [5.56, 1 m at 90 degrees](https://yarchive.net/gun/sound_levels.html),
  [7.62, a forum post quoting a military-standard test](https://www.snipershide.com/shooting/threads/223-noise-questions.155593/).
- The breech is closed: gas flowing back out of an opening action is not simulated.
- The library's masses and muzzle speeds are nominal published values. Bullet
  lengths and nose shapes are approximate, so treat their drag as an estimate.
- Impacts are rigid and act only lengthwise: the projectile stops, bounces or
  pushes the object. Nothing bends, breaks, is pierced or is knocked sideways.
- Imported parts are stored with up to 480 points along their length (about 290 each way
  for a cube). Walls thinner than 1.5 of these, 0.3% of the length of a slender part, are
  drawn that thick; gaps narrower than about 1 to 2 may close.
- Channels less than about 3 cells wide pass roughly the right amount of gas: their width
  is rounded to whole cells, so one 1 to 2 cells wide can be off by half. Below one cell
  they may be closed. Holes in the file itself still leak.
- A part much larger than the projectile needs a large workspace, which leaves
  few cells across the projectile. Bullet drag is within about 5% of its fine-grid
  value from 8 cells up, about 30% too low at 6 and 70% too low at 4 or fewer, so
  the program warns below 8. A higher grid or a smaller part helps.
- The timeline keeps about 40 to 80 moments per run on the Medium grid with the
  standard 1 GB of graphics memory, spread over the whole run. For finer steps raise
  "Timeline memory" in the settings. Restarting clears it.
- STEP files can use surfaces the reader does not support; the program says so, and
  STL then works.
- The barrel is round, so an imported projectile that is not round will leak gas.
- The projectile moves only along the workspace's length. It does not spin,
  tumble or fall. The nose angle is fixed.
- A few cells squeezed between the projectile and the barrel can be unphysically
  hot. "Hottest gas" ignores cells within half a cell of a wall for this reason.

## Code

- `src/config.rs`: starting set-ups, shapes, conversion to solver inputs
- `src/units.rs`: metric and imperial display
- `src/import.rs`: reads STL and STEP and builds the distance field
- `src/sound.rs`: carries pressure waves to a distance
- `src/record.rs`, `src/shaders/record.wgsl`: the timeline recording
- `src/sim.rs`, `src/shaders/solver.wgsl`: the solver
- `src/render.rs`, `src/shaders/render.wgsl`: the 3D view
- `src/pace.rs`: how many time steps to do per frame
- `src/app.rs`: the window; `src/app/panels.rs`: controls shared by the layouts;
  `src/app/layouts.rs`: the layouts, results and settings tabs
- `src/settings.rs`: the saved settings
- `tests/`: the checks above
- `examples/bench.rs`: times the solver and the 3D view on each graphics card
- `examples/make_samples.rs`: writes the parts in `samples/`
