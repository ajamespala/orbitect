// Browser smoke test: start the real server, drive the viewer, check what a person sees.
//
// Needs Python with orbitect[web] installed and Node with Playwright and Chromium:
//
//   npm install --no-save playwright && npx playwright install chromium
//   node tests/web/e2e.mjs
//
// Environment: PYTHON chooses the interpreter; ORBITECT_E2E_SHOTS names a folder
// to save screenshots in.

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdirSync } from "node:fs";
import { createRequire } from "node:module";
import { createServer } from "node:net";

// Resolved this way so a globally installed Playwright is found too.
const { chromium } = createRequire(import.meta.url)("playwright");

const SHOTS = process.env.ORBITECT_E2E_SHOTS;
const SOLVE_TIMEOUT_MS = 180_000;
const FAMILY_TIMEOUT_MS = 180_000;

function freePort() {
  return new Promise((resolve, reject) => {
    const probe = createServer();
    probe.once("error", reject);
    probe.listen(0, "127.0.0.1", () => {
      const { port } = probe.address();
      probe.close(() => resolve(port));
    });
  });
}

async function untilUp(url, server) {
  for (let attempt = 0; attempt < 150; attempt += 1) {
    if (server.exitCode !== null) throw new Error(`the server exited with code ${server.exitCode}`);
    try {
      if ((await fetch(url)).ok) return;
    } catch {
      // Not listening yet.
    }
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  throw new Error("the server did not come up within 30 seconds");
}

const steps = [];
async function step(name, action) {
  const started = Date.now();
  await action();
  steps.push(name);
  console.log(`ok  ${name} (${((Date.now() - started) / 1000).toFixed(1)} s)`);
}

const port = await freePort();
const base = `http://127.0.0.1:${port}/`;
const server = spawn(
  process.env.PYTHON || "python",
  ["-m", "orbitect.apps.web.cli", "--port", String(port)],
  { stdio: ["ignore", "inherit", "inherit"] },
);
let browser;
let failed = false;
try {
  await untilUp(`${base}api/health`, server);
  browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  page.on("pageerror", (error) => errors.push(`page error: ${error.message}`));
  page.on("requestfailed", (request) => {
    // A wait the page set aside on purpose, as when leaving a tab, is not a failure.
    if (request.failure()?.errorText === "net::ERR_ABORTED") return;
    errors.push(`request failed: ${request.url()}`);
  });
  const shot = async (name) => {
    if (!SHOTS) return;
    mkdirSync(SHOTS, { recursive: true });
    await page.screenshot({ path: `${SHOTS}/${name}.png` });
  };
  const text = (selector) => page.textContent(selector);

  await step("the page loads with the choices filled in", async () => {
    await page.goto(base);
    await page.waitForSelector("html[data-ready=true]", { timeout: 20_000 });
    assert.equal(await page.locator("#start option").count(), 9);
    assert.equal(await page.locator("#destination option").count(), 2);
    assert.equal(await page.inputValue("#start"), "halo_l2_southern");
    assert.equal(await page.inputValue("#thrust_n"), "1");
    assert.match(await text("#start-hint"), /halo orbit/);
    assert.ok(await page.isHidden("#result"));
    assert.ok(await page.isHidden("#timeline"));
    // The live viewer is not the demo: no notice, and the settings can be changed.
    assert.ok(await page.isHidden("#demo-note"));
    assert.ok(await page.isEnabled("#thrust_n"));
  });

  await step("the 3D view is running and labels the Earth and the Moon", async () => {
    await page.waitForFunction(
      () => [...document.querySelectorAll("#labels .body")].filter((e) => e.style.transform).length === 2,
    );
    const labels = await page.locator("#labels .label").allTextContents();
    for (const name of ["Earth", "Moon", "L1", "L2", "Start", "Keep-out zone"]) {
      assert.ok(labels.includes(name), `missing label ${name}`);
    }
    await shot("1-start");
  });

  await step("the default mission solves to the reference answer and passes", async () => {
    await page.click("#solve");
    await page.waitForSelector("#status:not([hidden])");
    assert.ok(await page.isDisabled("#solve"));
    await page.waitForSelector("#result:not([hidden])", { timeout: SOLVE_TIMEOUT_MS });
    // The reference escape: 264.7 m/s in the reference, 264.6 m/s from this engine.
    const deltaV = Number(await text("#delta-v"));
    assert.ok(Math.abs(deltaV - 264.7) / 264.7 < 0.01, `delta-v ${deltaV} m/s`);
    const propellant = Number(await text("#propellant"));
    // A thruster on each axis burns on each axis: 106.2 kg from the per-axis effort.
    assert.ok(Math.abs(propellant - 106.2) / 106.2 < 0.01, `propellant ${propellant} kg`);
    assert.match(await text("#burn-summary"), /follows the thruster effort, 33\d\.\d m\/s/);
    assert.match(await text("#propellant-left"), /^9\d\.\d kg of the 200 kg on board is left at arrival\.$/);
    assert.match(await text("#isp-hint"), /specific impulse of 306 s/);
    // The forbidden region at the flight's energy after its last burn: the way past L2 is open.
    await page.click("#flight-hill-end");
    await page.waitForSelector("#flight-hill-said:not([hidden])");
    assert.match(await text("#flight-hill-said"), /Reachable without adding energy/);
    assert.match(await text("#flight-hill-said"), /The way out past the Moon is open/);
    const points = await page.locator("#labels .label.point").allTextContents();
    assert.ok(points.includes("L2 open"), points.join(", "));
    await page.click("#flight-hill-off");
    assert.ok(await page.isHidden("#flight-hill-said"));
    assert.ok((await page.locator("#labels .label.point").allTextContents()).includes("L2"));
    const days = Number(await text("#duration"));
    assert.ok(days > 40 && days < 46, `flight time ${days} days`);
    assert.equal(await text("#badge-mark"), "PASS");
    assert.equal(await text("#verdict"), "The trajectory can be flown and is a local optimum");
    assert.match(await text("#burn-summary"), /in one burn/);
    assert.ok(await page.isEnabled("#solve"));
  });

  await step("after the engine is off: ten years on, back without the Sun, away with it", async () => {
    assert.ok(await page.isVisible("#coasts"));
    assert.equal(await page.locator('#coast-rows li:not([data-model="ephemeris"])').count(), 2);
    const solved = page.locator('#coast-rows li[data-model="cr3bp"]');
    assert.match(await solved.textContent(), /FAIL.*as solved: Returns after 491 days/);
    const sun = page.locator('#coast-rows li[data-model="sun"]');
    assert.match(await sun.textContent(), /PASS.*With the Sun: Stays away for 10\.0 years/);
  });

  await step("in the full ephemeris: a third coast with the extra, a plain note without it", async () => {
    const note = await page.locator("#ephemeris-note").textContent();
    const dated = page.locator('#coast-rows li[data-model="ephemeris"]');
    if (/needs the optional extra/.test(note)) {
      // CI's viewer job: no SPICE, so the page says what the check needs.
      assert.equal(await dated.count(), 0);
      assert.match(note, /pip install "orbitect\[ephemeris\]"/);
      assert.ok(await page.isHidden("#moon-field"));
    } else {
      assert.match(await dated.textContent(), /PASS.*Full ephemeris: Stays away for 10\.0 years/);
      assert.match(note, /a flight of the answer, not a new answer/);
      // The reference halo passes 2,600 km from the Moon: its lumps are checked.
      assert.match(await page.locator("#moon-field").textContent(), /PASS.*measured gravity \(GRGM1200A to degree 20, turned by the IAU rotation model/);
    }
    // Any coast can be drawn on its own.
    await page.locator('#coast-rows li[data-model="sun"] .draw').click();
  });

  await step("if the engine stopped early: four stops, back without the Sun, away with it from the first", async () => {
    assert.ok(await page.isVisible("#stops"));
    const summary = page.locator("#stop-summary li");
    assert.equal(await summary.count(), 2);
    assert.match(await summary.nth(0).textContent(), /FAIL.*comes back from every early stop/);
    assert.match(await summary.nth(1).textContent(), /PASS.*With the Sun: stopping on day \d+\.\d already stays away/);
    const choices = page.locator("#stop-choices button");
    assert.equal(await choices.count(), 4);
    assert.equal(await page.locator("#stop-rows li").count(), 0);
    await choices.first().click();
    assert.equal(await choices.first().getAttribute("aria-pressed"), "true");
    assert.equal(await page.locator("#stop-rows li").count(), 2);
    assert.match(await page.locator('#stop-rows li[data-model="cr3bp"]').textContent(), /FAIL.*Returns after \d+ days/);
  });

  await step("two reports sit behind the badge, each with its checks, all passed", async () => {
    assert.equal(await page.locator("#reports .report").count(), 2);
    const flown = page.locator('#reports .report[data-report="feasibility"]');
    assert.match(await flown.locator("summary").textContent(), /Can it be flown\?.*checks.*Pass/);
    await flown.locator("summary").click();
    const rows = await flown.locator(".check-list li").count();
    assert.ok(rows >= 8, `only ${rows} feasibility checks`);
    assert.equal(await flown.locator(".check-list li.pass").count(), rows);
    assert.match(await flown.textContent(), /Lunar keepout: smallest margin/);
    assert.match(await flown.textContent(), /flown through the propagator/);
    await flown.locator("summary").click();

    const optimum = page.locator('#reports .report[data-report="optimality"]');
    assert.match(await optimum.locator("summary").textContent(), /Is it a local optimum\?.*Pass/);
    await optimum.locator("summary").click();
    assert.match(await optimum.textContent(), /Thrust law/);
    assert.match(await optimum.textContent(), /better trajectory may still exist/);
    assert.equal(await optimum.locator(".check-list li.fail").count(), 0);
    await optimum.locator("summary").click();
  });

  await step("the price of each limit is listed", async () => {
    await page.click("#prices summary");
    const keepout = page.locator("#price-rows li", { hasText: "Lunar keepout" });
    // Escape page: the keep-out zone costs 0.0070 m/s per km of radius.
    assert.match(await keepout.textContent(), /0\.00(69|70)\d* m\/s per km/);
    assert.match(await keepout.textContent(), /On the limit: day 4\./);
    const earth = page.locator("#price-rows li", { hasText: "Earth surface" });
    assert.match(await earth.textContent(), /Not reached/);
    assert.match(await text("#price-rows"), /mm\/s²/);
    await page.click("#prices summary");
  });

  await step("every measure of the flight is one click away", async () => {
    await page.click("#measures summary");
    const measures = await text("#measure-rows");
    assert.match(measures, /Minimized\s*Per-axis thrust effort/);
    assert.match(measures, /Delta-v\s*264\.\d m\/s/);
    assert.match(measures, /Thrust energy/);
    assert.match(await text("#solver-line"), /converged/);
    await page.click("#measures summary");
  });

  await step("the path draws itself, then the timeline scrubs and plays", async () => {
    assert.ok(await page.isVisible("#timeline"));
    // The reveal runs the clock to the end of the flight.
    await page.waitForFunction(() => /coasting/.test(document.getElementById("clock").textContent)
      && Number(document.getElementById("time").value) >= Number(document.getElementById("time").max) - 1e-9,
    { timeout: 15_000 });
    await shot("2-result");
    await page.evaluate(() => {
      const slider = document.getElementById("time");
      slider.value = 1;
      slider.dispatchEvent(new Event("input", { bubbles: true }));
    });
    assert.match(await text("#clock"), /Day 1\.0 of .* thrusting/);
    assert.equal(await page.locator("#burns i").count(), 1);
    await page.click("#play");
    assert.equal(await page.getAttribute("#play", "aria-label"), "Pause the flight");
    await page.waitForFunction(() => Number(document.getElementById("time").value) > 3);
    await page.click("#play");
    assert.equal(await page.getAttribute("#play", "aria-label"), "Play the flight");
  });

  await step("the view switches between the Moon and the stars held still", async () => {
    await page.click("#frame-inertial");
    assert.equal(await page.getAttribute("#frame-inertial", "aria-pressed"), "true");
    assert.equal(await page.getAttribute("#frame-rotating", "aria-pressed"), "false");
    await shot("3-stars-held-still");
    await page.click("#frame-rotating");
    await page.click("#fit-system");
    await page.click("#fit-flight");
  });

  await step("changing the mission clears the old answer", async () => {
    await page.selectOption("#destination", "leave_and_stay_out");
    assert.ok(await page.isHidden("#result"));
    assert.ok(await page.isHidden("#timeline"));
    assert.ok(await page.isDisabled("#fit-flight"));
    assert.match(await text("#destination-hint"), /seals the way back/);
  });

  await step("a start inside the keep-out zone is refused in plain words", async () => {
    await page.selectOption("#start", "low_prograde_eastern");
    await page.click("#solve");
    await page.waitForSelector("#error:not([hidden])");
    assert.match(await text("#error"), /inside the 62,112 km keep-out zone/);
    assert.ok(await page.isHidden("#result"));
    await shot("4-refused");
  });

  await step("reset brings the defaults back", async () => {
    await page.click("#advanced summary");
    await page.fill("#max_days", "60");
    await page.selectOption("#free_departure", "true");
    await page.click("#reset");
    assert.equal(await page.inputValue("#start"), "halo_l2_southern");
    assert.equal(await page.inputValue("#destination"), "leave_earth_moon");
    assert.equal(await page.inputValue("#max_days"), "120");
    assert.equal(await page.inputValue("#free_departure"), "false");
    assert.ok(await page.isHidden("#error"));
  });

  await step("the same mission again is answered from memory", async () => {
    const asked = Date.now();
    await page.click("#solve");
    await page.waitForSelector("#result:not([hidden])", { timeout: 10_000 });
    assert.ok(Date.now() - asked < 5_000, "a repeated solve should not run again");
    assert.equal(await text("#badge-mark"), "PASS");
  });

  await step("the electric engine asks for power, carries the mass and keeps to the tanks", async () => {
    await page.evaluate(() => {
      document.getElementById("advanced").open = true;
    });
    assert.match(await text("#tank-hint"), /Checked after the solve/);
    assert.ok(await page.isHidden("#power-field"));
    await page.selectOption("#engine", "electric");
    assert.ok(await page.isVisible("#power-field"));
    assert.ok(await page.isVisible("#efficiency-field"));
    assert.ok(await page.isHidden("#exhaust-field"));
    assert.equal(await page.inputValue("#power_w"), "3000");
    assert.equal(await page.inputValue("#efficiency_pct"), "60");
    // A typical Hall thruster's band, and the thrust it gives at this power.
    assert.equal(await page.inputValue("#isp_min_s"), "1500");
    assert.equal(await page.inputValue("#isp_max_s"), "3000");
    assert.match(await text("#electric-hint"), /pushes 0\.122 to 0\.245 N/);
    await page.fill("#power_w", "6000");
    assert.match(await text("#electric-hint"), /pushes 0\.245 to 0\.489 N/);
    assert.ok(await page.isChecked("#track_mass"));
    assert.ok(await page.isDisabled("#track_mass"));
    assert.match(await text("#tank-hint"), /limit the solver keeps to/);
    assert.match(await text("#engine-hint"), /Runs at the set power/);
    // The fastest flight can carry the mass and keep to the tanks; thrust energy cannot.
    await page.selectOption("#engine", "thrusters");
    await page.selectOption("#minimize", "time");
    assert.ok(await page.isEnabled("#track_mass"));
    await page.selectOption("#minimize", "energy");
    assert.ok(await page.isDisabled("#track_mass"));
    assert.ok(!(await page.isChecked("#track_mass")));
    await page.click("#reset");
    assert.ok(await page.isHidden("#power-field"));
  });

  await step("with the Sun on a date: the Sun's direction is drawn and the clock gives dates", async () => {
    await page.evaluate(() => {
      document.getElementById("advanced").open = true;
    });
    assert.equal(await page.inputValue("#model"), "cr3bp");
    assert.equal(await page.inputValue("#departure_date"), "2027-01-01");
    await page.selectOption("#model", "sun");
    assert.match(await text("#model-hint"), /Sun's pull/);
    await page.click("#solve");
    await page.waitForSelector("#result:not([hidden])", { timeout: SOLVE_TIMEOUT_MS });
    const deltaV = Number(await text("#delta-v"));
    assert.ok(Math.abs(deltaV - 267.5) < 1.5, `delta-v with the Sun ${deltaV} m/s`);
    assert.equal(await text("#badge-mark"), "PASS");
    const scrub = (days) =>
      page.evaluate((value) => {
        const slider = document.getElementById("time");
        slider.value = value;
        slider.dispatchEvent(new Event("input", { bubbles: true }));
      }, days);
    await scrub(0);
    assert.match(await text("#clock"), /Day 0\.0 of .* · 1 Jan 2027 · /);
    await scrub(31);
    assert.match(await text("#clock"), /Day 31\.0 of .* · 1 Feb 2027 · /);
    assert.match(await text("#labels"), /To the Sun/);
    await page.click("#reset");
    assert.equal(await page.inputValue("#model"), "cr3bp");
  });

  await step("instant burns are the floor for leaving at once, and say what they spend", async () => {
    await page.evaluate(() => {
      document.getElementById("advanced").open = true;
    });
    await page.selectOption("#engine", "instant");
    // Only thrusters minimize anything but propellant, and instant burns carry no mass.
    assert.ok(await page.isDisabled("#minimize"));
    assert.ok(await page.isDisabled("#track_mass"));
    assert.match(await text("#engine-hint"), /burns in an instant/);
    await page.check("#cross_check");
    await page.click("#solve");
    await page.waitForSelector("#result:not([hidden])", { timeout: SOLVE_TIMEOUT_MS });
    const deltaV = Number(await text("#delta-v"));
    assert.ok(Math.abs(deltaV - 163.6) < 0.5, `instant delta-v ${deltaV} m/s`);
    assert.match(await text("#burn-summary"), /One engine spends propellant on the delta-v itself/);
    // The indirect method's second opinion: agreement, or why it does not apply.
    assert.match(await text("#cross-check"), /^Indirect cross-check: (The indirect method|Not applicable)/);
    assert.equal(await text("#badge-mark"), "PASS");
    await page.click("#reset");
    assert.equal(await page.inputValue("#engine"), "thrusters");
    assert.ok(await page.isEnabled("#minimize"));
    // The default again, answered from memory, for the steps that follow.
    await page.click("#solve");
    await page.waitForSelector("#result:not([hidden])", { timeout: 10_000 });
  });

  // --- The orbit browser -------------------------------------------------------------------

  const slideTo = (arclength) =>
    page.evaluate((value) => {
      const slider = document.getElementById("along-slider");
      slider.value = value;
      slider.dispatchEvent(new Event("input", { bubbles: true }));
      slider.dispatchEvent(new Event("change", { bubbles: true }));
    }, arclength);

  await step("the orbit browser opens on the southern L2 halos, measured live", async () => {
    await page.click("#tab-orbits");
    assert.equal(await page.getAttribute("#tab-orbits", "aria-selected"), "true");
    assert.ok(await page.isHidden("#mission-pane"));
    assert.ok(await page.isHidden("#timeline"));
    // A family is a job: the page says what is being measured while it waits.
    await page.waitForSelector("#family-status:not([hidden])");
    await page.waitForSelector("#member:not([hidden])", { timeout: 60_000 });
    assert.equal(await page.locator("#family option").count(), 42);
    assert.equal(await page.locator("#family optgroup").count(), 6);
    assert.equal(await page.inputValue("#family"), "halo-l2-s");
    assert.match(await text("#family-hint"), /NRHOs/);
    assert.match(page.url(), /#orbits\/halo-l2-s$/);
    assert.equal(await text("#member-title"), "Orbit 1 of 41");
    assert.equal(await page.locator("#along-strip i").count(), 41);
    // The start orbit and its label belong to the other tab.
    const labels = await page.locator("#labels .label").allTextContents();
    assert.ok(labels.includes("Orbit 1") && !labels.includes("Start"));
    await shot("5-family");
  });

  await step("the first halo is beside L2: unstable, and inside the keep-out zone", async () => {
    assert.equal(await text("#member-period"), "15.1");
    assert.equal(await text("#member-closest"), "51,650");
    assert.equal(await text("#member-verdict"), "Unstable");
    assert.match(await text("#member-detail"), /grows tenfold every 4\.9 days/);
    const keepout = page.locator("#member-checks li", { hasText: "keep-out zone" });
    assert.match(await keepout.textContent(), /Fail.*51,650 km.*62,112 km/);
    const surface = page.locator("#member-checks li", { hasText: "surface" });
    assert.match(await surface.textContent(), /Pass.*49,913 km above the surface/);
    assert.match(await text("#family-count"), /^0 of 41 orbits .* stay outside .* 9 are stable/);
  });

  await step("sliding along the family reaches the NRHOs, then orbits that hit the Moon", async () => {
    await slideTo(2.05);
    assert.equal(await text("#member-title"), "Orbit 33 of 41");
    assert.equal(await text("#member-period"), "6.47");
    assert.match(await text("#along-readout"), /Orbit 33 of 41 · 6\.5 days/);
    assert.match(await text("#member-detail"), /tenfold every 23 days/);
    // Released, the handle rests on the orbit it chose.
    const rests = Number(await page.inputValue("#along-slider"));
    assert.ok(Math.abs(rests - 2.041) < 0.01, `slider rests at ${rests}`);
    await shot("6-nrho");
    await page.focus("#along-slider");
    await page.keyboard.press("End");
    assert.equal(await text("#member-title"), "Orbit 41 of 41");
    assert.equal(await text("#member-verdict"), "Stable");
    const surface = page.locator("#member-checks li", { hasText: "surface" });
    assert.match(await surface.textContent(), /Fail.*below the surface: it would hit the Moon/);
    await page.keyboard.press("ArrowLeft");
    assert.equal(await text("#member-title"), "Orbit 40 of 41");
    await page.keyboard.press("Home");
    assert.equal(await text("#member-title"), "Orbit 1 of 41");
  });

  await step("shrinking the keep-out zone lets orbits back in", async () => {
    await page.click("#orbit-advanced summary");
    assert.equal(await page.inputValue("#browse-keepout"), "62112");
    await page.fill("#browse-keepout", "20000");
    assert.match(await text("#family-count"), /^23 of 41 orbits/);
    const keepout = page.locator("#member-checks li", { hasText: "keep-out zone" });
    assert.match(await keepout.textContent(), /Pass.*the zone reaches 20,000 km/);
    assert.equal(await page.locator("#along-strip i.inside").count(), 18);
    assert.match(await text("#member-numbers"), /Jacobi constant\s*3\.1521/);
    assert.match(await text("#family-source"), /JPL/);
    await page.fill("#browse-keepout", "62112");
    await page.click("#orbit-advanced summary");
  });

  await step("an orbit's tubes: where it leads with no thrust, with the zone and without", async () => {
    await slideTo(2.05);
    assert.equal(await text("#member-title"), "Orbit 33 of 41");
    assert.ok(await page.isHidden("#tubes-panel"));
    await page.click("#tubes-show");
    await page.waitForFunction(
      () => /Flying trajectory \d+ of 48/.test(document.getElementById("tubes-status").textContent),
      null,
      { timeout: 60_000 },
    );
    await page.waitForSelector("#tubes-result:not([hidden])", { timeout: FAMILY_TIMEOUT_MS });
    assert.match(await text("#tubes-lead"), /48 trajectories that drift off this orbit .* 120 days/);
    // With the zone every one ends inside it: the orbit itself goes there.
    const row = (id) => page.locator(`#tubes-endings tr[data-ending="${id}"] td`);
    assert.deepEqual(await row("keepout").allTextContents(), ["Enters the keep-out zone", "48", "–"]);
    // Without it some leave the Earth-Moon system for nothing.
    const leaving = await row("reached").allTextContents();
    assert.equal(leaving[0], "Leaves the Earth-Moon system");
    assert.equal(leaving[1], "–");
    assert.ok(Number(leaving[2]) >= 3, `only ${leaving[2]} trajectories leave`);
    const counts = await page.locator("#tubes-endings tbody td:nth-child(3)").allTextContents();
    assert.equal(counts.reduce((sum, count) => sum + (Number(count) || 0), 0), 48);
    assert.match(await text("#tubes-push"), /A small burn does most [\d,]+ km from the Moon, 3\.2 days into the lap/);
    assert.match(await text("#tubes-push"), /along the direction of travel/);
    const labels = await page.locator("#labels .label").allTextContents();
    assert.ok(labels.includes("Best place to burn"));
    await shot("9a-tubes");
    await page.uncheck("#tubes-zone");
    await page.click("#fit-tubes");
    await shot("9b-tubes-without-the-zone");
    // Shrinking the zone to just above the surface recounts at once, with no new
    // flight: the trajectories that get away now do so with the zone as well.
    await page.click("#orbit-advanced summary");
    await page.fill("#browse-keepout", "1800");
    const freed = await row("reached").allTextContents();
    assert.equal(freed[1], freed[2]);
    assert.equal(freed[2], leaving[2]);
    await page.fill("#browse-keepout", "62112");
    await page.click("#orbit-advanced summary");
  });

  await step("the trajectories that arrive, and putting them away", async () => {
    await page.click("#tubes-stable");
    await page.waitForFunction(
      () => /drift onto this orbit/.test(document.getElementById("tubes-lead").textContent)
        && !document.getElementById("tubes-result").hidden,
      null,
      { timeout: FAMILY_TIMEOUT_MS },
    );
    assert.equal(await page.getAttribute("#tubes-stable", "aria-pressed"), "true");
    assert.match(await text("#tubes-endings"), /Arrives from outside the Earth-Moon system|Was already nearby/);
    await page.click("#tubes-hide");
    assert.ok(await page.isHidden("#tubes-panel"));
    assert.ok(await page.isVisible("#tubes-show"));
    const labels = await page.locator("#labels .label").allTextContents();
    assert.ok(!labels.includes("Best place to burn"));
    // Moving to another orbit puts them away too, and a stable orbit has none.
    await page.click("#tubes-show");
    await page.waitForSelector("#tubes-result:not([hidden])", { timeout: 10_000 });
    await page.focus("#along-slider");
    await page.keyboard.press("End");
    assert.ok(await page.isHidden("#tubes-panel"));
    await page.click("#tubes-show");
    await page.waitForSelector("#tubes-error:not([hidden])", { timeout: 60_000 });
    assert.match(await text("#tubes-error"), /Nothing leaves this orbit on its own/);
    await page.click("#tubes-hide");
    await page.keyboard.press("Home");
  });

  await step("where an orbit can never go: the forbidden region opens and closes with energy", async () => {
    // The first halo: L1 and L2 are open at its energy, L3 is not.
    const headline = () => text("#hill-headline");
    await page.click("#hill-show");
    await page.waitForSelector("#hill-result:not([hidden])", { timeout: 10_000 });
    assert.equal(await headline(), "Open past the Moon, at the orbit's own energy");
    assert.match(await text("#hill-reach"), /^Reachable without adding energy: around the Earth and the Moon, and out past the Moon/);
    assert.match(await text("#hill-lines"), /The way out past the Moon is open/);
    assert.match(await text("#hill-lines"), /The way out on the far side of the Earth is shut/);
    assert.deepEqual(await page.locator("#hill-marks span").allTextContents(), ["L1", "L2", "L3", "L4, L5"]);
    assert.ok(await page.isVisible(".legend .hill-only"));
    assert.ok(await page.isHidden("#hill-note"));
    await shot("10a-hill-region");
    const slideEnergy = (end) =>
      page.$eval(
        "#hill-energy",
        (slider, to) => {
          slider.value = to === "least" ? slider.min : slider.max;
          slider.dispatchEvent(new Event("input", { bubbles: true }));
        },
        end,
      );
    await slideEnergy("least");
    await page.waitForFunction(() => /Every gateway shut/.test(document.getElementById("hill-headline").textContent));
    assert.equal(await headline(), "Every gateway shut, with less energy than the orbit");
    await slideEnergy("most");
    await page.waitForFunction(() => /Nothing in the plane/.test(document.getElementById("hill-headline").textContent));
    assert.match(await headline(), /with more energy than the orbit/);
    await page.click("#hill-reset");
    await page.waitForFunction(() => /own energy/.test(document.getElementById("hill-headline").textContent));
    // Choosing another orbit keeps the region on show, at that orbit's energy.
    await page.focus("#along-slider");
    await page.keyboard.press("End");
    await page.waitForFunction(() => /own energy/.test(document.getElementById("hill-headline").textContent));
    assert.ok(await page.isVisible("#hill-result"));
    // Each orbit's own check: it comes back to its start after one period.
    assert.match(await text("#member-checks"), /Comes back to its start after one period/);
    await page.click("#hill-hide");
    assert.ok(await page.isHidden("#hill-panel"));
    assert.ok(await page.isHidden(".legend .hill-only"));
    await page.keyboard.press("Home");
  });

  await step("with the stars held still the chosen orbit follows the Moon around", async () => {
    await page.click("#frame-inertial");
    await page.click("#fit-family");
    await shot("7-family-stars-held-still");
    await page.click("#frame-rotating");
    await page.click("#fit-family");
  });

  await step("another family loads, and one already seen comes back at once", async () => {
    await page.selectOption("#family", "dro");
    await page.waitForFunction(
      () => document.getElementById("member-title").textContent === "Orbit 1 of 8",
      null,
      { timeout: 60_000 },
    );
    assert.match(page.url(), /#orbits\/dro$/);
    assert.equal(await text("#member-verdict"), "Stable");
    assert.match(await text("#family-count"), /^6 of 8 orbits/);
    await shot("8-retrograde");
    const asked = Date.now();
    await page.selectOption("#family", "halo-l2-s");
    await page.waitForFunction(
      () => document.getElementById("member-title").textContent === "Orbit 1 of 41",
    );
    assert.ok(Date.now() - asked < 3_000, "a family already loaded should not be measured again");
  });

  await step("computed from the model, the halos show where other families leave", async () => {
    assert.ok(await page.isVisible("#source-field"));
    assert.equal(await page.getAttribute("#source-catalog", "aria-pressed"), "true");
    assert.ok(await page.isHidden("#branches"));
    await page.click("#source-computed");
    await page.waitForSelector("#family-status:not([hidden])");
    await page.waitForFunction(() => /Following the family: orbit \d+/.test(
      document.getElementById("family-status").textContent,
    ), null, { timeout: 60_000 });
    await page.waitForSelector("#member:not([hidden])", { timeout: FAMILY_TIMEOUT_MS });
    assert.match(page.url(), /#orbits\/halo-l2-s\/computed$/);
    assert.match(await text("#member-title"), /^Orbit 1 of 5\d$/);
    assert.match(await text("#family-source"), /computed by Orbitect from the model alone/);
    // Followed to the lunar surface and no further: the walk stops at the first
    // orbit that dips below it, so only the last one fails that check.
    await page.focus("#along-slider");
    await page.keyboard.press("End");
    const surface = page.locator("#member-checks li", { hasText: "surface" });
    assert.match(await surface.textContent(), /Fail.*below the surface/);
    await page.keyboard.press("ArrowLeft");
    assert.match(await surface.textContent(), /Pass.*above the surface/);
    // Three branch points: a turning point and two period doublings.
    assert.equal(await page.locator("#along-marks button").count(), 3);
    assert.equal(await page.locator("#along-marks button.dead").count(), 1);
    const rows = page.locator("#branch-list li");
    assert.equal(await rows.count(), 3);
    assert.match(await rows.nth(0).textContent(), /Turning point.*10\.56 days.*Nothing leaves here/);
    assert.match(await rows.nth(1).textContent(), /Period doubling.*9\.61 days.*close after two laps/);
    assert.match(await rows.nth(2).textContent(), /Period doubling.*6\.09 days.*Butterfly orbits, southern/);
    assert.equal(await rows.nth(0).locator(".follow").count(), 0);
    await shot("9-branch-points");
  });

  await step("on the last branch point the butterflies are offered, and they leave the halos", async () => {
    await page.keyboard.press("Home");
    assert.ok(await page.isHidden("#member-branch"));
    await page.click("#along-marks button:nth-child(3)");
    assert.match(await text("#member-branch"), /Period doubling\. Leaves here: Butterfly orbits, southern\./);
    assert.match(await text("#member-period"), /^6\.\d\d$/);
    await page.click("#member-branch .follow");
    await page.waitForFunction(
      () => document.getElementById("branch-title").textContent === "Butterfly orbits, southern"
        && !document.getElementById("member").hidden,
      null,
      { timeout: FAMILY_TIMEOUT_MS },
    );
    assert.match(page.url(), /#orbits\/halo-l2-s\/computed\/2$/);
    assert.match(await text("#family-back"), /Back to L2 halo orbits, southern/);
    assert.match(await text("#branch-hint"), /wings/);
    assert.ok(await page.isHidden("#source-field"));
    // Born with twice the halo's period, 12.18 days, on the orbit it left.
    assert.equal(await text("#member-title"), "Orbit 1 of 60");
    assert.equal(await text("#member-period"), "12.2");
    await page.focus("#along-slider");
    await page.keyboard.press("End");
    const last = Number(await text("#member-period"));
    assert.ok(last > 20, `the last butterfly takes ${last} days`);
    await shot("10-butterflies-leave-the-halos");
    await page.click("#family-back");
    await page.waitForFunction(() => document.getElementById("family-trail").hidden);
    assert.match(await text("#member-title"), /^Orbit 1 of 5\d$/);
    assert.match(page.url(), /#orbits\/halo-l2-s\/computed$/);
    await page.click("#source-catalog");
    await page.waitForFunction(
      () => document.getElementById("member-title").textContent === "Orbit 1 of 41",
    );
    assert.equal(await page.locator("#along-marks button").count(), 0);
  });

  await step("a family the engine cannot compute is offered from the catalog only", async () => {
    await page.selectOption("#family", "vertical-l1");
    await page.waitForFunction(
      () => document.getElementById("member-title").textContent === "Orbit 1 of 8",
      null,
      { timeout: 60_000 },
    );
    assert.ok(await page.isHidden("#source-field"));
    await page.selectOption("#family", "halo-l2-s");
    await page.waitForFunction(
      () => document.getElementById("member-title").textContent === "Orbit 1 of 41",
    );
  });

  await step("a computed family has an orbit at any period: the 7-day halo, found between the walk's", async () => {
    await page.click("#source-computed");
    await page.waitForFunction(() => /^Orbit 1 of 5\d$/.test(document.getElementById("member-title").textContent));
    const before = await text("#member-title");
    await page.fill("#jump-period", "7");
    await page.click("#jump-go");
    await page.waitForFunction(
      () => /found between the walk's orbits$/.test(document.getElementById("member-title").textContent),
      null,
      { timeout: FAMILY_TIMEOUT_MS },
    );
    assert.equal(await text("#member-period"), "7.00");
    // One more orbit in the family than before.
    const count = (title) => Number(title.match(/of (\d+)/)[1]);
    assert.equal(count(await text("#member-title")), count(before) + 1);
    assert.match(await text("#member-checks"), /Comes back to its start after one period/);
    await page.click("#source-catalog");
    await page.waitForFunction(() => document.getElementById("member-title").textContent === "Orbit 1 of 41");
  });

  await step("free transfers across the Moon: the section, its crossings and the zone's price", async () => {
    // Only a family with a partner across the Moon offers the search.
    assert.equal(await text("#transfers-show"), "Find free transfers to the L1 halo orbits, southern");
    await page.selectOption("#family", "dro");
    await page.waitForFunction(() => /^Orbit 1 of 8$/.test(document.getElementById("member-title").textContent));
    assert.ok(await page.isHidden("#transfers"));
    await page.selectOption("#family", "lyapunov-l1");
    await page.waitForFunction(() => /^Orbit 1 of \d+$/.test(document.getElementById("member-title").textContent));
    assert.equal(await text("#transfers-show"), "Find free transfers to the L2 Lyapunov orbits");
    await page.click("#source-computed");
    await page.waitForFunction(
      () => /^Orbit 1 of 60$/.test(document.getElementById("member-title").textContent),
      null,
      { timeout: FAMILY_TIMEOUT_MS },
    );
    // The first orbit is too low in energy: the way past L2 is shut.
    await page.click("#transfers-show");
    await page.waitForSelector("#transfers-error:not([hidden])", { timeout: FAMILY_TIMEOUT_MS });
    assert.match(await text("#transfers-error"), /the way past L2 is shut/);
    await page.click("#transfers-hide");
    // Orbit 9 has a Jacobi constant of 3.148, with the way across open.
    await page.focus("#along-slider");
    for (let k = 0; k < 8; k += 1) await page.keyboard.press("ArrowRight");
    assert.equal(await text("#member-title"), "Orbit 9 of 60");
    await page.click("#transfers-show");
    await page.waitForFunction(
      () => /Cutting the tube|Refining|Finding the L2/.test(document.getElementById("transfers-status").textContent),
      null,
      { timeout: 60_000 },
    );
    await page.waitForSelector("#transfers-result:not([hidden])", { timeout: FAMILY_TIMEOUT_MS });
    assert.match(
      await text("#transfers-headline"),
      /^2 free transfers to the L2 Lyapunov orbit with the same energy: 28\.4 and 28\.5 days, for no propellant at all\. With the 62,112 km keep-out zone, none/,
    );
    assert.equal(await page.locator("#transfers-section .meet").count(), 2);
    assert.ok((await page.locator("#transfers-section .crossing.leaving").count()) > 20);
    assert.ok((await page.locator("#transfers-section .crossing.arriving").count()) > 20);
    assert.match(await text("#transfers-caption"), /The plane through the Moon, below it/);
    assert.equal(await page.locator("#transfers-list li").count(), 2);
    assert.ok(await page.isVisible(".legend .transfers-only"));
    await shot("11a-free-transfers");
    // Pressing the second ring chooses it.
    await page.locator("#transfers-section .meet").nth(1).click();
    assert.match(await page.locator("#transfers-section .meet").nth(1).getAttribute("class"), /chosen/);
    assert.match(await page.locator("#transfers-list li").nth(1).getAttribute("class"), /chosen/);
    // Without the zone, both pass every check.
    await page.click("#orbit-advanced summary");
    await page.fill("#browse-keepout", "1800");
    assert.doesNotMatch(await text("#transfers-headline"), /keep-out/);
    assert.equal(await page.locator("#transfers-list li.pass").count(), 2);
    await page.fill("#browse-keepout", "62112");
    await page.click("#orbit-advanced summary");
    await page.click("#frame-inertial");
    await shot("11b-free-transfer-stars-held-still");
    await page.click("#frame-rotating");
    await page.click("#transfers-hide");
    assert.ok(await page.isHidden(".legend .transfers-only"));
  });

  await step("back on the first tab the solved flight is still there", async () => {
    await page.click("#tab-mission");
    assert.ok(await page.isHidden("#orbits-pane"));
    assert.ok(await page.isHidden("#along"));
    assert.ok(await page.isVisible("#result"));
    assert.ok(await page.isVisible("#timeline"));
    assert.equal(await text("#badge-mark"), "PASS");
    assert.doesNotMatch(page.url(), /#orbits/);
    await page.waitForFunction(() =>
      [...document.querySelectorAll("#labels .label")].some((label) => label.textContent === "Start"),
    );
    const labels = await page.locator("#labels .label").allTextContents();
    assert.ok(!labels.some((label) => /^Orbit \d/.test(label)));
  });

  await step("the trade view names the trip and starts its long search", async () => {
    await page.click("#tab-routes");
    assert.equal(await page.getAttribute("#tab-routes", "aria-selected"), "true");
    assert.ok(await page.isHidden("#mission-pane"));
    assert.ok(await page.isHidden("#timeline"));
    assert.ok(await page.isHidden("#viewbar"));
    assert.match(page.url(), /#routes$/);
    assert.equal(await text("#routes-trip"), "From the L2 halo orbit. Destination: Leave the Earth-Moon system.");
    assert.ok(await page.isHidden("#chart-card"));
    // Under advanced settings: how finely multiple shooting cuts the flight.
    assert.equal(await page.inputValue("#shooting_growth"), "1000");
    assert.equal(await page.locator("#shooting_growth option").count(), 3);
    assert.ok(await page.isEnabled("#shooting_growth"));
    await page.click("#compare");
    assert.ok(await page.isDisabled("#compare"));
    // Several solves and searches in a row: the first is the direct exit.
    await page.waitForFunction(
      () => /Direct exit with the keep-out zone/.test(document.getElementById("routes-status").textContent),
      null,
      { timeout: 30_000 },
    );
    // Leaving the tab sets the wait aside; the flight on the first tab is untouched.
    await page.click("#tab-mission");
    assert.ok(await page.isHidden("#routes-pane"));
    assert.ok(await page.isVisible("#viewbar"));
    assert.equal(await text("#badge-mark"), "PASS");
  });

  await step("solving again in the real solar system is offered with the extra, and refused for thrusters", async () => {
    await page.click("#tab-mission");
    if (await page.isHidden("#real-system-field")) return; // no extra installed here
    await page.evaluate(() => {
      document.querySelector("#advanced").open = true;
    });
    await page.check("#real_system");
    await page.click("#solve");
    await page.waitForSelector("#error:not([hidden])", { timeout: 15_000 });
    assert.match(await text("#error"), /needs one engine that points anywhere/);
    await page.uncheck("#real_system");
  });

  await step("holding the electric engine to its band is offered for that engine only", async () => {
    await page.click("#tab-mission");
    await page.evaluate(() => {
      document.querySelector("#advanced").open = true;
    });
    assert.ok(await page.isHidden("#hold-band-field"));
    await page.selectOption("#engine", "electric");
    assert.ok(await page.isVisible("#hold-band-field"));
    await page.selectOption("#engine", "thrusters");
    assert.ok(await page.isHidden("#hold-band-field"));
  });

  await step("when to leave: a month of departure dates, the cheapest ringed, a gap where none settled", async () => {
    await page.click("#when-to-leave summary");
    await page.click("#sweep-show");
    await page.waitForSelector("#sweep-chart:not([hidden])", { timeout: 15_000 });
    assert.ok((await page.locator("#sweep-chart circle.pass").count()) >= 5);
    assert.equal(await page.locator("#sweep-chart circle.best").count(), 1);
    assert.match(await text("#sweep-said"), /Cheapest: \d+ Jan, \d+ m\/s/);
  });

  await step("Earth orbits: every way from low Earth orbit to geostationary, drawn, with a porkchop", async () => {
    await page.click("#tab-earth");
    await page.waitForSelector("#earth-result:not([hidden])", { timeout: 20_000 });
    assert.ok(await page.isVisible("#earth-card"));
    assert.ok(await page.isHidden("#viewbar"));
    assert.equal(await page.locator("#earth-table tbody tr").count(), 5);
    assert.match(await text("#earth-headline"), /Least delta-v: Hohmann, 3,854 m\/s in 5\.3 hours/);
    assert.match(await text("#earth-headline"), /Least propellant: Spiral at 10 mm\/s\^2, 229 kg/);
    // Every option drawn and the Q-law preview, the chosen one bright; a spiral winds round many times.
    assert.equal(await page.locator("#earth-view path.route").count(), 6);
    await page.locator('#earth-table tbody tr[data-name="Spiral at 1 mm/s^2"]').click();
    assert.equal(await page.getAttribute('#earth-view path.chosen', "data-name"), "Spiral at 1 mm/s^2");
    assert.match(await text("#earth-view .caption"), /Spiral at 1 mm\/s\^2, 336 times round/);
    assert.match(await text("#earth-verdict"), /Edelbaum.s formula: about 336 revolutions, too many to solve/);
    // The porkchop: 48 by 48 cells, the cheapest ringed at the Hohmann cost.
    assert.equal(await page.locator("#earth-porkchop rect").count(), 48 * 48);
    assert.equal(await page.locator("#earth-porkchop circle.best").count(), 1);
    assert.match(await text("#earth-porkchop-said"), /The cheapest, ringed: 3,856 m\/s/);
    // A quick preview by the Q-law, drawn on request; a transfer's burns in its line.
    assert.match(await text("#earth-preview"), /A quick preview by the Q-law at 10 mm\/s\^2: 4,7\d\d m\/s in 8\.\d days/);
    await page.click("#earth-preview-draw");
    assert.equal(await page.getAttribute("#earth-view path.chosen", "data-name"), "Q-law at 10 mm/s^2");
    await page.locator('#earth-table tbody tr[data-name="Hohmann"]').click();
    assert.match(await text("#earth-verdict"), /Burns of 2,397 and 1,456 m\/s/);
  });

  await step("Earth orbits: another pair, a height typed in, and a refusal in plain words", async () => {
    await page.selectOption("#earth-from", "meo");
    assert.equal(await page.inputValue("#earth-from-km"), "20200");
    await page.click("#earth-go");
    await page.waitForFunction(() => /Hohmann, 788 m\/s/.test(document.querySelector("#earth-headline").textContent));
    await page.click("#earth-advanced summary");
    await page.fill("#earth-to-km", "100");
    assert.equal(await page.inputValue("#earth-to"), "custom");
    await page.click("#earth-go");
    await page.waitForSelector("#earth-error:not([hidden])");
    assert.match(await text("#earth-error"), /height must be between/);
    // Leaving the tab puts the drawing away.
    await page.click("#tab-mission");
    assert.ok(await page.isHidden("#earth-card"));
  });

  await step("Size the engine: the solver chooses the exhaust velocity, checked", async () => {
    await page.click("#tab-problems");
    await page.waitForSelector("#problem-result:not([hidden])", { timeout: 60_000 });
    assert.ok(await page.isVisible("#problem-card"));
    const free = page.locator('#problem-answers .problem-answer[data-label="Free choice"]');
    assert.match(await free.textContent(), /PASS.*Exhaust velocity15\.8km\/s.*Propellant135kg/s);
    assert.ok((await page.locator("#problem-view path.route.on").count()) >= 1);
  });

  await step("Size the engine: a limit on engine-on time, its cost and its price", async () => {
    await page.selectOption("#problem-question", "budget");
    assert.ok(await page.isVisible("#problem-budget-field"));
    await page.click("#problem-go");
    await page.waitForSelector('#problem-answers .problem-answer[data-label="With the limit"]', { timeout: 60_000 });
    assert.match(await text("#problem-lines"), /The limit costs 3\.\d kg of propellant/);
    assert.match(await text("#problem-lines"), /Each extra hour of engine time would save/);
  });

  await step("Size the engine for the escape: a level out of range is refused in plain words", async () => {
    await page.click("#tab-problems");
    await page.fill("#sizing-levels", "1000, 3000");
    await page.click("#sizing-go");
    await page.waitForSelector("#sizing-error:not([hidden])");
    assert.match(await text("#sizing-error"), /between 2,000 and 6,000 m\/s/);
    await page.fill("#sizing-levels", "2700, 3300, 4000");
  });

  await step("Size the engine: three phases on one tank, drawn in turn", async () => {
    await page.selectOption("#problem-question", "phases");
    await page.click("#problem-go");
    await page.waitForFunction(() => /Electric burn: 2\d\.\d minutes/.test(document.querySelector("#problem-lines").textContent), null, { timeout: 60_000 });
    assert.equal(await page.locator('#problem-view path[data-piece="Coast"]').count() > 0, true);
    await page.click("#tab-mission");
    assert.ok(await page.isHidden("#problem-card"));
  });

  await step("Between orbits: from the halo to the butterfly in three days, drawn and checked", async () => {
    await page.click("#tab-design");
    assert.ok(await page.isVisible("#design-pane"));
    assert.equal(await page.inputValue("#design-from"), "halo_l2_southern");
    assert.equal(await page.inputValue("#design-to"), "butterfly_northern");
    await page.click("#design-advanced summary");
    await page.fill("#design-days", "3");
    await page.click("#design-go");
    await page.waitForSelector("#design-result:not([hidden])", { timeout: 600_000 });
    assert.match(await text("#design-headline"), /Cheapest direct route: \d{3} m\/s in 3\.0 days, \d+ kg/);
    assert.ok((await page.locator('#design-table tbody tr[data-kind="direct"]').count()) >= 1);
    assert.match(await text("#design-verdict"), /PASS · It can be flown and it is a local optimum/);
    assert.match(await text("#design-low-energy"), /not searched: .* is stable/);
    // The three-body porkchop behind the direct routes.
    assert.ok(await page.isVisible("#design-scan-field"));
    assert.ok((await page.locator("#design-scan rect").count()) > 0);
    assert.match(await text("#design-scan-said"), /In 3\.0 days: \d+ of 64 pairs of places have a coast/);
    // Two different orbits, said plainly.
    await page.selectOption("#design-to", "halo_l2_southern");
    await page.click("#design-go");
    await page.waitForSelector("#design-error:not([hidden])");
    assert.match(await text("#design-error"), /two different orbits/);
    await page.click("#tab-mission");
  });

  await step("Leave for good: the planner is offered, and a bad mass is refused in plain words", async () => {
    await page.click("#tab-leave");
    assert.ok(await page.isVisible("#leave-pane"));
    assert.equal(await page.inputValue("#leave-orbit"), "halo_l2_southern");
    await page.fill("#leave-mass", "0");
    await page.click("#leave-go");
    await page.waitForSelector("#leave-error:not([hidden])");
    assert.match(await text("#leave-error"), /mass must be positive/);
    await page.fill("#leave-mass", "1000");
    await page.click("#tab-mission");
  });

  await step("learned starts find an escape live, and refuse numbers outside the examples", async () => {
    await page.click("#tab-problems");
    await page.waitForSelector("#learn:not([hidden])", { timeout: 15_000 });
    await page.fill("#learn-thrust", "2.0");
    await page.click("#learn-go");
    await page.waitForSelector("#learn-error:not([hidden])");
    assert.match(await text("#learn-error"), /cover a thrust of 0\.9 to 1\.5/);
    await page.fill("#learn-thrust", "1.1");
    await page.click("#learn-go");
    await page.waitForSelector("#learn-result:not([hidden])", { timeout: 240_000 });
    assert.equal(await text("#learn-mark"), "PASS");
    assert.ok((await page.locator("#learn-candidates tbody tr").count()) >= 3);
    await page.click("#tab-mission");
  });

  await step("the default electric engine says the least thrust its escape needs, and draws it", async () => {
    await page.click("#tab-mission");
    await page.selectOption("#start", "halo_l2_southern");
    await page.selectOption("#engine", "electric");
    await page.click("#solve");
    await page.waitForSelector("#error:not([hidden])", { timeout: 300_000 });
    assert.match(await text("#error"), /needs at least 0\.53 N \(yours: 0\.245 N\), flat out for the first 5\.7 days/);
    assert.match(await text("#error"), /smaller keep-out zone or a lighter spacecraft/);
    assert.ok(await page.isVisible("#least-thrust-draw"));
    assert.match(await text("#least-thrust-note"), /^At 0\.53 N, amber where it runs flat out/);
    await page.click("#least-thrust-draw");
    await page.selectOption("#engine", "thrusters");
  });

  await step("an engine that cannot throttle is offered for one engine only", async () => {
    await page.click("#tab-mission");
    await page.evaluate(() => {
      document.getElementById("advanced").open = true;
    });
    assert.ok(await page.isHidden("#on-off-field"));
    await page.selectOption("#engine", "single");
    assert.ok(await page.isVisible("#on-off-field"));
    await page.selectOption("#engine", "electric");
    assert.ok(await page.isHidden("#on-off-field"));
    await page.selectOption("#engine", "thrusters");
    await page.evaluate(() => {
      document.getElementById("advanced").open = false;
    });
  });

  await step("Keep station flies the trials live, and adds a leg to the budget", async () => {
    await page.click("#tab-keep");
    assert.equal(await page.inputValue("#keep-orbit"), "nrho_9_2_l2_southern");
    await page.fill("#keep-trials", "1");
    await page.click("#keep-advanced summary");
    await page.fill("#keep-revolutions", "1");
    await page.click("#keep-go");
    await page.waitForSelector("#keep-result:not([hidden])", { timeout: 120_000 });
    assert.match(await text("#keep-mark"), /^(PASS|FAIL)$/);
    assert.match(await text("#keep-lines"), /a year on average/);
    await page.fill("#keep-years", "2");
    await page.click("#keep-to-budget");
    await page.waitForSelector("#budget-pane:not([hidden])");
    await page.waitForFunction(() => document.querySelectorAll("#budget-legs tbody tr").length === 3);
    assert.equal(await page.inputValue("#budget-legs tbody tr:nth-child(3) input[type=text]"), "Station-keeping, 2 years");
    assert.match(await text("#budget-legs"), /Monte Carlo, 1 trials, p95 per year/);
    await page.click("#tab-keep");
    await page.fill("#keep-revolutions", "12");
    await page.fill("#keep-trials", "10");
    await page.click("#keep-advanced summary");
  });

  await step("Mission budget answers from the server, with an arrival and the tank checked", async () => {
    await page.click("#tab-budget");
    await page.click("#budget-arrive");
    await page.waitForFunction(() => document.querySelectorAll("#budget-legs tbody tr").length === 4);
    assert.match(await text("#budget-legs"), /patched conic, arriving at 0\.9 km\/s/);
    await page.waitForFunction(() => document.querySelector("#budget-mark")?.textContent === "PASS");
    await page.fill("#budget-tank", "100");
    await page.dispatchEvent("#budget-tank", "change");
    await page.waitForFunction(() => document.querySelector("#budget-mark")?.textContent === "FAIL");
    assert.match(await text("#budget-verdict"), /kg more than the 100\.0 kg on board/);
    await page.fill("#budget-tank", "");
    await page.dispatchEvent("#budget-tank", "change");
    await page.click("#tab-mission");
  });

  await step("an orbit is carried into the model with the Sun live, and drawn beside the original", async () => {
    await page.click("#tab-orbits");
    await page.waitForSelector("#member:not([hidden])", { timeout: 60_000 });
    await page.click("#carry-go");
    await page.waitForSelector("#carry-badge:not([hidden])", { timeout: 120_000 });
    assert.equal(await text("#carry-mark"), "PASS");
    assert.match(await text("#carry-verdict"), /^Carried over \d+ days with the Sun: it moved up to/);
    await page.click("#tab-mission");
  });

  await step("a link to a family opens the browser on it", async () => {
    await page.goto(`${base}#orbits/lyapunov-l3`);
    await page.reload();
    await page.waitForSelector("html[data-ready=true]", { timeout: 20_000 });
    await page.waitForSelector("#member:not([hidden])", { timeout: 60_000 });
    assert.equal(await page.inputValue("#family"), "lyapunov-l3");
    assert.equal(await page.getAttribute("#tab-orbits", "aria-selected"), "true");
    assert.equal(await text("#member-title"), "Orbit 1 of 8");
    assert.ok(await page.isHidden("#mission-pane"));
  });

  assert.deepEqual(errors, []);
  console.log(`\n${steps.length} steps passed`);
} catch (error) {
  failed = true;
  console.error(`\nFAILED after ${steps.length} steps\n`, error);
} finally {
  if (browser) await browser.close();
  server.kill();
}
process.exit(failed ? 1 : 0);
