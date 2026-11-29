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
  page.on("requestfailed", (request) => errors.push(`request failed: ${request.url()}`));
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

  await step("the default mission solves to the MOONSET answer and passes", async () => {
    await page.click("#solve");
    await page.waitForSelector("#status:not([hidden])");
    assert.ok(await page.isDisabled("#solve"));
    await page.waitForSelector("#result:not([hidden])", { timeout: SOLVE_TIMEOUT_MS });
    // MOONSET Part 1: 264.7 m/s in the thesis, 264.6 m/s from this engine.
    const deltaV = Number(await text("#delta-v"));
    assert.ok(Math.abs(deltaV - 264.7) / 264.7 < 0.01, `delta-v ${deltaV} m/s`);
    const propellant = Number(await text("#propellant"));
    assert.ok(Math.abs(propellant - 84.4) / 84.4 < 0.01, `propellant ${propellant} kg`);
    const days = Number(await text("#duration"));
    assert.ok(days > 40 && days < 46, `flight time ${days} days`);
    assert.equal(await text("#badge-mark"), "PASS");
    assert.equal(await text("#verdict"), "The trajectory can be flown");
    assert.match(await text("#burn-summary"), /in one burn/);
    assert.ok(await page.isEnabled("#solve"));
  });

  await step("the report behind the badge lists every check, all passed", async () => {
    assert.equal(await page.locator("#reports .report").count(), 1);
    assert.match(await text("#reports .report summary"), /Can it be flown\?.*checks.*Pass/);
    await page.click("#reports .report summary");
    const rows = await page.locator("#reports .check-list li").count();
    assert.ok(rows >= 8, `only ${rows} checks`);
    assert.equal(await page.locator("#reports .check-list li.pass").count(), rows);
    assert.match(await text("#reports"), /Lunar keepout: smallest margin/);
    assert.match(await text("#reports"), /flown through the propagator/);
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
