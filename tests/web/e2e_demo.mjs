// Browser smoke test of the static demo: export it with the real solver, serve the
// files with a plain file server, and check that the page works without the API.
//
//   node tests/web/e2e_demo.mjs
//
// Needs Python with orbitect installed (the web extra is not needed) and Node with
// Playwright and Chromium. Environment: PYTHON chooses the interpreter;
// ORBITECT_E2E_SHOTS names a folder to save screenshots in.

import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";

const { chromium } = createRequire(import.meta.url)("playwright");

const PYTHON = process.env.PYTHON || "python";
const SHOTS = process.env.ORBITECT_E2E_SHOTS;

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

async function untilUp(url) {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    try {
      if ((await fetch(url)).ok) return;
    } catch {
      // Not listening yet.
    }
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  throw new Error("the file server did not come up");
}

let passed = 0;
async function step(name, action) {
  await action();
  passed += 1;
  console.log(`ok  ${name}`);
}

const site = mkdtempSync(join(tmpdir(), "orbitect-demo-"));
let server;
let browser;
let failed = false;
try {
  // Two starts: one that solves, and one the default keep-out zone refuses. Two
  // families: the one the browser opens on, and one with orbits either side of the zone.
  const chosen = ["--start", "halo_l2_southern", "--start", "low_prograde_eastern"];
  chosen.push("--family", "halo-l2-s", "--family", "dro", "--family", "lyapunov-l1");
  // And the halos computed from the model, with the butterflies that leave them, and
  // the L1 Lyapunov orbits with the free transfers across the Moon from one of them.
  chosen.push("--computed", "halo-l2-s", "--computed", "halo-l2-s.2", "--computed", "lyapunov-l1");
  chosen.push("--transfers", "lyapunov-l1.computed");
  // And the tubes of one near-rectilinear halo orbit, leaving and arriving.
  chosen.push("--tubes", "halo-l2-s.m32");
  // The reference trip's trade, with two of its four kinds of answer to keep this quick:
  // the direct exits and the burns aimed by the manifold.
  chosen.push("--trade-kind", "direct", "--trade-kind", "aimed");
  const exported = spawnSync(PYTHON, ["-m", "orbitect.apps.web.demo", site, ...chosen], {
    stdio: "inherit",
  });
  assert.equal(exported.status, 0, "the export failed");

  const port = await freePort();
  server = spawn(PYTHON, ["-m", "http.server", String(port), "--bind", "127.0.0.1", "--directory", site], {
    stdio: "ignore",
  });
  const base = `http://127.0.0.1:${port}/`;
  await untilUp(base);

  browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  const requests = [];
  page.on("pageerror", (error) => errors.push(`page error: ${error.message}`));
  page.on("requestfailed", (request) => errors.push(`request failed: ${request.url()}`));
  page.on("request", (request) => requests.push(new URL(request.url()).pathname));
  const text = (selector) => page.textContent(selector);

  await step("the demo page loads and says it is a demo", async () => {
    await page.goto(base);
    await page.waitForSelector("html[data-ready=true]", { timeout: 20_000 });
    assert.ok(await page.isVisible("#demo-note"));
    assert.match(await text("#demo-note"), /computed ahead of time/);
    assert.equal(await page.locator("#start option").count(), 9);
    // Settings are shown but cannot be changed: answers exist only for the defaults.
    await page.click("#advanced summary");
    assert.ok(await page.isDisabled("#thrust_n"));
    assert.ok(await page.isDisabled("#max_days"));
    assert.equal(await page.inputValue("#mass_kg"), "1000");
    assert.ok(await page.isHidden("#reset"));
    await page.click("#advanced summary");
  });

  await step("a precomputed mission shows its checked answer", async () => {
    await page.click("#solve");
    await page.waitForSelector("#result:not([hidden])", { timeout: 15_000 });
    const deltaV = Number(await text("#delta-v"));
    assert.ok(Math.abs(deltaV - 264.7) / 264.7 < 0.01, `delta-v ${deltaV} m/s`);
    assert.equal(await text("#badge-mark"), "PASS");
    assert.equal(await page.locator("#reports .report.pass").count(), 2);
    assert.ok(await page.isVisible("#prices"));
    assert.ok(await page.isVisible("#timeline"));
    // Sunlight along the flight: the reference escape never passes into shadow.
    assert.match(await text("#sunlight"), /^In sunlight for the whole flight/);
    assert.equal(await text("#shadow-hours"), "0.0");
    // The low-energy baseline under the answer, and the shipped route search.
    assert.match(await text("#baseline"), /^Low-energy baseline: No single burn of 0\.5 to 50 m\/s reaches the goal by coasting/);
    await page.click("#search-go");
    await page.waitForSelector("#search-result:not([hidden])", { timeout: 15_000 });
    assert.match(await text("#search-verdict"), /^No cheaper route found nearby/);
    // Two of the shipped search's eight starts ran out of time: said, with a longer search offered.
    assert.match(await text("#search-verdict"), /2 of 8 starts ran out of time \(150 s a solve\); a longer search may find a cheaper route\.$/);
    assert.ok(await page.isVisible("#search-longer"));
    await page.click("#search-longer");
    await page.waitForSelector("#search-error:not([hidden])");
    assert.match(await text("#search-error"), /longer search is not part of the demo/);
    assert.ok((await page.locator("#search-answers tbody tr").count()) >= 1);
    assert.ok((await page.locator("#search-solves tbody tr").count()) >= 8);
    // After the engine is off, and if it stopped early: precomputed like the rest.
    assert.equal(await page.locator('#coast-rows li:not([data-model="ephemeris"])').count(), 2);
    assert.equal(await page.locator("#stop-choices button").count(), 4);
    await page.locator("#stop-choices button").last().click();
    assert.equal(await page.locator("#stop-rows li").count(), 2);
    // The full ephemeris: a third coast if the demo was made with the extra, else a note.
    const dated = await page.locator('#coast-rows li[data-model="ephemeris"]').count();
    assert.ok(dated === 1 || /needs the optional extra/.test(await text("#ephemeris-note")));
    if (SHOTS) {
      mkdirSync(SHOTS, { recursive: true });
      await page.waitForTimeout(4500);
      await page.screenshot({ path: `${SHOTS}/demo.png` });
    }
  });

  await step("the Moon's measured gravity is a setting, its answer shown beside the point Moon", async () => {
    await page.click("#advanced summary");
    await page.selectOption("#moon_field_degree", "4");
    await page.click("#solve");
    await page.waitForSelector("#field-solve:not([hidden])", { timeout: 15_000 });
    const row = await text("#field-solve-row");
    assert.match(row, /^PASS\s*With the Moon's measured gravity \(degree 4\): 264\.\d m\/s, within 0\.1 m\/s of with the Moon as a point/);
    assert.equal(await page.locator("#field-solve-row button.draw").count(), 1);
    // Another degree is not in the demo, and says so.
    await page.selectOption("#moon_field_degree", "8");
    await page.click("#solve");
    await page.waitForSelector("#error:not([hidden])");
    assert.match(await text("#error"), /not part of the demo/);
    await page.selectOption("#moon_field_degree", "0");
    await page.click("#advanced summary");
  });

  await step("the robust plan is in the demo: both plans' test cases, and its flights drawn", async () => {
    await page.click("#tab-mission");
    await page.evaluate(() => {
      document.getElementById("advanced").open = true;
    });
    await page.check("#robust");
    await page.click("#solve");
    await page.waitForSelector("#robust-result:not([hidden])", { timeout: 15_000 });
    assert.match(await text("#robust-row"), /^PASS\s*Robust: survives 112 of 112 test cases, against 5 for the plan as solved\. It costs 7\.\d% more/);
    assert.equal(await page.locator("#robust-cases tbody tr").count(), 112);
    await page.click("#robust-draw");
    await page.uncheck("#robust");
    await page.evaluate(() => {
      document.getElementById("advanced").open = false;
    });
  });

  await step("learned starts are in the demo: the comparison, and the shipped escape found from them", async () => {
    await page.click("#tab-problems");
    await page.waitForSelector("#learn:not([hidden])", { timeout: 15_000 });
    assert.equal(await page.locator("#learn-comparison tbody tr").count(), 3);
    assert.match(await text("#learn-comparison"), /Nearest solved example12 of 12/);
    assert.match(await text("#learn-network"), /pip install "orbitect\[learn\]"/);
    await page.click("#learn-go");
    await page.waitForSelector("#learn-result:not([hidden])", { timeout: 15_000 });
    assert.equal(await text("#learn-mark"), "PASS");
    assert.match(await text("#learn-verdict"), /^237\.\d m\/s in 41\.\d days\. 3 of 3 starts/);
    await page.fill("#learn-thrust", "1.0");
    await page.click("#learn-go");
    await page.waitForSelector("#learn-error:not([hidden])");
    assert.match(await text("#learn-error"), /not in the demo|Only the escape at 1\.2/);
    await page.fill("#learn-thrust", "1.2");
    await page.click("#tab-mission");
  });

  await step("the second destination is there too", async () => {
    await page.selectOption("#destination", "leave_and_stay_out");
    await page.click("#solve");
    await page.waitForSelector("#result:not([hidden])", { timeout: 15_000 });
    assert.equal(await text("#badge-mark"), "PASS");
    assert.match(await text("#reports"), /Final Jacobi constant/);
  });

  await step("a refused mission gives the solver's own reason", async () => {
    await page.selectOption("#start", "low_prograde_eastern");
    await page.click("#solve");
    await page.waitForSelector("#error:not([hidden])");
    assert.match(await text("#error"), /inside the 62,112 km keep-out zone/);
  });

  await step("a mission left out of the demo says so", async () => {
    await page.selectOption("#start", "distant_retrograde");
    await page.click("#solve");
    await page.waitForSelector("#error:not([hidden])");
    assert.match(await text("#error"), /not part of the demo/);
    assert.ok(await page.isHidden("#result"));
  });

  await step("the orbit browser shows a precomputed family", async () => {
    await page.click("#tab-orbits");
    await page.waitForSelector("#member:not([hidden])", { timeout: 15_000 });
    assert.equal(await page.locator("#family option").count(), 42);
    assert.equal(await page.inputValue("#family"), "halo-l2-s");
    assert.equal(await text("#member-title"), "Orbit 1 of 41");
    assert.equal(await text("#member-closest"), "51,650");
    assert.match(await text("#family-count"), /^0 of 41 orbits/);
    assert.equal(await page.locator("#along-strip i").count(), 41);
    // The first orbit carried into the model with the Sun, as shipped.
    await page.click("#carry-go");
    await page.waitForSelector("#carry-badge:not([hidden])", { timeout: 15_000 });
    assert.equal(await text("#carry-mark"), "PASS");
    assert.match(await text("#carry-verdict"), /^Carried over 91 days with the Sun: it moved up to 9,1\d\d km/);
    await page.focus("#along-slider");
    await page.keyboard.press("ArrowRight");
    assert.equal(await text("#member-title"), "Orbit 2 of 41");
    // Another orbit is not carried in the demo, and says so.
    await page.click("#carry-go");
    await page.waitForSelector("#carry-error:not([hidden])");
    assert.match(await text("#carry-error"), /is in the demo/);
    if (SHOTS) {
      await page.waitForTimeout(1500);
      await page.screenshot({ path: `${SHOTS}/demo-family.png` });
    }
  });

  await step("an orbit's tubes are in the demo, and an orbit without them says so", async () => {
    await page.click("#tubes-show");
    await page.waitForSelector("#tubes-error:not([hidden])");
    assert.match(await text("#tubes-error"), /tubes are not part of the demo/);
    await page.evaluate(() => {
      const slider = document.getElementById("along-slider");
      slider.value = 2.05;
      slider.dispatchEvent(new Event("input", { bubbles: true }));
      slider.dispatchEvent(new Event("change", { bubbles: true }));
    });
    assert.equal(await text("#member-title"), "Orbit 33 of 41");
    await page.click("#tubes-show");
    await page.waitForSelector("#tubes-result:not([hidden])");
    const zone = page.locator('#tubes-endings tr[data-ending="keepout"] td');
    assert.deepEqual(await zone.allTextContents(), ["Enters the keep-out zone", "48", "–"]);
    assert.match(await text("#tubes-push"), /along the direction of travel/);
    await page.click("#tubes-stable");
    await page.waitForFunction(
      () => /drift onto this orbit/.test(document.getElementById("tubes-lead").textContent),
    );
    if (SHOTS) {
      await page.waitForTimeout(1500);
      await page.screenshot({ path: `${SHOTS}/demo-tubes.png` });
    }
    await page.click("#tubes-hide");
  });

  await step("the forbidden region is in the demo, one shape for each range of energy", async () => {
    await page.click("#hill-show");
    await page.waitForSelector("#hill-result:not([hidden])");
    assert.match(await text("#hill-headline"), /^Open past the Moon/);
    assert.match(await text("#hill-note"), /The demo shows one shape for each range/);
    await page.$eval("#hill-energy", (slider) => {
      slider.value = slider.min;
      slider.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await page.waitForFunction(() => /Every gateway shut/.test(document.getElementById("hill-headline").textContent));
    if (SHOTS) await page.screenshot({ path: `${SHOTS}/demo-hill.png` });
    await page.click("#hill-hide");
  });

  await step("the keep-out zone can be moved in the demo: nothing is recomputed", async () => {
    await page.selectOption("#family", "dro");
    await page.waitForFunction(
      () => document.getElementById("member-title").textContent === "Orbit 1 of 8",
    );
    assert.match(await text("#family-count"), /^6 of 8 orbits/);
    await page.click("#orbit-advanced summary");
    await page.fill("#browse-keepout", "200000");
    assert.match(await text("#family-count"), /^5 of 8 orbits/);
  });

  await step("the computed halos and their butterflies are in the demo", async () => {
    await page.selectOption("#family", "halo-l2-s");
    await page.waitForFunction(
      () => document.getElementById("member-title").textContent === "Orbit 1 of 41",
    );
    await page.click("#source-computed");
    await page.waitForFunction(() => document.querySelectorAll("#along-marks button").length === 3);
    assert.equal(await page.locator("#branch-list li").count(), 3);
    await page.click("#along-marks button:nth-child(3)");
    assert.match(await text("#member-branch"), /Butterfly orbits, southern/);
    await page.click("#member-branch .follow");
    await page.waitForFunction(
      () => document.getElementById("branch-title").textContent === "Butterfly orbits, southern"
        && !document.getElementById("member").hidden,
    );
    assert.equal(await text("#member-title"), "Orbit 1 of 60");
    assert.equal(await text("#member-period"), "12.2");
    if (SHOTS) {
      await page.waitForTimeout(1500);
      await page.screenshot({ path: `${SHOTS}/demo-butterflies.png` });
    }
    // A branch the demo does not carry says so, and the way back still works.
    await page.click("#family-back");
    await page.waitForFunction(() => document.getElementById("family-trail").hidden);
    await page.click("#branch-list li:nth-child(2) .follow");
    await page.waitForSelector("#family-error:not([hidden])");
    assert.match(await text("#family-error"), /not part of the demo/);
  });

  await step("a family left out of the demo says so", async () => {
    await page.selectOption("#family", "lyapunov-l3");
    await page.waitForSelector("#family-error:not([hidden])");
    assert.match(await text("#family-error"), /not part of the demo/);
    assert.ok(await page.isHidden("#member"));
    assert.ok(await page.isHidden("#along"));
  });

  await step("Earth orbits are in the demo: the named pairs, and one solved and checked", async () => {
    await page.click("#tab-earth");
    await page.waitForSelector("#earth-result:not([hidden])", { timeout: 15_000 });
    assert.equal(await page.locator("#earth-table tbody tr").count(), 5);
    assert.match(await text("#earth-headline"), /Least delta-v: Hohmann, 3,854 m\/s/);
    assert.equal(await page.locator("#earth-porkchop rect").count(), 48 * 48);
    // The solved and checked trade is shipped with the package and copied in.
    await page.click("#earth-solve");
    await page.waitForSelector("#earth-table .mark", { timeout: 15_000 });
    assert.match(await text("#earth-verdict"), /Hohmann: PASS · Solved: it can be flown and it is a local optimum/);
    // A pair not in the demo says so.
    await page.click("#earth-advanced summary");
    await page.fill("#earth-to-km", "30000");
    await page.click("#earth-go");
    await page.waitForSelector("#earth-error:not([hidden])");
    assert.match(await text("#earth-error"), /not part of the demo/);
    await page.click("#tab-mission");
  });

  await step("the escape's engine sized is in the demo, confirmed on both sides", async () => {
    await page.click("#tab-problems");
    await page.click("#sizing-go");
    await page.waitForSelector("#sizing-result:not([hidden])", { timeout: 15_000 });
    assert.match(await text("#sizing-verdict"), /3,193 m\/s, 102\.35 kg\. Confirmed/);
    assert.equal(await page.locator("#sizing-table tbody tr").count(), 6);
    await page.click("#tab-mission");
  });

  await step("Size the engine is in the demo: every question at every power", async () => {
    await page.click("#tab-problems");
    await page.waitForSelector("#problem-result:not([hidden])", { timeout: 15_000 });
    await page.selectOption("#problem-question", "whole");
    await page.selectOption("#problem-power", "lower");
    await page.click("#problem-go");
    await page.waitForFunction(() => /split in two/.test(document.querySelector("#problem-lines").textContent));
    assert.match(await text("#problem-lines"), /exactly 7\.9 km\/s.*a whole answer, kept/s);
    // A limit not precomputed says so.
    await page.selectOption("#problem-question", "budget");
    await page.fill("#problem-budget", "70");
    await page.click("#problem-go");
    await page.waitForSelector("#problem-error:not([hidden])");
    assert.match(await text("#problem-error"), /This demo has each question at each engine power/);
    await page.click("#tab-mission");
  });

  await step("Between orbits: two designs are in the demo, and another pair says it is not", async () => {
    await page.click("#tab-design");
    await page.selectOption("#design-from", "nrho_9_2_l2_southern");
    await page.selectOption("#design-to", "low_lunar");
    await page.click("#design-go");
    await page.waitForSelector("#design-result:not([hidden])", { timeout: 15_000 });
    assert.match(await text("#design-headline"), /Cheapest direct route: 6\d\d m\/s/);
    assert.match(await text("#design-low-energy"), /a low lunar orbit is reached by a descent/);
    await page.selectOption("#design-to", "distant_retrograde");
    await page.click("#design-go");
    await page.waitForSelector("#design-error:not([hidden])");
    assert.match(await text("#design-error"), /not designed in the demo/);
    await page.click("#tab-mission");
  });

  await step("when to leave is in the demo: the shipped month of departure dates", async () => {
    await page.click("#tab-mission");
    await page.click("#when-to-leave summary");
    await page.click("#sweep-show");
    await page.waitForSelector("#sweep-chart:not([hidden])", { timeout: 15_000 });
    assert.ok((await page.locator("#sweep-chart circle").count()) >= 5);
    assert.ok(await page.isHidden("#sweep-run"));
  });

  await step("Leave for good is in the demo: the plan from the halo, each Sun angle listed", async () => {
    await page.click("#tab-leave");
    await page.click("#leave-go");
    await page.waitForSelector("#leave-result:not([hidden])", { timeout: 15_000 });
    assert.ok((await page.locator("#leave-options li").count()) >= 2);
    assert.match(await text("#leave-options"), /stays away for ten years at all 8 Sun angles/);
    assert.equal(await page.locator("#leave-angles li").count(), 8);
    assert.match(await text("#leave-angles"), /Sun-Earth gateway (open|shut) by/);
    assert.ok(!/PASS|FAIL/.test(await text("#leave-angles")));
    await page.click("#tab-mission");
  });

  await step("Keep station is in the demo: the Gateway's orbit, its trials and the drift", async () => {
    await page.click("#tab-keep");
    await page.click("#keep-go");
    await page.waitForSelector("#keep-result:not([hidden])", { timeout: 15_000 });
    assert.equal(await text("#keep-mark"), "PASS");
    assert.match(await text("#keep-verdict"), /^Held in all 10 trials for 12 revolutions/);
    assert.match(await text("#keep-lines"), /a year on average/);
    assert.match(await text("#keep-lines"), /Without burns the same start is lost after about/);
    assert.ok((await page.locator("#keep-chart rect.bar").count()) >= 1);
    // Other settings are not shipped, and say so.
    await page.fill("#keep-trials", "3");
    await page.click("#keep-go");
    await page.waitForSelector("#keep-error:not([hidden])");
    assert.match(await text("#keep-error"), /not in the demo|is in the demo/);
    await page.fill("#keep-trials", "10");
    // With the Sun at 30 degrees: the orbit carried into that model, shipped too.
    await page.check("#keep-sun");
    await page.click("#keep-go");
    await page.waitForFunction(() => /With the Sun at 30 degrees/.test(document.querySelector("#keep-lines")?.textContent ?? ""), null, { timeout: 15_000 });
    assert.match(await text("#keep-lines"), /moves up to [\d,]+ km from the original/);
    await page.uncheck("#keep-sun");
  });

  await step("Mission budget works in the demo: the Gateway mission, edits and the tank", async () => {
    await page.click("#tab-keep");
    await page.click("#keep-go");
    await page.waitForSelector("#keep-result:not([hidden])", { timeout: 15_000 });
    await page.fill("#keep-years", "5");
    await page.click("#keep-to-budget");
    await page.waitForSelector("#budget-pane:not([hidden])");
    assert.equal(await page.locator("#budget-legs tbody tr").count(), 3);
    assert.match(await text("#budget-legs"), /Monte Carlo, 10 trials, p95 per year/);
    await page.click("#budget-gateway");
    await page.waitForFunction(() => document.querySelector("#budget-legs tbody tr")?.textContent.includes("patched conic"), null, { timeout: 15_000 });
    assert.equal(await page.locator("#budget-legs tbody tr").count(), 3);
    assert.equal(await text("#budget-mark"), "PASS");
    assert.match(await text("#budget-verdict"), /^2\d\d\.\d m\/s and 7\d\.\d kg of propellant in all/);
    // The tank is checked in the page, the same way the engine does.
    await page.fill("#budget-tank", "50");
    await page.dispatchEvent("#budget-tank", "change");
    await page.waitForFunction(() => document.querySelector("#budget-mark")?.textContent === "FAIL");
    assert.match(await text("#budget-verdict"), /kg more than the 50\.0 kg on board/);
    await page.fill("#budget-tank", "");
    await page.dispatchEvent("#budget-tank", "change");
    // An arrival at another speed is not shipped.
    await page.fill("#budget-vinf", "1.2");
    await page.click("#budget-arrive");
    await page.waitForSelector("#budget-error:not([hidden])");
    assert.match(await text("#budget-error"), /Only the shipped arrival/);
    await page.click("#tab-mission");
  });

  await step("the trade chart puts every answer for the reference trip side by side", async () => {
    await page.click("#tab-mission");
    await page.selectOption("#start", "halo_l2_southern");
    await page.selectOption("#destination", "leave_earth_moon");
    await page.click("#tab-routes");
    assert.equal(await text("#routes-trip"), "From the L2 halo orbit. Destination: Leave the Earth-Moon system.");
    // The demo holds the standard arcs only, so the choice is shown but locked.
    assert.ok(await page.isDisabled("#shooting_growth"));
    await page.click("#compare");
    await page.waitForSelector("#chart-card:not([hidden])", { timeout: 15_000 });
    // Two direct exits and three aimed burns; the aimed ones need the zone gone.
    assert.equal(await page.locator("#trade-chart .mark").count(), 5);
    assert.equal(await page.locator('#trade-chart .mark[data-zone="true"]').count(), 1);
    assert.equal(await page.locator('#trade-chart .mark[data-kind="aimed"]').count(), 3);
    assert.equal(await page.locator("#trade-chart polyline.series").count(), 1);
    assert.match(await text("#trade-chart"), /Flight time, days.*Delta-v, m\/s.*Propellant/s);
    // The least delta-v that passed its checks, with the zone and without.
    assert.equal(await text("#cheapest-zone"), "264.6");
    assert.match(await text("#cheapest-zone-days"), /m\/s in 4[23] days/);
    assert.equal(await text("#cheapest-free"), "0.00068");
    assert.match(await text("#cheapest-free-days"), /m\/s in 150 days/);
    // It opens on the cheapest answer that obeys the zone, with its pass or fail.
    assert.match(await text("#route-detail"), /Direct, thrusting · With the keep-out zone/);
    assert.match(await text("#route-detail"), /PASS.*can be flown and is a local optimum/s);
    assert.match(await text("#route-detail"), /106\.\d\s*kg/);
    const aimed = page.locator('#routes-list li[data-kind="aimed"]');
    assert.match(await aimed.locator('.variant[data-zone="true"]').textContent(), /No answer.*0 of 60/);
    assert.equal(await aimed.locator('.variant[data-zone="false"] .point.pass').count(), 3);
    await aimed.locator('.variant[data-zone="false"] .point').last().click();
    assert.match(await text("#route-detail"), /A small burn, aimed · Without the keep-out zone/);
    assert.match(await text("#route-detail"), /PASS.*Flown through the propagator: it arrives/s);
    assert.match(await text("#route-detail"), /0\.23\s*g/);
    // Flown again with the Sun: it arrives, but the Sun alone would carry it away.
    assert.match(await text("#route-detail .sun-check"), /PASS.*With the Sun it arrives.*the Sun, not the burn, decides this route/s);
    // The same point can be chosen on the chart.
    await page.locator('#trade-chart .mark[data-kind="direct"][data-zone="false"]').click();
    assert.match(await text("#route-detail"), /Direct, thrusting · Without the keep-out zone/);
    assert.match(await text("#route-detail"), /227\.[78]/);
    if (SHOTS) {
      await page.waitForTimeout(500);
      await page.screenshot({ path: `${SHOTS}/demo-trade.png` });
    }
    // Another start orbit's trade is not in the demo.
    await page.click("#tab-mission");
    await page.selectOption("#start", "lyapunov_l1");
    await page.click("#tab-routes");
    assert.ok(await page.isHidden("#chart-card"));
    await page.click("#compare");
    await page.waitForSelector("#routes-error:not([hidden])");
    assert.match(await text("#routes-error"), /not part of the demo/);
  });

  await step("orbits between the computed ones are found live only, and the demo says so", async () => {
    await page.click("#tab-orbits");
    await page.selectOption("#family", "halo-l2-s");
    await page.click("#source-computed");
    await page.waitForFunction(() => /^Orbit 1 of \d+$/.test(document.getElementById("member-title").textContent));
    await page.fill("#jump-period", "7");
    await page.click("#jump-go");
    await page.waitForSelector("#between-status:not([hidden])");
    assert.match(await text("#between-status"), /found live/);
    await page.click("#source-catalog");
  });

  await step("free transfers are in the demo for one orbit, and others say where to look", async () => {
    await page.click("#tab-orbits");
    await page.selectOption("#family", "lyapunov-l1");
    await page.waitForFunction(() => /^Orbit 1 of \d+$/.test(document.getElementById("member-title").textContent));
    await page.click("#transfers-show");
    await page.waitForSelector("#transfers-error:not([hidden])");
    assert.match(
      await text("#transfers-error"),
      /not part of the demo\. .* try orbit 9 of this family computed from the model\./,
    );
    await page.click("#transfers-hide");
    await page.click("#source-computed");
    await page.waitForFunction(() => /^Orbit 1 of 60$/.test(document.getElementById("member-title").textContent));
    await page.focus("#along-slider");
    for (let k = 0; k < 8; k += 1) await page.keyboard.press("ArrowRight");
    await page.click("#transfers-show");
    await page.waitForSelector("#transfers-result:not([hidden])");
    assert.match(await text("#transfers-headline"), /^2 free transfers to the L2 Lyapunov orbit/);
    assert.equal(await page.locator("#transfers-section .meet").count(), 2);
    if (SHOTS) {
      await page.waitForTimeout(1500);
      await page.screenshot({ path: `${SHOTS}/demo-transfers.png` });
    }
    await page.click("#transfers-hide");
  });

  await step("the page never asked for the solve API", async () => {
    assert.deepEqual(requests.filter((path) => path.includes("/api/")), []);
    assert.ok(requests.some((path) => path.endsWith("/demo/manifest.json")));
    assert.ok(requests.some((path) => path.endsWith("/demo/families/dro.json")));
    assert.ok(requests.some((path) => path.endsWith("/demo/computed/halo-l2-s.2.json")));
    assert.ok(requests.some((path) => path.includes("/demo/hill/")));
    assert.ok(requests.some((path) => path.includes("/demo/transfers/")));
    assert.deepEqual(errors, []);
  });

  console.log(`\n${passed} steps passed`);
} catch (error) {
  failed = true;
  console.error(`\nFAILED after ${passed} steps\n`, error);
} finally {
  if (browser) await browser.close();
  if (server) server.kill();
  rmSync(site, { recursive: true, force: true });
}
process.exit(failed ? 1 : 0);
