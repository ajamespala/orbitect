// The 3D view: Earth, Moon, keep-out zone, and either a start orbit with its
// trajectory or a family of orbits drawn as a ribbon.
//
// Scene units are thousands of km, with z up as in the rotating frame. Everything
// that sits still in the rotating frame lives in one group. In the "stars held
// still" view that group is turned by the frame angle at the current time, and
// the trajectory, or the chosen orbit of a family, is redrawn point by point in
// the inertial frame.

import * as THREE from "three";

import { Line2 } from "../vendor/three/Line2.js";
import { LineGeometry } from "../vendor/three/LineGeometry.js";
import { LineMaterial } from "../vendor/three/LineMaterial.js";
import { OrbitControls } from "../vendor/three/OrbitControls.js";
import { frameAngle, pathToInertial } from "./frames.js";
import { inShadow } from "./sunlight.js";
import { farthestPoint, lapsToDraw, repeatPath, stabilityColor } from "./ribbon.js";
import { ending, endingColor, pointsToDraw, pushArrows } from "./tubes.js";
import { bracket, interpolate, levelsAt, sunDirection } from "./track.js";

const KM = 1e-3;
const BURNING_ABOVE = 0.01;

const COLOR = {
  background: 0x0a0d13,
  earth: 0x4f8fe6,
  moon: 0xc9ccd3,
  orbit: 0x45d0c1,
  burn: 0xffb347,
  shadow: 0x46506a,
  coast: 0xa9c9ff,
  zone: 0xff7a7a,
  guide: 0x5c6677,
  craft: 0xffffff,
  branch: 0xffffff,
  parent: 0x7d8798,
  forbidden: 0xc8b07e,
  target: 0xff9ad5,
  sun: 0xffd27a,
  stop: 0xb48cff,
};

// How far out the Sun's direction is drawn, in km: past the L2 point.
const SUN_RAY_KM = 600000;

// Looking from the -y side and above, so the Moon is to the right of the Earth.
const VIEW_DIRECTION = new THREE.Vector3(-0.12, -0.78, 0.61).normalize();

const flat = (rows) => {
  const out = new Float32Array(rows.length * 3);
  rows.forEach(([x, y, z], i) => out.set([x * KM, y * KM, z * KM], 3 * i));
  return out;
};

const easeInOut = (f) => (f < 0.5 ? 4 * f * f * f : 1 - (-2 * f + 2) ** 3 / 2);

function dotTexture() {
  const size = 64;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const context = canvas.getContext("2d");
  context.fillStyle = "#fff";
  context.beginPath();
  context.arc(size / 2, size / 2, size / 2 - 2, 0, 2 * Math.PI);
  context.fill();
  return new THREE.CanvasTexture(canvas);
}

function dispose(object) {
  object.traverse((node) => {
    if (node.geometry) node.geometry.dispose();
    if (node.material) node.material.dispose();
  });
  object.removeFromParent();
}

export class Viewer {
  constructor(canvas, labelLayer, { reducedMotion = false } = {}) {
    this.canvas = canvas;
    this.labelLayer = labelLayer;
    this.reducedMotion = reducedMotion;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(COLOR.background);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(36, 1, 1, 1e5);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(140, -620, 480);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.09;
    this.controls.minDistance = 3;
    this.controls.maxDistance = 40000;
    this.controls.target.set(190, 0, 0);
    this.controls.addEventListener("start", () => {
      this.flight = null;
    });

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x1a2030, 1.1));
    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(-1, -0.6, 0.5);
    this.scene.add(sun);

    this.rotating = new THREE.Group();
    this.scene.add(this.rotating);
    this.dot = dotTexture();
    this.labels = [];
    this.insets = { left: 0, right: 0, top: 0, bottom: 0 };
    this.mode = "rotating";
    this.time = 0;
    this.rate = 0;
    this.bodies = {};
    this.neighborhood = null;
    this.startOrbit = null;
    this.keepout = null;
    this.target = null;
    this.track = null;
    this.stop = null; // the coast after an early stop of the engine, when one is chosen
    this.design = null; // a designed transfer between two orbits
    this.ribbon = null;
    this.tubes = null;
    this.hill = null;
    this.transfer = null;
    this.flight = null;
    this.onTick = null;
    this.lastFrame = performance.now();

    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
    this.renderer.setAnimationLoop((now) => this.frame(now));
  }

  // --- Building blocks ---------------------------------------------------------------

  makeDot(color, pixels) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0], 3));
    const material = new THREE.PointsMaterial({
      color,
      map: this.dot,
      size: pixels,
      sizeAttenuation: false,
      transparent: true,
      alphaTest: 0.3,
      depthTest: false,
    });
    const points = new THREE.Points(geometry, material);
    points.renderOrder = 10;
    points.frustumCulled = false;
    return points;
  }

  makeCircle(radius, color, opacity, axis = "z") {
    const points = [];
    for (let i = 0; i < 256; i += 1) {
      const a = (i / 256) * 2 * Math.PI;
      const c = radius * Math.cos(a);
      const s = radius * Math.sin(a);
      points.push(axis === "z" ? [c, s, 0] : axis === "y" ? [c, 0, s] : [0, c, s]);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(points.flat(), 3));
    const material = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
    return new THREE.LineLoop(geometry, material);
  }

  makeLine(positions, { color, width, colors = null, opacity = 1 }) {
    const geometry = new LineGeometry();
    geometry.setPositions(positions);
    if (colors) geometry.setColors(colors);
    const material = new LineMaterial({
      color: colors ? 0xffffff : color,
      linewidth: width,
      vertexColors: Boolean(colors),
      transparent: opacity < 1,
      opacity,
    });
    const line = new Line2(geometry, material);
    line.frustumCulled = false;
    return line;
  }

  addLabel(text, anchor, kind, hideBelow = 0) {
    const element = document.createElement("div");
    element.className = `label ${kind}`;
    element.textContent = text;
    this.labelLayer.append(element);
    const label = { element, anchor, hideBelow };
    this.labels.push(label);
    return label;
  }

  removeLabel(label) {
    if (!label) return;
    label.element.remove();
    this.labels = this.labels.filter((other) => other !== label);
  }

  // --- What is shown -------------------------------------------------------------------

  /** Draw the system from an orbitect.options/1 "system" block. */
  setSystem(system) {
    this.rate = system.rotation_rate_rad_per_day;
    const colors = { Earth: COLOR.earth, Moon: COLOR.moon };
    for (const body of system.bodies) {
      const group = new THREE.Group();
      group.position.fromArray(body.position_km.map((v) => v * KM));
      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry(body.radius_km * KM, 48, 24),
        new THREE.MeshStandardMaterial({ color: colors[body.name], roughness: 0.9 }),
      );
      // The sphere's poles lie along its y-axis; stand them up along z.
      sphere.rotation.x = Math.PI / 2;
      // A dot of fixed size on screen stands in for the body when it is too small to see.
      const dot = this.makeDot(colors[body.name], body.name === "Earth" ? 7 : 5);
      group.add(sphere, dot);
      group.userData = { dot, radius: body.radius_km * KM };
      this.rotating.add(group);
      this.bodies[body.name] = group;
      this.addLabel(body.name, group, "body", body.name === "Moon" ? 46 : 0);
    }
    this.neighborhood = new THREE.Box3();
    this.pointLabels = {};
    for (const point of system.lagrange_points) {
      const dot = this.makeDot(COLOR.guide, 4);
      dot.position.fromArray(point.position_km.map((v) => v * KM));
      this.rotating.add(dot);
      this.pointLabels[point.name] = this.addLabel(point.name, dot, "point", 220);
      // L1 and L2, either side of the Moon, belong in the opening view.
      if (point.name === "L1" || point.name === "L2") this.neighborhood.expandByPoint(dot.position);
    }
    // The Moon's path around the barycenter: a circle in either frame.
    const moonPath = this.makeCircle(this.bodies.Moon.position.x, COLOR.guide, 0.35);
    this.scene.add(moonPath);
  }

  /** Draw a start orbit from an orbitect.orbit/1 document, or clear it with null. */
  setStartOrbit(orbit) {
    if (this.startOrbit) {
      this.removeLabel(this.startOrbit.label);
      dispose(this.startOrbit.group);
      this.startOrbit = null;
    }
    if (!orbit) return;
    const group = new THREE.Group();
    const positions = flat(orbit.position_km);
    group.add(this.makeLine(positions, { color: COLOR.orbit, width: 1.6, opacity: 0.9 }));
    const start = this.makeDot(COLOR.orbit, 7);
    start.position.fromArray(positions.slice(0, 3));
    group.add(start);
    this.rotating.add(group);
    const box = new THREE.Box3().setFromBufferAttribute(new THREE.BufferAttribute(positions, 3));
    this.startOrbit = { group, box, label: this.addLabel("Start", start, "start", 150) };
  }

  /**
   * Draw a designed transfer: the orbit left, the orbit reached and one route
   * between them, each a list of [x, y, z] km in the rotating frame. Null clears it.
   */
  setDesign(design) {
    if (this.design) {
      for (const label of this.design.labels) this.removeLabel(label);
      dispose(this.design.group);
      this.design = null;
    }
    if (!design) return;
    const group = new THREE.Group();
    const labels = [];
    const box = new THREE.Box3();
    const add = (points, style, text) => {
      if (!points || points.length < 2) return;
      const positions = flat(points);
      group.add(this.makeLine(positions, style));
      box.union(new THREE.Box3().setFromBufferAttribute(new THREE.BufferAttribute(positions, 3)));
      if (text) {
        const anchor = new THREE.Object3D();
        anchor.position.fromArray(positions.slice(0, 3));
        group.add(anchor);
        labels.push(this.addLabel(text, anchor, "point"));
      }
    };
    add(design.from, { color: COLOR.orbit, width: 1.6, opacity: 0.9 }, design.fromLabel ?? "Leave");
    add(design.to, { color: COLOR.target, width: 1.6, opacity: 0.9 }, design.toLabel ?? "Arrive");
    add(design.route, { color: COLOR.burn, width: 2.6 });
    this.rotating.add(group);
    this.design = { group, labels, box };
  }

  /** Draw the keep-out zone around a center, both in km. */
  setKeepout(centerKm, radiusKm) {
    if (this.keepout) {
      this.removeLabel(this.keepout.label);
      dispose(this.keepout.group);
      this.keepout = null;
    }
    if (!(radiusKm > 0)) return;
    const radius = radiusKm * KM;
    const group = new THREE.Group();
    group.position.fromArray(centerKm.map((v) => v * KM));
    const shell = new THREE.Mesh(
      new THREE.SphereGeometry(radius, 48, 24),
      new THREE.MeshBasicMaterial({
        color: COLOR.zone,
        transparent: true,
        opacity: 0.045,
        depthWrite: false,
        side: THREE.DoubleSide,
      }),
    );
    group.add(shell);
    for (const axis of ["x", "y", "z"]) group.add(this.makeCircle(radius, COLOR.zone, 0.22, axis));
    const top = new THREE.Object3D();
    top.position.set(0, 0, radius);
    group.add(top);
    this.rotating.add(group);
    const box = new THREE.Box3().setFromCenterAndSize(
      group.position,
      new THREE.Vector3(2 * radius, 2 * radius, 2 * radius),
    );
    this.keepout = { group, box, label: this.addLabel("Keep-out zone", top, "zone", 320) };
  }

  /** Draw the distance that counts as arrived, in km from the barycenter. */
  setTarget(radiusKm, text) {
    if (this.target) {
      this.removeLabel(this.target.label);
      dispose(this.target.group);
      this.target = null;
    }
    if (!(radiusKm > 0)) return;
    const group = new THREE.Group();
    group.add(this.makeCircle(radiusKm * KM, COLOR.guide, 0.5));
    const anchor = new THREE.Object3D();
    anchor.position.set(0, -radiusKm * KM, 0);
    group.add(anchor);
    this.scene.add(group);
    this.target = { group, label: this.addLabel(text, anchor, "point") };
  }

  /**
   * Draw the coast after an early stop of the engine from a coast's path
   * (rotating frame, km, days from departure), or clear it with null.
   */
  showStop(path) {
    if (this.stop) {
      dispose(this.stop.rotating);
      dispose(this.stop.inertial);
      this.stop = null;
    }
    if (path && path.t_days.length > 1) {
      // A path that says where its engine is on is drawn amber there.
      let colors = null;
      if (path.engine_on) {
        const burn = new THREE.Color(COLOR.burn);
        const other = new THREE.Color(COLOR.stop);
        colors = new Float32Array(path.t_days.length * 3);
        path.engine_on.forEach((on, i) => (on ? burn : other).toArray(colors, 3 * i));
      }
      const style = colors ? { width: 2.2, colors } : { color: COLOR.stop, width: 1.6, opacity: 0.85 };
      this.stop = {
        rotating: this.makeLine(flat(path.position_km), style),
        inertial: this.makeLine(flat(pathToInertial(path.position_km, path.t_days, this.rate)), style),
      };
      this.rotating.add(this.stop.rotating);
      this.scene.add(this.stop.inertial);
    }
    this.applyFrame();
  }

  /**
   * Draw a plan with flights of it in other cases, faintly round it, or clear them with null.
   * plan and each case: arrays of [x, y, z] km in the rotating frame.
   */
  showCases(plan, cases = []) {
    if (this.cases) {
      dispose(this.cases);
      this.cases = null;
    }
    if (!plan) return;
    const group = new THREE.Group();
    for (const points of cases) {
      if (points && points.length > 1) group.add(this.makeLine(flat(points), { color: COLOR.guide, width: 1.0, opacity: 0.35 }));
    }
    if (plan.length > 1) group.add(this.makeLine(flat(plan), { color: COLOR.stop, width: 2.2 }));
    this.cases = group;
    this.rotating.add(group);
    this.applyFrame();
  }

  /** Draw a solved trajectory from an orbitect.solve/1 document, or clear it with null. */
  setTrajectory(solve) {
    this.showStop(null);
    this.showCases(null);
    if (this.track) {
      dispose(this.track.rotating);
      dispose(this.track.inertial);
      dispose(this.track.craft);
      if (this.track.coast) {
        dispose(this.track.coast.rotating);
        dispose(this.track.coast.inertial);
      }
      this.track = null;
    }
    this.time = 0;
    this.applyFrame();
    if (!solve) return;
    const { t_days: times, position_km: positions } = solve.trajectory;
    const control = solve.control;
    const levels = levelsAt(control.t_days, control.acceleration_ms2, control.limit_ms2, times);
    const burn = new THREE.Color(COLOR.burn);
    const coast = new THREE.Color(COLOR.coast);
    const colors = new Float32Array(times.length * 3);
    // In the Earth's or the Moon's shadow the coast is drawn darker.
    const dark = inShadow(solve.sunlight, times.length);
    const night = new THREE.Color(COLOR.shadow);
    levels.forEach((level, i) => (level > BURNING_ABOVE ? burn : dark && dark[i] ? night : coast).toArray(colors, 3 * i));

    const style = { width: 2.6, colors };
    const rotating = this.makeLine(flat(positions), style);
    const inertial = this.makeLine(flat(pathToInertial(positions, times, this.rate)), style);
    this.rotating.add(rotating);
    this.scene.add(inertial);
    const craft = this.makeDot(COLOR.craft, 11);
    craft.renderOrder = 11;
    this.rotating.add(craft);
    const box = new THREE.Box3().setFromBufferAttribute(rotating.geometry.attributes.instanceStart);
    // After the engine is off: the coast in the model it was solved in, dimmer.
    const path = solve.coasts && solve.coasts[0] ? solve.coasts[0].path : null;
    let after = null;
    if (path && path.t_days.length > 1) {
      const dim = { color: COLOR.guide, width: 1.4, opacity: 0.7 };
      after = {
        rotating: this.makeLine(flat(path.position_km), dim),
        inertial: this.makeLine(flat(pathToInertial(path.position_km, path.t_days, this.rate)), dim),
      };
      this.rotating.add(after.rotating);
      this.scene.add(after.inertial);
    }
    this.track = { times, positions, control, rotating, inertial, craft, box, coast: after };
    this.applyFrame();
    this.setReveal(times[times.length - 1]);
    this.setTime(0);
  }

  /** Show the trajectory up to a time, in days; the rest stays hidden. */
  setReveal(tDays) {
    if (!this.track) return;
    const { times, rotating, inertial } = this.track;
    const segments = times.length - 1;
    const end = times[segments];
    const count = tDays >= end ? segments : tDays <= 0 ? 0 : bracket(times, tDays) + 1;
    rotating.geometry.instanceCount = count;
    inertial.geometry.instanceCount = count;
    // The coast after the engine is off appears once the flight is drawn.
    const { coast } = this.track;
    if (coast) {
      for (const line of [coast.rotating, coast.inertial]) {
        line.geometry.instanceCount = count === segments ? Infinity : 0;
      }
    }
  }

  /**
   * Draw the Sun's direction from a solve's model.sun block, or clear it with null.
   * It is a ray from the Earth-Moon center of mass that turns with time.
   */
  setSun(sun) {
    if (this.sun) {
      this.removeLabel(this.sun.label);
      dispose(this.sun.group);
      this.sun = null;
    }
    if (!sun) return;
    const group = new THREE.Group();
    group.add(this.makeLine([0, 0, 0, SUN_RAY_KM * KM, 0, 0], { color: COLOR.sun, width: 1.6, opacity: 0.8 }));
    const anchor = new THREE.Object3D();
    anchor.position.set(SUN_RAY_KM * KM, 0, 0);
    group.add(anchor);
    this.rotating.add(group);
    this.sun = { group, data: sun, label: this.addLabel("To the Sun", anchor, "point") };
    this.placeSun();
  }

  placeSun() {
    if (!this.sun) return;
    const direction = sunDirection(this.sun.data, this.time);
    if (direction) this.sun.group.rotation.z = Math.atan2(direction[1], direction[0]);
  }

  /** Move the spacecraft to a time, in days. Returns whether it is thrusting then. */
  setTime(tDays) {
    this.time = tDays;
    this.placeSun();
    if (!this.track) return false;
    const { times, positions, control, craft } = this.track;
    craft.position.fromArray(interpolate(times, positions, tDays).map((v) => v * KM));
    const u = interpolate(control.t_days, control.acceleration_ms2, tDays);
    const burning = Math.hypot(...u) / control.limit_ms2 > BURNING_ABOVE;
    craft.material.color.set(burning ? COLOR.burn : COLOR.craft);
    craft.material.size = burning ? 13 : 11;
    this.applyFrame();
    return burning;
  }

  /**
   * Draw a family of orbits from an orbitect.family/1 document as a ribbon, one
   * line per member colored by its stability, or clear it with null. The orbits
   * at its branch points are drawn in white. backdrop is the family this one
   * left, if any, drawn dimly behind it with the orbit where the two meet.
   */
  setRibbon(family, { backdrop = null } = {}) {
    if (this.ribbon) {
      for (const label of this.ribbon.labels) this.removeLabel(label);
      dispose(this.ribbon.group);
      if (this.ribbon.trace) dispose(this.ribbon.trace);
      this.ribbon = null;
    }
    if (!family) return;
    const group = new THREE.Group();
    const box = new THREE.Box3();
    const labels = [];
    const draw = (path, style) => {
      const positions = flat(path);
      const line = this.makeLine(positions, style);
      line.material.transparent = true;
      group.add(line);
      return { line, positions };
    };
    if (backdrop) {
      for (const member of backdrop.members) {
        draw(member.position_km, { color: COLOR.parent, width: 1, opacity: 0.3 });
      }
    }
    const lines = family.members.map((member) => {
      const { line, positions } = draw(member.position_km, {
        color: stabilityColor(member),
        width: 1.2,
      });
      box.union(new THREE.Box3().setFromBufferAttribute(new THREE.BufferAttribute(positions, 3)));
      return line;
    });
    // In white: the orbits where other families leave this one, and the orbit
    // where this one left its parent. A turning point, where nothing leaves, is
    // marked on the slider only.
    const meets = backdrop && family.parent ? [backdrop.bifurcations[family.parent.bifurcation]] : [];
    for (const point of [...family.bifurcations.filter((item) => item.leaves), ...meets]) {
      const { line } = draw(point.position_km, { color: COLOR.branch, width: 1.5, opacity: 0.9 });
      line.renderOrder = 3;
    }
    const marker = this.makeDot(COLOR.craft, 7);
    group.add(marker);
    this.rotating.add(group);
    const label = this.addLabel("", marker, "chosen");
    labels.push(label);
    this.ribbon = { family, group, lines, box, marker, label, labels, trace: null, chosen: -1 };
  }

  /**
   * Draw an orbit's tubes from an orbitect.manifold/1 document, or clear them
   * with null: each trajectory colored by how it ends, and arrows round the
   * orbit showing where a small burn does most and which way to point it. With
   * radiusKm the trajectories stop where they enter a zone of that radius
   * around the Moon; with null they are drawn whole.
   */
  setTubes(tubes, { radiusKm = null } = {}) {
    if (this.tubes) {
      this.removeLabel(this.tubes.label);
      dispose(this.tubes.rotating);
      dispose(this.tubes.inertial);
      this.tubes = null;
    }
    if (this.ribbon) this.dimRibbon(Boolean(tubes));
    if (!tubes) return;
    const rotating = new THREE.Group();
    const inertial = new THREE.Group();
    const box = new THREE.Box3();
    const moon = tubes.scene.moon.center_km;
    for (const trajectory of tubes.trajectories) {
      const count = pointsToDraw(trajectory, moon, radiusKm);
      if (count < 2) continue;
      const path = trajectory.position_km.slice(0, count);
      // Each trajectory starts beside the orbit at its own phase of the lap.
      const times = trajectory.t_days.slice(0, count).map((t) => t + trajectory.phase_days);
      const style = { color: endingColor(ending(trajectory, radiusKm)), width: 1.3, opacity: 0.6 };
      const smooth = (points) => {
        const curve = new THREE.CatmullRomCurve3(
          points.map(([x, y, z]) => new THREE.Vector3(x * KM, y * KM, z * KM)),
          false,
          "centripetal",
        );
        const drawn = curve.getPoints(4 * points.length);
        const positions = new Float32Array(drawn.length * 3);
        drawn.forEach((point, i) => point.toArray(positions, 3 * i));
        return positions;
      };
      const positions = smooth(path);
      rotating.add(this.makeLine(positions, style));
      inertial.add(this.makeLine(smooth(pathToInertial(path, times, this.rate)), style));
      box.union(new THREE.Box3().setFromBufferAttribute(new THREE.BufferAttribute(positions, 3)));
    }
    // Arrows: longer where a burn starts more of the orbit's growing motion.
    const orbit = new THREE.Box3().setFromBufferAttribute(
      new THREE.BufferAttribute(flat(tubes.orbit.position_km), 3),
    );
    const reach = 0.22 * orbit.getSize(new THREE.Vector3()).length();
    const { arrows, best } = pushArrows(tubes);
    let anchor = null;
    arrows.forEach((row, k) => {
      const from = new THREE.Vector3(...row.position_km.map((v) => v * KM));
      const along = new THREE.Vector3(...row.direction).normalize();
      const length = Math.max(0.12, row.gain) * reach;
      const color = k === best ? COLOR.craft : COLOR.burn;
      const arrow = new THREE.ArrowHelper(along, from, length, color, 0.28 * length, 0.12 * length);
      arrow.line.material.transparent = true;
      arrow.line.material.opacity = k === best ? 1 : 0.75;
      rotating.add(arrow);
      if (k === best) {
        anchor = new THREE.Object3D();
        anchor.position.copy(from).addScaledVector(along, length);
        rotating.add(anchor);
      }
    });
    this.rotating.add(rotating);
    this.scene.add(inertial);
    this.tubes = { rotating, inertial, box, label: this.addLabel("Best place to burn", anchor, "push") };
    this.applyFrame();
  }

  /** With tubes on show, only the chosen orbit of the ribbon stays, so they can be seen. */
  dimRibbon(dim) {
    const { lines, chosen } = this.ribbon;
    lines.forEach((line, i) => {
      line.visible = !dim || i === chosen;
    });
  }

  /**
   * Bring one member of the ribbon forward and fade the members that enter a
   * sphere of radiusKm around the Moon.
   */
  styleRibbon(chosen, radiusKm) {
    if (!this.ribbon) return;
    const { family, lines, marker, label } = this.ribbon;
    lines.forEach((line, i) => {
      const outside = family.members[i].moon_closest_km > radiusKm;
      line.material.linewidth = i === chosen ? 3.6 : 1.2;
      line.material.opacity = i === chosen ? 1 : outside ? 0.9 : 0.36;
      line.renderOrder = i === chosen ? 5 : 1;
    });
    if (chosen !== this.ribbon.chosen) {
      const member = family.members[chosen];
      // The label sits at the orbit's far point from the Moon, clear of the Moon's own.
      const moon = family.scene.moon.center_km;
      const far = member.position_km[farthestPoint(member.position_km, moon)];
      marker.position.fromArray(far.map((v) => v * KM));
      label.element.textContent = `Orbit ${chosen + 1}`;
      // The same orbit with the stars held still. It no longer closes on itself:
      // lap after lap it follows the Moon around the Earth, so a month of it is drawn.
      if (this.ribbon.trace) dispose(this.ribbon.trace);
      const flown = repeatPath(member, lapsToDraw(member.period_days, this.rate));
      const inertial = pathToInertial(flown.positions, flown.times, this.rate);
      this.ribbon.trace = this.makeLine(flat(inertial), {
        color: stabilityColor(member),
        width: 2.4,
      });
      this.scene.add(this.ribbon.trace);
      this.ribbon.chosen = chosen;
    }
    this.applyFrame();
  }

  /**
   * Draw the region a spacecraft with one Jacobi constant can never enter, from an
   * orbitect.hill/1 document, or clear it with null: the zero-velocity surface as
   * a faint shell and its outline in the plane of the Moon's orbit. It belongs to
   * the rotating frame, so it is hidden while the stars are held still.
   */
  setHill(hill) {
    if (this.hill) {
      dispose(this.hill.group);
      this.hill = null;
    }
    // Each libration point says whether its gateway is open at this energy.
    for (const [name, label] of Object.entries(this.pointLabels ?? {})) {
      const open = hill ? hill.open[name] : undefined;
      label.element.textContent = open === undefined ? name : `${name} ${open ? "open" : "shut"}`;
      label.element.classList.toggle("open", open === true);
      label.element.classList.toggle("shut", open === false);
      label.hideBelow = hill ? 0 : 220;
    }
    if (!hill) return;
    const group = new THREE.Group();
    const { vertices_km: vertices, triangles } = hill.surface;
    if (triangles.length > 0) {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.Float32BufferAttribute(flat(vertices), 3));
      geometry.setIndex(triangles.flat());
      geometry.computeVertexNormals();
      const shell = new THREE.Mesh(
        geometry,
        new THREE.MeshLambertMaterial({
          color: COLOR.forbidden,
          transparent: true,
          opacity: 0.14,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      );
      shell.renderOrder = 0;
      group.add(shell);
    }
    for (const curve of hill.curves_km) {
      const closed = [...curve, curve[0]];
      group.add(this.makeLine(flat(closed), { color: COLOR.forbidden, width: 1.6, opacity: 0.85 }));
    }
    this.rotating.add(group);
    this.hill = { group, document: hill };
    this.applyFrame();
  }

  /**
   * Draw a free transfer from an orbitect.transfers/1 document, or clear it with
   * null: the orbit it reaches, and the transfer chosen (by index) as a bright
   * line, with the others faint. With the stars held still only the chosen one is
   * shown, as it would be seen from outside.
   */
  setTransfer(doc, chosen = 0) {
    if (this.transfer) {
      dispose(this.transfer.rotating);
      dispose(this.transfer.inertial);
      this.removeLabel(this.transfer.label);
      this.transfer = null;
    }
    if (this.ribbon) this.dimRibbon(Boolean(doc));
    if (!doc) return;
    const rotating = new THREE.Group();
    const inertial = new THREE.Group();
    rotating.add(this.makeLine(flat(doc.departure.position_km), { color: COLOR.orbit, width: 2 }));
    rotating.add(this.makeLine(flat(doc.arrival.position_km), { color: COLOR.target, width: 2 }));
    doc.transfers.forEach((transfer, i) => {
      const style =
        i === chosen
          ? { color: COLOR.coast, width: 2.6 }
          : { color: COLOR.coast, width: 1, opacity: 0.3 };
      const line = this.makeLine(flat(transfer.position_km), style);
      line.renderOrder = i === chosen ? 6 : 2;
      rotating.add(line);
      if (i === chosen) {
        const seen = pathToInertial(transfer.position_km, transfer.t_days, this.rate);
        inertial.add(this.makeLine(flat(seen), { color: COLOR.coast, width: 2.6 }));
      }
    });
    const marker = this.makeDot(COLOR.target, 8);
    const end = doc.transfers[chosen] ? doc.transfers[chosen].position_km.at(-1) : doc.arrival.position_km[0];
    marker.position.fromArray(end.map((v) => v * KM));
    rotating.add(marker);
    this.rotating.add(rotating);
    this.scene.add(inertial);
    const label = this.addLabel(doc.arrival.label.replace(/ orbits$/, " orbit"), marker, "chosen");
    this.transfer = { rotating, inertial, label };
    this.applyFrame();
  }

  /** Choose what stays still: "rotating" (the Moon) or "inertial" (the stars). */
  setFrame(mode) {
    this.mode = mode;
    this.applyFrame();
  }

  applyFrame() {
    const inertial = this.mode === "inertial";
    this.rotating.rotation.z = inertial ? frameAngle(this.time, this.rate) : 0;
    if (this.track) {
      this.track.rotating.visible = !inertial;
      this.track.inertial.visible = inertial;
      if (this.track.coast) {
        this.track.coast.rotating.visible = !inertial;
        this.track.coast.inertial.visible = inertial;
      }
    }
    if (this.stop) {
      this.stop.rotating.visible = !inertial;
      this.stop.inertial.visible = inertial;
    }
    if (this.hill) this.hill.group.visible = !inertial;
    if (this.transfer) {
      this.transfer.rotating.visible = !inertial;
      this.transfer.inertial.visible = inertial;
      this.transfer.label.element.hidden = inertial;
    }
    if (this.tubes) {
      this.tubes.rotating.visible = !inertial;
      this.tubes.inertial.visible = inertial;
      this.tubes.label.element.hidden = inertial;
    }
    if (this.ribbon) {
      // The ribbon's shapes belong to the rotating frame. With the stars held
      // still only the chosen orbit is shown, as it would be seen from outside.
      this.ribbon.group.visible = !inertial;
      for (const label of this.ribbon.labels) label.element.hidden = inertial;
      if (this.ribbon.trace) this.ribbon.trace.visible = inertial;
    }
  }

  // --- Camera ----------------------------------------------------------------------------

  /** Screen space covered by panels, in CSS pixels, so views center in what is left. */
  setInsets(insets) {
    this.insets = { ...this.insets, ...insets };
    this.resize();
  }

  /**
   * Frame the Earth, the Moon and the start orbit ("system"), the whole flight
   * ("flight") or the family of orbits on show ("family").
   */
  fit(what, { animate = true } = {}) {
    const box = new THREE.Box3();
    if (what === "tubes" && this.tubes) {
      box.copy(this.tubes.box);
    } else if (what === "design" && this.design) {
      box.copy(this.design.box);
      if (this.bodies.Moon) box.expandByPoint(this.bodies.Moon.position);
    } else if (what === "family" && this.ribbon) {
      box.copy(this.ribbon.box);
      if (this.bodies.Moon) box.expandByPoint(this.bodies.Moon.position);
    } else {
      for (const body of Object.values(this.bodies)) box.expandByPoint(body.position);
      if (this.neighborhood) box.union(this.neighborhood);
      if (this.startOrbit) box.union(this.startOrbit.box);
      if (this.keepout) box.union(this.keepout.box);
      if (what === "flight" && this.track) box.union(this.track.box);
    }
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    // A flight, or an orbit seen with the stars held still, is drawn about the
    // barycenter, so center it there.
    const circling = what === "family" && this.mode === "inertial" && this.ribbon;
    if (circling && this.ribbon.trace) {
      box.setFromBufferAttribute(this.ribbon.trace.geometry.attributes.instanceStart);
      box.getBoundingSphere(sphere);
    }
    if (what === "flight" || what === "tubes" || circling) {
      sphere.radius += sphere.center.length();
      sphere.center.set(0, 0, 0);
    }
    const { clientWidth: width, clientHeight: height } = this.canvas;
    const free = {
      width: Math.max(120, width - this.insets.left - this.insets.right),
      height: Math.max(120, height - this.insets.top - this.insets.bottom),
    };
    const tanHalf = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const halfAngle = Math.atan(tanHalf * Math.min(free.height, free.width) / height);
    const distance = (sphere.radius * 1.04) / Math.sin(halfAngle);
    const goal = {
      target: sphere.center.clone(),
      position: sphere.center.clone().addScaledVector(VIEW_DIRECTION, distance),
    };
    if (!animate || this.reducedMotion) {
      this.camera.position.copy(goal.position);
      this.controls.target.copy(goal.target);
      this.flight = null;
      return;
    }
    this.flight = {
      from: { position: this.camera.position.clone(), target: this.controls.target.clone() },
      to: goal,
      started: performance.now(),
      duration: 1100,
    };
  }

  resize() {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    if (!width || !height) return;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    // Shift the optical center into the middle of the space the panels leave free.
    const { left, right, top, bottom } = this.insets;
    this.camera.setViewOffset(width, height, -(left - right) / 2, -(top - bottom) / 2, width, height);
    this.camera.updateProjectionMatrix();
  }

  // --- Each frame ------------------------------------------------------------------------

  frame(now) {
    const dt = Math.min(0.1, (now - this.lastFrame) / 1000);
    this.lastFrame = now;
    if (this.onTick) this.onTick(dt);
    if (this.flight) {
      const { from, to, started, duration } = this.flight;
      const f = Math.min(1, (now - started) / duration);
      const e = easeInOut(f);
      this.camera.position.lerpVectors(from.position, to.position, e);
      this.controls.target.lerpVectors(from.target, to.target, e);
      if (f >= 1) this.flight = null;
    }
    this.controls.update();
    // Keep depth precision as the view goes from a lunar orbit to millions of km.
    const distance = this.camera.position.distanceTo(this.controls.target);
    this.camera.near = Math.max(0.05, distance * 0.002);
    this.camera.far = distance * 40 + 20000;
    this.camera.updateProjectionMatrix();
    const pixelsPerUnit =
      this.canvas.clientHeight / (2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)));
    for (const body of Object.values(this.bodies)) {
      const away = this.camera.position.distanceTo(body.getWorldPosition(new THREE.Vector3()));
      const radiusPixels = (body.userData.radius / away) * pixelsPerUnit;
      body.userData.dot.visible = radiusPixels < 0.5 * body.userData.dot.material.size;
    }
    this.renderer.render(this.scene, this.camera);
    this.placeLabels();
  }

  placeLabels() {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    const project = (anchor) => {
      const v = anchor.getWorldPosition(new THREE.Vector3()).project(this.camera);
      return { x: (v.x * 0.5 + 0.5) * width, y: (-v.y * 0.5 + 0.5) * height, z: v.z };
    };
    // How far apart the Earth and the Moon are on screen decides which labels fit.
    let separation = Infinity;
    if (this.bodies.Earth && this.bodies.Moon) {
      const a = project(this.bodies.Earth);
      const b = project(this.bodies.Moon);
      separation = Math.hypot(a.x - b.x, a.y - b.y);
    }
    for (const { element, anchor, hideBelow } of this.labels) {
      const p = project(anchor);
      const shown = p.z > -1 && p.z < 1 && separation >= hideBelow;
      element.style.visibility = shown ? "visible" : "hidden";
      if (shown) {
        element.style.transform = `translate(${p.x.toFixed(1)}px, ${(p.y - 6).toFixed(1)}px)`;
      }
    }
  }
}
