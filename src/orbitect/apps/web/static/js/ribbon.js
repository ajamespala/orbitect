// A family of orbits as a ribbon: which orbit the slider is on, what color each one
// gets, and what to say about it. Works on orbitect.family/1 documents.

import { formatSpan } from "./format.js";

export const STABLE_COLOR = 0x3fd08f;
// Unstable orbits, from the slowest to grow an error to the fastest.
export const UNSTABLE_RAMP = [0xf4d35e, 0xff8c42, 0xe0489e];
// An error that takes this long to grow tenfold is at the slow end of the ramp...
const SLOW_DAYS = 300;
// ...and this short, at the fast end.
const FAST_DAYS = 3;
// Slower than this, an unstable orbit is as good as stable for most purposes.
const NEARLY_STABLE_DAYS = 1000;

/** Index of the member nearest to a distance along the family. */
export function nearestMember(members, arclength) {
  let best = 0;
  for (let i = 1; i < members.length; i += 1) {
    const gap = Math.abs(members[i].arclength_nd - arclength);
    if (gap < Math.abs(members[best].arclength_nd - arclength)) best = i;
  }
  return best;
}

/** Whether an orbit never enters a sphere of this radius around the Moon. */
export function staysOutside(member, radiusKm) {
  return member.moon_closest_km > radiusKm;
}

/** How many members stay outside the sphere, and how many are stable. */
export function countMembers(members, radiusKm) {
  return {
    total: members.length,
    outside: members.filter((member) => staysOutside(member, radiusKm)).length,
    stable: members.filter((member) => member.stability.stable).length,
  };
}

const mix = (a, b, f) => Math.round(a + (b - a) * f);

function blend(from, to, f) {
  const channel = (shift) => mix((from >> shift) & 255, (to >> shift) & 255, f) << shift;
  return channel(16) | channel(8) | channel(0);
}

/** Where an unstable orbit sits between slow (0) and fast (1) to grow an error. */
export function instability(member) {
  const days = member.stability.tenfold_days;
  if (member.stability.stable || days === null) return 0;
  const f = (Math.log(SLOW_DAYS) - Math.log(days)) / (Math.log(SLOW_DAYS) - Math.log(FAST_DAYS));
  return Math.min(1, Math.max(0, f));
}

/** Color of a member as 0xRRGGBB: green if stable, yellow to magenta if not. */
export function stabilityColor(member) {
  if (member.stability.stable) return STABLE_COLOR;
  const f = instability(member) * (UNSTABLE_RAMP.length - 1);
  const i = Math.min(UNSTABLE_RAMP.length - 2, Math.floor(f));
  return blend(UNSTABLE_RAMP[i], UNSTABLE_RAMP[i + 1], f - i);
}

/** The same color as CSS. */
export function cssColor(color) {
  return `#${color.toString(16).padStart(6, "0")}`;
}

/** An orbit's stability in plain words: a short verdict and one sentence. */
export function describeStability(member) {
  const { stable, tenfold_days: days } = member.stability;
  if (stable) return { kind: "stable", verdict: "Stable", detail: "A small error stays small." };
  if (days > NEARLY_STABLE_DAYS) {
    return {
      kind: "nearly",
      verdict: "Nearly stable",
      detail: `A small error takes ${formatSpan(days)} to grow tenfold.`,
    };
  }
  return {
    kind: "unstable",
    verdict: "Unstable",
    detail: `A small error grows tenfold every ${formatSpan(days)}.`,
  };
}

/**
 * The slider's strip: one cell per member, each reaching halfway to its
 * neighbors, as fractions of the family's length.
 */
export function sliderCells(members) {
  const total = members[members.length - 1].arclength_nd || 1;
  const at = members.map((member) => member.arclength_nd / total);
  return members.map((_, i) => ({
    from: i === 0 ? 0 : (at[i - 1] + at[i]) / 2,
    to: i === members.length - 1 ? 1 : (at[i] + at[i + 1]) / 2,
  }));
}

/** Families under their headings, in the order they come: [{ group, families }]. */
export function groupFamilies(families) {
  const groups = [];
  for (const family of families) {
    let group = groups.find((entry) => entry.group === family.group);
    if (!group) groups.push((group = { group: family.group, families: [] }));
    group.families.push(family);
  }
  return groups;
}

/**
 * How many laps of an orbit to draw with the stars held still: enough to follow
 * the Moon once around the Earth, within reason for the very short orbits.
 */
export function lapsToDraw(periodDays, rateRadPerDay, most = 30) {
  const month = (2 * Math.PI) / rateRadPerDay;
  return Math.min(most, Math.max(1, Math.ceil(month / periodDays)));
}

/**
 * A member's path flown several laps in a row: { positions, times }. In the
 * rotating frame every lap retraces the first; only the clock runs on.
 */
export function repeatPath(member, laps) {
  const positions = [];
  const times = [];
  for (let lap = 0; lap < laps; lap += 1) {
    member.position_km.forEach((position, k) => {
      // A lap ends where the next begins: keep that shared point once.
      if (lap > 0 && k === 0) return;
      positions.push(position);
      times.push(member.t_days[k] + lap * member.period_days);
    });
  }
  return { positions, times };
}

/** Index of the point on a path farthest from a center, both in the same units. */
export function farthestPoint(positions, center) {
  let best = 0;
  let reach = -1;
  positions.forEach((position, k) => {
    const distance = Math.hypot(...position.map((value, axis) => value - center[axis]));
    if (distance > reach) [best, reach] = [k, distance];
  });
  return best;
}

/** Which family is on show: its id, where its orbits come from, and the branches taken. */
export function viewKey({ id, source = "catalog", branch = [] }) {
  return source === "catalog" ? id : [id, "computed", ...branch].join("/");
}

/** Read a view back from its key, as written in the page's address. Null if it is not one. */
export function parseView(key) {
  const match = /^([a-z0-9-]+)(?:\/computed((?:\/\d+)*))?$/.exec(key ?? "");
  if (!match) return null;
  if (match[2] === undefined) return { id: match[1], source: "catalog", branch: [] };
  const branch = match[2].split("/").filter(Boolean).map(Number);
  return { id: match[1], source: "computed", branch };
}

/** The view of the family a branched family left, or null for a family asked for by name. */
export function parentView(view) {
  if (!view.branch || view.branch.length === 0) return null;
  return { ...view, branch: view.branch.slice(0, -1) };
}

/** Where each branch point sits on the slider, as a fraction of the family's length. */
export function branchMarks(family) {
  const total = family.summary.arclength_nd || 1;
  return family.bifurcations.map((point) => ({
    index: point.index,
    at: Math.min(1, Math.max(0, point.arclength_nd / total)),
    leaves: point.leaves,
    title: point.title,
  }));
}

/** A branch point in plain words: where it is, and what leaves the family there. */
export function describeBranchPoint(point) {
  const where = `Where one lap takes ${point.period_days.toFixed(2)} days`;
  if (!point.leaves) {
    return { where, leaves: "Nothing leaves here: the family turns around." };
  }
  // A name stays as it is; a description reads on from the colon.
  const named = !/^A /.test(point.leaves);
  const what = named ? point.leaves : point.leaves[0].toLowerCase() + point.leaves.slice(1);
  return { where, leaves: `Leaves here: ${what}.` };
}

/** The branch points that sit on a member: those nearer to it than to any other. */
export function branchPointsAt(family, index) {
  return family.bifurcations.filter(
    (point) => nearestMember(family.members, point.arclength_nd) === index,
  );
}

/**
 * Put orbits found between a family's members into it, in order along the family,
 * and number them all again. Each new orbit is marked `between`. Returns the new
 * members and the index of the first orbit added.
 */
export function insertMembers(members, orbits) {
  const added = orbits.map((orbit) => ({ ...orbit, between: true }));
  const merged = [...members, ...added].sort((a, b) => a.arclength_nd - b.arclength_nd);
  merged.forEach((member, index) => {
    member.index = index;
  });
  return { members: merged, at: added.length ? merged.indexOf(added[0]) : -1 };
}
