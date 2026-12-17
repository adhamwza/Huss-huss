// Dab and half-dab recognition from body landmarks.
// A line-by-line port of dabs.py. Points are MediaPipe Pose landmarks in camera pixels
// (an array of [x, y]). Distances are measured in shoulder widths, so it works at any
// distance from the camera. "Left" and "Right" are the person's own sides.

export const NOSE = 0;
export const SHOULDER = { Left: 11, Right: 12 };
export const ELBOW = { Left: 13, Right: 14 };
export const WRIST = { Left: 15, Right: 16 };
const OTHER_SIDE = { Left: "Right", Right: "Left" };
const ARM_POINTS = [11, 12, 13, 14, 15, 16];

const sub = (a, b) => (Array.isArray(a) ? a.map((x, i) => sub(x, b[i])) : a - b);
const scale = (a, k) => (Array.isArray(a) ? a.map((x) => scale(x, k)) : a * k);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
const norm = (a) => Math.hypot(a[0], a[1]);
const vsub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const clip = (x, lo, hi) => Math.min(Math.max(x, lo), hi);
const degrees = (r) => (r * 180) / Math.PI;

function angleAt(a, b, c) {
  const u = vsub(a, b);
  const v = vsub(c, b);
  const lengths = norm(u) * norm(v);
  if (lengths === 0) return 0;
  return degrees(Math.acos(clip(dot(u, v) / lengths, -1, 1)));
}

function distanceToSegment(p, a, b) {
  const ba = vsub(b, a);
  const t = clip(dot(vsub(p, a), ba) / Math.max(dot(ba, ba), 1e-9), 0, 1);
  return norm(vsub(p, [a[0] + t * ba[0], a[1] + t * ba[1]]));
}

export function findBody(points, visibility = null) {
  if (visibility && Math.min(...ARM_POINTS.map((i) => visibility[i])) < 0.5) return null;
  const ls = points[SHOULDER.Left];
  const rs = points[SHOULDER.Right];
  const width = norm(vsub(ls, rs));
  if (width === 0) return null;
  const middle = [(ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2];
  const left = [(ls[0] - rs[0]) / width, (ls[1] - rs[1]) / width];
  let up = [left[1], -left[0]]; // at right angles to the shoulders
  const noseSeen = !visibility || visibility[NOSE] >= 0.3;
  if (noseSeen) {
    if (dot(vsub(points[NOSE], middle), up) < 0) up = [-up[0], -up[1]]; // toward the nose
  } else if (up[1] > 0) {
    up = [-up[0], -up[1]]; // toward the top of the image
  }
  return { middle, width, left, up };
}

// Returns the straight arm's side ("Left"/"Right") if this is a dab, otherwise null.
export function dabPose(points, visibility = null) {
  const body = findBody(points, visibility);
  if (!body) return null;
  const noseSeen = !visibility || visibility[NOSE] >= 0.3;
  const head = noseSeen
    ? points[NOSE]
    : [body.middle[0] + 0.55 * body.width * body.up[0], body.middle[1] + 0.55 * body.width * body.up[1]];

  for (const side of ["Left", "Right"]) {
    const outward = side === "Left" ? body.left : [-body.left[0], -body.left[1]];
    let shoulder = points[SHOULDER[side]];
    let elbow = points[ELBOW[side]];
    let wrist = points[WRIST[side]];
    const reach = vsub(wrist, shoulder);
    const raised = degrees(Math.atan2(dot(reach, body.up), dot(reach, outward)));
    const armStraight =
      angleAt(shoulder, elbow, wrist) >= 140 && norm(reach) >= 0.9 * body.width && raised >= 5 && raised <= 85;

    const bent = OTHER_SIDE[side];
    shoulder = points[SHOULDER[bent]];
    elbow = points[ELBOW[bent]];
    wrist = points[WRIST[bent]];
    const armFolded =
      angleAt(shoulder, elbow, wrist) <= 100 &&
      dot(vsub(elbow, body.middle), body.up) >= -0.25 * body.width &&
      dot(vsub(wrist, body.middle), body.up) >= 0 &&
      dot(vsub(wrist, body.middle), outward) >= -0.25 * body.width &&
      distanceToSegment(head, elbow, wrist) <= 0.6 * body.width;

    if (armStraight && armFolded) return side;
  }
  return null;
}

// How fast value(sample) changes, measured across two frames to smooth out jitter.
function speeds(samples, value) {
  const result = [];
  for (let i = 1; i < samples.length; i++) {
    const a = samples[Math.max(0, i - 2)];
    const b = samples[i];
    if (b.time > a.time) result.push(scale(sub(value(b), value(a)), 1 / (b.time - a.time)));
  }
  return result;
}

const wristsOf = (s) => s.wrists;
const sidewaysOf = (s) => s.sideways;

// Feed it one frame at a time with update(). It returns an event when one happens:
// { kind: "dab" | "slow" | "half", side, speed, time }
export class DabDetector {
  constructor(minSpeed = 3.0, halfMinSpeed = 2.0) {
    this.historySeconds = 0.45; // wrist movement remembered for the speed checks
    this.confirmFrames = 2; // frames in a row the dab pose must be seen
    this.releaseSeconds = 0.25; // time out of the dab pose before the next dab can count
    this.maxGap = 0.25; // a longer gap in tracking forgets the old movement
    this.sweepSeconds = 0.35; // a half-dab sweep must happen within this time
    this.swipeTravel = 0.35; // how far each wrist must move sideways (shoulder widths)
    this.halfDelay = 0.12; // wait this long in case the sweep turns into a full dab
    this.halfCooldown = 0.3; // gap after any event before a half dab can count
    this.afterDab = 0.6; // ignore sweeps this soon after a dab (arms dropping back)

    this.minSpeed = minSpeed;
    this.halfMinSpeed = halfMinSpeed;
    this.history = [];
    this.speed = 0; // current wrist speed, for the on-screen meter
    this.poseSide = null; // straight arm of the dab pose in this frame
    this.poseFrames = 0;
    this.dabCounted = false; // stays true until you leave the dab pose
    this.lastDabSeen = -1e9;
    this.lastEvent = -1e9;
    this.waitingHalf = null; // a half dab waiting for halfDelay to pass
    this.sweepCounted = null; // side of a sweep already counted, until the wrists stop
    this.sweepStart = -1e9; // sweeps only use movement after this time
    this.sweepInfo = null; // [side, distance, speed] for the debug readout
  }

  update(points, visibility, now) {
    const body = points == null ? null : findBody(points, visibility);
    if (!body) {
      this.history = [];
      this.speed = 0;
      this.poseSide = null;
      this.poseFrames = 0;
      this.sweepInfo = null;
      if (now - this.lastDabSeen > this.releaseSeconds) this.dabCounted = false;
      return this.releaseHalf(now);
    }

    this.remember(points, body, now);
    const recent = speeds(this.history.slice(-3), wristsOf);
    this.speed = recent.length ? Math.max(norm(recent[recent.length - 1][0]), norm(recent[recent.length - 1][1])) : 0;
    if (this.sweepCounted && recent.length) this.checkSweepFinished(now);

    const side = dabPose(points, visibility);
    this.poseFrames = side !== null && side === this.poseSide ? this.poseFrames + 1 : side !== null ? 1 : 0;
    this.poseSide = side;
    if (side !== null) this.lastDabSeen = now;
    else if (now - this.lastDabSeen > this.releaseSeconds) this.dabCounted = false;

    if (side !== null && !this.dabCounted && this.poseFrames >= this.confirmFrames) {
      return this.countDab(side, now);
    }

    const sweep = this.findSweep(now);
    if (sweep && side === null && !this.dabCounted && this.waitingHalf === null && now - this.lastEvent >= this.halfCooldown) {
      this.waitingHalf = { kind: "half", side: sweep[0], speed: sweep[1], time: now };
      this.sweepCounted = sweep[0];
      this.lastEvent = now;
    }
    return this.releaseHalf(now);
  }

  remember(points, body, now) {
    const wrists = [WRIST.Left, WRIST.Right].map((i) => [
      (points[i][0] - body.middle[0]) / body.width,
      (points[i][1] - body.middle[1]) / body.width,
    ]);
    if (this.history.length && now - this.history[this.history.length - 1].time > this.maxGap) this.history = [];
    this.history.push({ time: now, wrists, sideways: wrists.map((w) => dot(w, body.left)) });
    this.history = this.history.filter((s) => now - s.time <= this.historySeconds);
  }

  countDab(side, now) {
    this.dabCounted = true;
    this.waitingHalf = null; // that sweep was part of this dab
    this.sweepCounted = null;
    this.sweepStart = now;
    this.lastEvent = now;
    let peak = 0;
    for (const v of speeds(this.history, wristsOf)) peak = Math.max(peak, norm(v[0]), norm(v[1]));
    return { kind: peak >= this.minSpeed ? "dab" : "slow", side, speed: peak, time: now };
  }

  // Returns [side, speed] if both wrists just swept fast toward the same side.
  findSweep(now) {
    this.sweepInfo = null;
    const start = Math.max(this.sweepStart, this.lastDabSeen + this.afterDab);
    const samples = this.history.filter((s) => now - s.time <= this.sweepSeconds && s.time >= start);
    if (samples.length < 3) return null;
    let found = null;
    for (const [side, sign] of [["Left", 1], ["Right", -1]]) {
      const position = samples.map((s) => s.sideways.map((x) => x * sign));
      const furthestBack = [0, 1].map((w) => {
        let best = 0;
        for (let r = 1; r < position.length; r++) if (position[r][w] < position[best][w]) best = r;
        return best;
      });
      const last = position[position.length - 1];
      const distance = Math.min(last[0] - position[furthestBack[0]][0], last[1] - position[furthestBack[1]][1]);
      const moving = speeds(samples.slice(Math.min(...furthestBack)), sidewaysOf).map((v) => [v[0] * sign, v[1] * sign]);
      const speed = moving.length
        ? Math.min(Math.max(...moving.map((v) => v[0])), Math.max(...moving.map((v) => v[1])))
        : 0;
      if (this.sweepInfo === null || distance > this.sweepInfo[1]) this.sweepInfo = [side, distance, speed];
      if (distance >= this.swipeTravel && speed >= this.halfMinSpeed && side !== this.sweepCounted) found = [side, speed];
    }
    return found;
  }

  checkSweepFinished(now) {
    const sign = this.sweepCounted === "Left" ? 1 : -1;
    const all = speeds(this.history.slice(-3), sidewaysOf);
    const v = all[all.length - 1];
    if (Math.max(v[0] * sign, v[1] * sign) < 0.5 * this.halfMinSpeed) {
      this.sweepCounted = null;
      this.sweepStart = now;
    }
  }

  releaseHalf(now) {
    if (this.waitingHalf && now - this.waitingHalf.time >= this.halfDelay) {
      const event = this.waitingHalf;
      this.waitingHalf = null;
      event.time = now;
      return event;
    }
    return null;
  }
}
