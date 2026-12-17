// Drawing helpers: a port of the drawing code in dab_tracking.py, for an HTML canvas.
// Everything is sized by `u`, a scale factor that grows with the canvas so it looks right on any screen.
import { SHOULDER } from "./dabs.js";

export const MINT = "rgb(65,255,185)";
export const VIOLET = "rgb(210,160,255)";
export const GOLD = "rgb(255,200,60)";
export const CORAL = "rgb(255,120,110)";
export const SKY = "rgb(90,200,255)";
export const WHITE = "rgb(250,247,245)";
export const GREY = "rgb(150,150,150)";
export const DARK = "rgb(18,20,25)";
const HAND_COLOR = { Left: MINT, Right: VIOLET };
const HAND_POINTS = { Left: [15, 17, 19, 21], Right: [16, 18, 20, 22] }; // wrist, pinky, index, thumb
const HUSS_COLORS = [GOLD, MINT, CORAL, VIOLET, SKY];
export const POP_LIFE = 1.0; // seconds each HUSS stays on screen
const FONT = "system-ui, sans-serif";

const clip = (x, lo, hi) => Math.min(Math.max(x, lo), hi);

// Text on a dark box with a coloured edge. Returns the box size.
export function label(ctx, text, x, y, color = MINT, u = 1, scale = 1) {
  const px = Math.round(15 * u * scale);
  ctx.font = `600 ${px}px ${FONT}`;
  ctx.textBaseline = "middle";
  const w = ctx.measureText(text).width + 24 * u;
  const h = px + 16 * u;
  x = clip(x, 0, ctx.canvas.width - w);
  y = clip(y, 0, ctx.canvas.height - h);
  ctx.fillStyle = "rgba(18,20,25,0.82)";
  ctx.fillRect(x, y, w, h);
  ctx.fillStyle = color;
  ctx.fillRect(x, y, Math.max(2, 3 * u), h);
  ctx.fillStyle = WHITE;
  ctx.fillText(text, x + 12 * u, y + h / 2 + 1);
  return { w, h };
}

// How wide label() will be, so right-aligned labels can be placed.
export function labelWidth(ctx, text, u = 1, scale = 1) {
  ctx.font = `600 ${Math.round(15 * u * scale)}px ${FONT}`;
  return ctx.measureText(text).width + 24 * u;
}

// A box with bracketed corners around each hand. The dabbing hand turns gold.
// `pts` are the 33 landmarks as [x, y] in canvas pixels (already mirrored if the view is mirrored).
export function drawHands(ctx, pts, visibility, dabSide, u = 1) {
  const W = ctx.canvas.width;
  const H = ctx.canvas.height;
  const ls = pts[SHOULDER.Left];
  const rs = pts[SHOULDER.Right];
  const shoulderWidth = Math.hypot(ls[0] - rs[0], ls[1] - rs[1]);
  for (const [side, ids] of Object.entries(HAND_POINTS)) {
    if (visibility[ids[0]] < 0.5) continue;
    const p = ids.map((i) => pts[i]);
    const wrist = p[0];
    const fingers = [(p[1][0] + p[2][0] + p[3][0]) / 3, (p[1][1] + p[2][1] + p[3][1]) / 3];
    const center = [wrist[0] + 0.9 * (fingers[0] - wrist[0]), wrist[1] + 0.9 * (fingers[1] - wrist[1])];
    const reach = Math.max(...p.map((q) => Math.hypot(q[0] - center[0], q[1] - center[1])));
    const half = Math.max(1.4 * reach, 0.22 * shoulderWidth, 28 * u);
    const x0 = Math.floor(Math.max(center[0] - half, 0));
    const y0 = Math.floor(Math.max(center[1] - half, 0));
    const x1 = Math.floor(Math.min(center[0] + half, W - 1));
    const y1 = Math.floor(Math.min(center[1] + half, H - 1));
    if (x1 <= x0 || y1 <= y0) continue;
    const color = side === dabSide ? GOLD : HAND_COLOR[side];
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(1, u);
    ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0, y1 - y0);
    ctx.lineWidth = Math.max(2, 3 * u);
    ctx.lineCap = "round";
    const arm = 16 * u;
    for (const [x, y, dx, dy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]]) {
      ctx.beginPath();
      ctx.moveTo(x + arm * dx, y);
      ctx.lineTo(x, y);
      ctx.lineTo(x, y + arm * dy);
      ctx.stroke();
    }
    const text = side + (side === dabSide ? "  /  DAB" : "");
    const boxHeight = Math.round(15 * u) + 16 * u;
    label(ctx, text, x0, y0 >= 100 * u ? y0 - boxHeight - 4 * u : y1 + 8 * u, color, u);
  }
}

// Bar showing wrist speed. The white tick in the middle is the speed a dab needs.
export function drawSpeedMeter(ctx, speed, threshold, x, y, w, h) {
  const fill = w * Math.min(speed / (2 * threshold), 1);
  ctx.fillStyle = DARK;
  ctx.fillRect(x, y, w, h);
  ctx.fillStyle = speed >= threshold ? GOLD : MINT;
  ctx.fillRect(x, y, fill, h);
  ctx.fillStyle = WHITE;
  ctx.fillRect(x + w / 2 - 1, y - 4, 2, h + 8);
}

export function drawBigText(ctx, text, cx, y, px, color, u = 1) {
  ctx.font = `bold ${px}px ${FONT}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.lineJoin = "round";
  ctx.strokeStyle = DARK;
  ctx.lineWidth = Math.max(4, 6 * u);
  ctx.strokeText(text, cx, y);
  ctx.fillStyle = color;
  ctx.fillText(text, cx, y);
  ctx.textAlign = "left";
}

// One HUSS on screen.
// A new HUSS near the hand (or the upper middle), away from HUSSes already showing.
// `count` picks the colour, so two in a row never match.
export function makePop(count, hand, width, height, now, others, u = 1, rng = Math.random) {
  const uniform = (a, b) => a + (b - a) * rng();
  if (!hand) hand = [uniform(0.3, 0.7) * width, uniform(0.3, 0.55) * height];
  const taken = others.map((p) => [p.x, p.y - 50 * u * (now - p.born)]);
  const spaceAround = (spot) => {
    let best = 1e9;
    for (const [x, y] of taken) best = Math.min(best, Math.hypot((spot[0] - x) / 2.5, spot[1] - y));
    return best;
  };
  const size = uniform(1.8, 2.6);
  // "HUSS" is about 2.8 text-heights wide; keep the whole word on screen.
  const halfWord = 60 * u * size; // a little extra, because it pops in 60% bigger
  let lowX = Math.max(0.15 * width, halfWord);
  let highX = Math.min(0.85 * width, width - halfWord);
  if (lowX > highX) lowX = highX = width / 2;
  let bestSpot = null;
  let bestSpace = -1;
  for (let i = 0; i < 20; i++) {
    const spot = [
      clip(hand[0] + uniform(-240, 240) * u * 0.6, lowX, highX),
      clip(hand[1] - 20 * u + uniform(-130, 130) * u * 0.6, 0.18 * height, 0.85 * height),
    ];
    const s = spaceAround(spot);
    if (s > bestSpace) {
      bestSpace = s;
      bestSpot = spot;
    }
  }
  return {
    x: bestSpot[0], y: bestSpot[1], angle: uniform(-18, 18), size,
    color: HUSS_COLORS[count % HUSS_COLORS.length], born: now,
  };
}

// Draw a HUSS: it pops in big, floats up and fades. Returns false once it's gone.
export function drawPop(ctx, pop, now, u = 1) {
  const age = now - pop.born;
  if (age >= POP_LIFE) return false;
  const size = pop.size * (1 + 0.6 * Math.max(0, 1 - age / 0.12)); // starts 60% bigger, shrinks fast
  const opacity = Math.min(1, (POP_LIFE - age) / 0.4); // fades over the last 0.4 s
  ctx.save();
  ctx.globalAlpha = opacity;
  ctx.translate(pop.x, pop.y - 50 * u * age);
  ctx.rotate((-pop.angle * Math.PI) / 180);
  ctx.font = `bold ${Math.round(28 * u * size)}px ${FONT}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineJoin = "round";
  ctx.strokeStyle = DARK;
  ctx.lineWidth = Math.max(4, 6 * u * size * 0.6);
  ctx.strokeText("HUSS", 0, 0);
  ctx.fillStyle = pop.color;
  ctx.fillText("HUSS", 0, 0);
  ctx.restore();
  return true;
}

export function describe(event) {
  const what = event.kind === "half" ? "SWIPE" : "ARM";
  return `${event.side.toUpperCase()} ${what}  /  ${event.speed.toFixed(1)} SHOULDERS/S`;
}
