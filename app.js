// HUSS dab tracker, phone version. Camera loop, pose model and sounds.
// Dab rules live in dabs.js (ported from dabs.py) and drawing in draw.js.
import { PoseLandmarker, FilesetResolver } from "./vendor/vision_bundle.mjs";
import { DabDetector, WRIST } from "./dabs.js";
import { label, labelWidth, drawHands, drawSpeedMeter, drawBigText, makePop, drawPop, describe, GOLD, GREY, WHITE } from "./draw.js";

const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";
const SOUND_FILES = ["huss1.wav", "huss2.wav", "huss3.wav", "huss4.wav", "huss5.wav", "huss6.wav"].map(
  (f) => new URL(`sounds/${f}`, import.meta.url).href
);
const WASM_FOLDER = new URL("vendor/wasm", import.meta.url).href;

// Optional settings in the address: ?speed=4&half=1.5&debug=1
const params = new URLSearchParams(location.search);
const MIN_SPEED = parseFloat(params.get("speed")) || 3.0;
const HALF_MIN_SPEED = parseFloat(params.get("half")) || 2.0;
const DEBUG = params.has("debug");

const $ = (id) => document.getElementById(id);
const menu = $("menu");
const statusLine = $("status");
const startButton = $("start");
const canvas = $("stage");
const ctx = canvas.getContext("2d");
const video = $("video");
const controls = $("controls");

let landmarker = null;
let delegate = "GPU";
let audio = null;
let buffers = [];
let stream = null;
let facing = "user";
let running = false;
let wakeLock = null;

// Score, effects and timing for the current run.
let detector, dabs, halves, best, pops, slowDab, lastMs, lastVideoTime, fps, previous;

function setStatus(text, isError = false) {
  statusLine.textContent = text;
  statusLine.classList.toggle("error", isError);
}

// ---------- Sound ----------

async function setUpSound() {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  audio = audio || new AudioContextClass();
  if (navigator.audioSession) navigator.audioSession.type = "playback"; // plays even with the iPhone silent switch on
  await audio.resume();
  // A silent blip, so the browser treats the audio as started by your tap.
  const blip = audio.createBufferSource();
  blip.buffer = audio.createBuffer(1, 1, 22050);
  blip.connect(audio.destination);
  blip.start(0);
  if (buffers.length) return;
  buffers = await Promise.all(
    SOUND_FILES.map(async (file) => {
      const data = await (await fetch(file)).arrayBuffer();
      return new Promise((resolve, reject) => audio.decodeAudioData(data, resolve, reject)); // callback form for older Safari
    })
  );
}

// Play the HUSS files in turn: 1, 2, ... 6, then 1 again. Overlapping sounds are fine.
function playHuss(number) {
  if (!audio || !buffers.length) return;
  const source = audio.createBufferSource();
  source.buffer = buffers[number % buffers.length];
  source.connect(audio.destination);
  source.start(0);
}

// ---------- Camera and model ----------

async function startCamera() {
  stopCamera();
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: { ideal: facing }, width: { ideal: 640 }, height: { ideal: 480 } },
  });
  video.srcObject = stream;
  await video.play();
  if (!video.videoWidth) await new Promise((resolve) => video.addEventListener("loadedmetadata", resolve, { once: true }));
}

function stopCamera() {
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
}

async function loadModel(useDelegate) {
  const fileset = await FilesetResolver.forVisionTasks(WASM_FOLDER);
  landmarker = await PoseLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL_URL, delegate: useDelegate },
    runningMode: "VIDEO",
    numPoses: 1,
  });
  delegate = useDelegate;
}

async function ensureModel() {
  if (landmarker) return;
  try {
    await loadModel("GPU");
  } catch (error) {
    console.warn("GPU model failed, using CPU", error);
    await loadModel("CPU");
  }
}

async function requestWakeLock() {
  try {
    if ("wakeLock" in navigator) wakeLock = await navigator.wakeLock.request("screen");
  } catch (error) {
    /* optional: the screen may just dim */
  }
}

// ---------- Run ----------

async function start() {
  startButton.disabled = true;
  setStatus("Starting sound ...");
  try {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      throw new Error("The camera needs a secure page (https). Open the https link, not a local file.");
    }
    await setUpSound();
    setStatus("Asking for the camera ...");
    await startCamera();
    setStatus("Loading the pose model (about 9 MB the first time) ...");
    await ensureModel();
  } catch (error) {
    console.error(error);
    startButton.disabled = false;
    stopCamera();
    setStatus(friendlyError(error), true);
    return;
  }
  detector = new DabDetector(MIN_SPEED, HALF_MIN_SPEED);
  dabs = halves = 0;
  best = 0;
  pops = [];
  slowDab = null;
  lastMs = 0;
  lastVideoTime = -1;
  fps = 0;
  previous = performance.now();
  running = true;
  menu.hidden = true;
  controls.hidden = false;
  requestWakeLock();
  schedule();
}

function friendlyError(error) {
  if (error?.name === "NotAllowedError") return "Camera blocked. Allow the camera for this site in your browser settings, then tap Start again.";
  if (error?.name === "NotFoundError") return "No camera found on this device.";
  if (error?.name === "NotReadableError") return "The camera is busy. Close other apps using it and try again.";
  return error?.message || String(error);
}

function stop() {
  running = false;
  stopCamera();
  if (wakeLock) wakeLock.release().catch(() => {});
  wakeLock = null;
  controls.hidden = true;
  menu.hidden = false;
  startButton.disabled = false;
  setStatus("");
}

async function flipCamera() {
  facing = facing === "user" ? "environment" : "user";
  try {
    await startCamera();
    detector = new DabDetector(MIN_SPEED, HALF_MIN_SPEED);
    lastVideoTime = -1;
  } catch (error) {
    facing = facing === "user" ? "environment" : "user";
    try { await startCamera(); } catch (again) { stop(); setStatus(friendlyError(again), true); }
  }
}

function schedule() {
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(onFrame);
  else requestAnimationFrame(onFrame);
}

function onFrame() {
  if (!running) return;
  schedule();
  if (video.readyState < 2 || !video.videoWidth) return;
  if (!video.requestVideoFrameCallback) {
    if (video.currentTime === lastVideoTime) return; // no new camera picture yet
    lastVideoTime = video.currentTime;
  }
  try {
    processFrame();
  } catch (error) {
    if (delegate === "GPU") {
      console.warn("GPU detection failed, switching to CPU", error);
      landmarker = null;
      running = false;
      loadModel("CPU").then(() => { running = true; schedule(); }).catch((e) => { stop(); setStatus(friendlyError(e), true); });
    } else {
      console.error(error);
      stop();
      setStatus(friendlyError(error), true);
    }
  }
}

function processFrame() {
  const w = video.videoWidth;
  const h = video.videoHeight;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const u = Math.max(1, Math.min(w, h) / 480);
  const mirrored = facing === "user";
  const nowMs = performance.now();
  const now = nowMs / 1000;

  // Find the body. MediaPipe needs timestamps that keep increasing.
  lastMs = Math.max(lastMs + 1, Math.floor(nowMs));
  const result = landmarker.detectForVideo(video, lastMs);

  ctx.save();
  if (mirrored) {
    ctx.translate(w, 0);
    ctx.scale(-1, 1); // mirror, so it moves like a mirror
  }
  ctx.drawImage(video, 0, 0, w, h);
  ctx.restore();

  const body = result.landmarks && result.landmarks[0];
  let event;
  let shown = null;
  let visibility = null;
  if (body) {
    const points = body.map((p) => [p.x * w, p.y * h]); // camera pixels, as the detector expects
    visibility = body.map((p) => p.visibility ?? 0);
    event = detector.update(points, visibility, now);
    shown = body.map((p) => [(mirrored ? 1 - p.x : p.x) * (w - 1), p.y * (h - 1)]);
    drawHands(ctx, shown, visibility, detector.poseSide, u);
  } else {
    event = detector.update(null, null, now);
  }

  if (event) {
    if (event.kind === "slow") {
      slowDab = event;
    } else {
      if (event.kind === "dab") dabs++;
      else halves++;
      best = Math.max(best, event.speed);
      playHuss(dabs + halves - 1);
      let hand = null;
      if (shown && visibility[WRIST[event.side]] >= 0.5) hand = shown[WRIST[event.side]];
      pops.push(makePop(dabs + halves, hand, w, h, now, pops, u));
    }
  }

  pops = pops.filter((pop) => drawPop(ctx, pop, now, u));
  if (slowDab && now - slowDab.time < 1.2) {
    drawBigText(ctx, "too slow - snap it!", w / 2, h * 0.78, Math.round(24 * u), WHITE, u);
    const detail = describe(slowDab);
    label(ctx, detail, (w - labelWidth(ctx, detail, u, 0.85)) / 2, h * 0.78 + 12 * u, GREY, u, 0.85);
  }

  // Status text and meters.
  const frameTime = Math.max(nowMs - previous, 1e-3) / 1000;
  previous = nowMs;
  fps = fps ? 0.9 * fps + 0.1 / frameTime : 1 / frameTime;
  const status = !body ? "NO PERSON" : detector.poseSide ? "DAB POSE" : "READY";
  const pad = 12 * u;
  const header = label(ctx, "DAB TRACKING", pad, pad, undefined, u);
  const rateText = `${fps.toFixed(0)} FPS`;
  label(ctx, rateText, w - labelWidth(ctx, rateText, u, 0.85) - pad, pad, undefined, u, 0.85);
  label(ctx, `DABS ${String(dabs).padStart(2, "0")}  /  HALF ${String(halves).padStart(2, "0")}  /  BEST ${best.toFixed(1)}`,
    pad, pad + header.h + 8 * u, GOLD, u, 0.85);
  const meterY = h - 28 * u;
  label(ctx, `WRIST SPEED  /  ${status}`, pad, meterY - 44 * u, undefined, u, 0.8);
  drawSpeedMeter(ctx, detector.speed, MIN_SPEED, pad + 4 * u, meterY, Math.min(240 * u, w - 2 * pad - 8 * u), 14 * u);
  if (DEBUG && detector.sweepInfo) {
    const [side, distance, speed] = detector.sweepInfo;
    label(ctx, `SWEEP ${side.toUpperCase()}  ${distance.toFixed(2)}/${detector.swipeTravel.toFixed(2)}  SPD ${speed.toFixed(1)}/${detector.halfMinSpeed.toFixed(1)}`,
      pad, pad + header.h * 2 + 16 * u, GREY, u, 0.75);
  }
}

startButton.addEventListener("click", start);
$("flip").addEventListener("click", flipCamera);
$("stop").addEventListener("click", stop);
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && running) requestWakeLock();
});
