import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { OneEuro, clamp } from './filters.js';

const PALM = [0, 5, 9, 13, 17];
const TIPS = [4, 8, 12, 16, 20];
const FINGERS = [
  [5, 6, 8],
  [9, 10, 12],
  [13, 14, 16],
  [17, 18, 20],
];

const LEAD_GRACE_MS = 350; // lead survives short detection dropouts
const TOOL_GRACE_MS = 220;
// Openness (mean fingertip distance from palm centre / palm length) of a fist and of a spread hand.
// The ranges are deliberately narrower than the full motion, so a partial squeeze already covers the whole scale.
const OPEN_MIN = 0.65;
const OPEN_MAX = 0.95;
// Thumb tip to index tip distance / palm length: pinched vs spread.
const PINCH_MIN = 0.25;
const PINCH_MAX = 0.9;

const dist3 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
const dist2 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));

// Uses metric world landmarks, so the result does not depend on distance to the camera.
function countFingers(w) {
  let n = 0;
  for (const [mcp, pip, tip] of FINGERS) {
    if (dist3(w[tip], w[0]) > dist3(w[pip], w[0]) * 1.12 && dist3(w[tip], w[mcp]) > dist3(w[pip], w[mcp]) * 1.25) n++;
  }
  // Thumb: stuck out when its tip is far from the pinky knuckle relative to palm width.
  if (dist3(w[4], w[17]) > dist3(w[5], w[17]) * 1.4) n++;
  return n;
}

function openness(w) {
  const c = { x: 0, y: 0, z: 0 };
  for (const i of PALM) {
    c.x += w[i].x / PALM.length;
    c.y += w[i].y / PALM.length;
    c.z += w[i].z / PALM.length;
  }
  let sum = 0;
  for (const i of TIPS) sum += dist3(w[i], c);
  const palm = dist3(w[0], w[9]);
  const open = clamp((sum / TIPS.length / palm - OPEN_MIN) / (OPEN_MAX - OPEN_MIN), 0, 1);
  const pinch = clamp((dist3(w[4], w[8]) / palm - PINCH_MIN) / (PINCH_MAX - PINCH_MIN), 0, 1);
  // Either closing the whole hand or pinching thumb and index shrinks the figure.
  return Math.min(open, pinch);
}

class Track {
  constructor(d, now) {
    this.t = now;
    this.seen = now;
    this.fx = new OneEuro(3.0, 0.08);
    this.fy = new OneEuro(3.0, 0.08);
    this.fs = new OneEuro(2.0, 0.02);
    this.fo = new OneEuro(4.5, 4.0);
    this.ftx = new OneEuro(4.5, 0.07);
    this.fty = new OneEuro(4.5, 0.07);
    this.hist = [];
    this.fingers = d.fingers;
    this.pvx = this.pvy = 0;
    this.vx = this.vy = this.twist = this.openRate = 0;
    this.tipX = this.tipY = this.angle = null;
    this.update(d, now);
  }

  update(d, now) {
    const dt = Math.max(1 / 120, (now - this.t) / 1000);
    this.t = this.seen = now;
    this.rawX = d.x;
    this.rawY = d.y;
    this.pts = d.pts;
    const prevX = this.x;
    const prevY = this.y;
    this.x = this.fx.filter(d.x, dt);
    this.y = this.fy.filter(d.y, dt);
    if (prevX !== undefined) {
      this.pvx += 0.55 * ((this.x - prevX) / dt - this.pvx);
      this.pvy += 0.55 * ((this.y - prevY) / dt - this.pvy);
    }
    this.size = this.fs.filter(d.size, dt);

    // Debounce: switch shape after 2 identical frames for crisp response.
    this.hist.push(d.fingers);
    if (this.hist.length > 2) this.hist.shift();
    if (this.hist.length === 2 && this.hist.every((v) => v === d.fingers)) this.fingers = d.fingers;

    const open = this.fo.filter(d.open, dt);
    if (this.open !== undefined) this.openRate += 0.5 * ((open - this.open) / dt - this.openRate);
    this.open = open;

    const tx = this.ftx.filter(d.pts[8].x, dt);
    const ty = this.fty.filter(d.pts[8].y, dt);
    if (this.tipX !== null) {
      this.vx += 0.6 * ((tx - this.tipX) / dt - this.vx);
      this.vy += 0.6 * ((ty - this.tipY) / dt - this.vy);
      this.twist += 0.5 * (wrapAngle(d.angle - this.angle) / dt - this.twist);
    }
    this.tipX = tx;
    this.tipY = ty;
    this.angle = d.angle;
  }
}

/**
 * Starts hand tracking on the video. Returns read(now) -> { lead, tool, hands }.
 * The first hand to enter the frame becomes the lead; the second one is the tool.
 */
export async function startTracking(video, view) {
  const base = import.meta.env.BASE_URL;
  const fileset = await FilesetResolver.forVisionTasks(`${base}wasm`);

  async function createLandmarker(delegate) {
    return HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: `${base}models/hand_landmarker.task`, delegate },
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.45,
      minHandPresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
    });
  }

  let delegate = 'GPU';
  let landmarker;
  try {
    landmarker = await createLandmarker('GPU');
  } catch (err) {
    console.warn('GPU delegate failed, falling back to CPU:', err);
    delegate = 'CPU';
    landmarker = await createLandmarker('CPU');
  }

  let lead = null;
  let tool = null;
  let lastVideoTime = -1;
  let lastTs = -1;
  let gpuFallbackDone = delegate === 'CPU';
  let switching = false;

  // Normalised landmark -> mirrored screen pixels, accounting for object-fit: cover.
  function toPx(lm) {
    const s = Math.max(view.W / video.videoWidth, view.H / video.videoHeight);
    const dw = video.videoWidth * s;
    const dh = video.videoHeight * s;
    return { x: (view.W - dw) / 2 + (1 - lm.x) * dw, y: (view.H - dh) / 2 + lm.y * dh };
  }

  function measure(lm, world) {
    const pts = lm.map(toPx);
    let x = 0;
    let y = 0;
    for (const i of PALM) {
      x += pts[i].x / PALM.length;
      y += pts[i].y / PALM.length;
    }
    return {
      pts,
      x,
      y,
      size: Math.max(dist2(pts[0], pts[9]), dist2(pts[5], pts[17]) * 1.3),
      fingers: countFingers(world),
      open: openness(world),
      angle: Math.atan2(pts[9].y - pts[0].y, pts[9].x - pts[0].x),
    };
  }

  const gap = (tr, d) => Math.hypot(d.x - tr.rawX, d.y - tr.rawY);
  const near = (tr, d) => gap(tr, d) < Math.max(view.W * 0.25, tr.size * 3);

  function process(result, now) {
    if (!result || !result.landmarks) return;
    const dets = result.landmarks.map((lm, i) => measure(lm, result.worldLandmarks?.[i] || lm));

    // Keep identities by position: MediaPipe does not give stable hand ids.
    if (lead && tool && dets.length === 2) {
      const [a, b] = dets;
      const straight = gap(lead, a) + gap(tool, b) <= gap(lead, b) + gap(tool, a);
      lead.update(straight ? a : b, now);
      tool.update(straight ? b : a, now);
      dets.length = 0;
    } else {
      for (const tr of [lead, tool]) {
        if (!tr || !dets.length) continue;
        let best = 0;
        for (let i = 1; i < dets.length; i++) if (gap(tr, dets[i]) < gap(tr, dets[best])) best = i;
        if (near(tr, dets[best])) tr.update(dets.splice(best, 1)[0], now);
      }
    }
    for (const d of dets) {
      if (!lead) lead = new Track(d, now);
      else if (!tool) tool = new Track(d, now);
    }
  }

  function expire(now) {
    if (tool && now - tool.seen > TOOL_GRACE_MS) tool = null;
    if (lead && now - lead.seen > LEAD_GRACE_MS) {
      lead = tool; // the remaining hand takes over the figure
      tool = null;
    }
  }

  function detect(now) {
    if (switching || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;
    if (video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;
    const ts = now > lastTs ? now : lastTs + 0.01;
    lastTs = ts;
    try {
      process(landmarker.detectForVideo(video, ts), ts);
    } catch (err) {
      console.error('Hand detection error:', err);
      if (!gpuFallbackDone) {
        gpuFallbackDone = true;
        switching = true;
        createLandmarker('CPU')
          .then((cpu) => {
            landmarker.close?.();
            landmarker = cpu;
            delegate = 'CPU';
            lastTs = -1;
            lastVideoTime = -1;
          })
          .catch((e) => console.error('CPU fallback failed:', e))
          .finally(() => {
            switching = false;
          });
      }
    }
  }

  return {
    get delegate() {
      return delegate;
    },
    read(now) {
      detect(now);
      expire(now);
      return {
        lead: lead && {
          // Subtle 14ms lead prediction reduces perceived camera latency without overshoot.
          x: lead.x + clamp(lead.pvx * 0.014, -40, 40),
          y: lead.y + clamp(lead.pvy * 0.014, -40, 40),
          size: lead.size,
          fingers: lead.fingers,
          angle: lead.angle,
        },
        tool: tool && {
          open: tool.open,
          openRate: tool.openRate,
          vx: tool.vx,
          vy: tool.vy,
          twist: tool.twist,
          fresh: now - tool.seen < 120,
        },
        hands: [lead, tool].filter(Boolean).map((tr) => tr.pts),
      };
    },
  };
}
