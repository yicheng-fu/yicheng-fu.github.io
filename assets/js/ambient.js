(() => {
  const canvas = document.getElementById("ambient-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");

  let width = 0;
  let height = 0;
  const SCALE = 0.45; // Smooth low-res buffer for silky wide diffusion & minimal CPU

  function resize() {
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = Math.max(1, Math.floor(width * SCALE));
    canvas.height = Math.max(1, Math.floor(height * SCALE));
    ctx.setTransform(SCALE, 0, 0, SCALE, 0, 0);
  }

  resize();
  window.addEventListener("resize", resize, { passive: true });

  // Ultra-smooth damped pointer drift (never snaps on enter/leave)
  const pointer = { x: 0, y: 0, active: false };
  window.addEventListener("pointermove", (e) => {
    pointer.x = e.clientX;
    pointer.y = e.clientY;
    pointer.active = true;
  }, { passive: true });
  window.addEventListener("pointerleave", () => {
    pointer.active = false;
  }, { passive: true });

  // Pure C-infinity smooth non-repeating wave in [-1, 1] (zero branch cuts, zero jumps)
  function smoothWave(t, s) {
    return (
      Math.sin(t * 0.53 + s * 1.17) * 0.50 +
      Math.sin(t * 0.91 + s * 2.33) * 0.32 +
      Math.cos(t * 1.43 + s * 0.71) * 0.18
    );
  }

  // 4 expansive, pale, high-tension fluid veils scattered asymmetrically
  const organisms = [
    {
      // Top-right sweeping veil
      ax: 0.76, ay: 0.14,
      rx: 0.25, ry: 0.20,
      speed: 0.38,
      morphSpeed: 0.78,
      baseAngle: -0.45,
      seed: 1.4,
      radius: 285,
      elongation: 2.05,
      wobble: 0.50,
      lightA: [140, 186, 252, 0.20],
      lightB: [112, 162, 254, 0.14],
      darkA:  [62, 118, 246, 0.18],
      darkB:  [96, 152, 255, 0.14],
      ox: 0, oy: 0
    },
    {
      // Mid-left stretched mist
      ax: 0.12, ay: 0.40,
      rx: 0.22, ry: 0.24,
      speed: 0.34,
      morphSpeed: 0.72,
      baseAngle: 0.78,
      seed: 4.9,
      radius: 255,
      elongation: 1.92,
      wobble: 0.52,
      lightA: [154, 196, 255, 0.18],
      lightB: [122, 170, 252, 0.13],
      darkA:  [74, 132, 248, 0.16],
      darkB:  [112, 164, 255, 0.12],
      ox: 0, oy: 0
    },
    {
      // Lower-left expansive diagonal plume
      ax: 0.22, ay: 0.84,
      rx: 0.26, ry: 0.20,
      speed: 0.36,
      morphSpeed: 0.76,
      baseAngle: -0.32,
      seed: 8.6,
      radius: 315,
      elongation: 2.15,
      wobble: 0.52,
      lightA: [128, 176, 252, 0.21],
      lightB: [100, 148, 254, 0.15],
      darkA:  [48, 98, 238, 0.20],
      darkB:  [88, 138, 255, 0.16],
      ox: 0, oy: 0
    },
    {
      // Lower-right taut liquid sweep
      ax: 0.84, ay: 0.78,
      rx: 0.23, ry: 0.22,
      speed: 0.40,
      morphSpeed: 0.84,
      baseAngle: 0.58,
      seed: 13.1,
      radius: 275,
      elongation: 1.96,
      wobble: 0.54,
      lightA: [120, 170, 252, 0.19],
      lightB: [96, 140, 254, 0.14],
      darkA:  [56, 94, 236, 0.18],
      darkB:  [102, 142, 255, 0.14],
      ox: 0, oy: 0
    }
  ];

  const POINTS = 14;

  function rgba(arr, alphaScale = 1) {
    return `rgba(${arr[0]}, ${arr[1]}, ${arr[2]}, ${(arr[3] * alphaScale).toFixed(4)})`;
  }

  function drawTensionVeil(cx, cy, baseR, angle, sx, sy, t, seed, wobble, color) {
    const pts = [];
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);

    for (let i = 0; i < POINTS; i++) {
      const a = (i / POINTS) * Math.PI * 2;
      // Smooth harmonic tension waves along the membrane
      const w1 = Math.sin(a * 2 + t * 0.85 + seed) * 0.44;
      const w2 = Math.cos(a * 3 - t * 0.68 + seed * 1.5) * 0.30;
      const w3 = Math.sin(a * 4 + t * 0.48 + seed * 2.2) * 0.16;
      const w4 = Math.cos(a + t * 0.38 - seed * 0.8) * 0.22;
      const deform = Math.max(0.42, 1 + (w1 + w2 + w3 + w4) * wobble);

      const lx = Math.cos(a) * baseR * deform * sx;
      const ly = Math.sin(a) * baseR * deform * sy;

      pts.push({
        x: cx + lx * cosA - ly * sinA,
        y: cy + lx * sinA + ly * cosA
      });
    }

    const maxExtent = baseR * Math.max(sx, sy) * 1.35;
    const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, maxExtent);
    grad.addColorStop(0, rgba(color, 1));
    grad.addColorStop(0.42, rgba(color, 0.56));
    grad.addColorStop(0.76, rgba(color, 0.14));
    grad.addColorStop(1, rgba(color, 0));

    ctx.beginPath();
    const firstMidX = (pts[POINTS - 1].x + pts[0].x) * 0.5;
    const firstMidY = (pts[POINTS - 1].y + pts[0].y) * 0.5;
    ctx.moveTo(firstMidX, firstMidY);
    for (let i = 0; i < POINTS; i++) {
      const curr = pts[i];
      const next = pts[(i + 1) % POINTS];
      const midX = (curr.x + next.x) * 0.5;
      const midY = (curr.y + next.y) * 0.5;
      ctx.quadraticCurveTo(curr.x, curr.y, midX, midY);
    }
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();
  }

  let rafId = null;
  const startTime = performance.now();

  function render(now) {
    const t = (now - startTime) * 0.001;
    const isDark = darkQuery.matches;

    ctx.clearRect(0, 0, width, height);

    const scaleFactor = Math.min(1.22, Math.max(0.78, width / 1280));

    for (let i = 0; i < organisms.length; i++) {
      const o = organisms[i];
      const st = t * o.speed;
      const mt = t * o.morphSpeed;

      // Continuous, jump-free sweeping trajectory
      const nx = smoothWave(st, o.seed);
      const ny = smoothWave(st + 9.3, o.seed + 4.1);

      // Continuous smooth rotation (no atan2 discontinuity!)
      const angle =
        o.baseAngle +
        0.72 * Math.sin(st * 0.75 + o.seed) +
        0.42 * Math.cos(st * 0.48 + o.seed * 1.9);

      let cx = o.ax * width + nx * o.rx * width;
      let cy = o.ay * height + ny * o.ry * height;

      // Softly damped pointer influence
      let targetOx = 0;
      let targetOy = 0;
      if (pointer.active) {
        const px = pointer.x - cx;
        const py = pointer.y - cy;
        const dist = Math.hypot(px, py);
        if (dist > 1 && dist < 520) {
          const pull = (1 - dist / 520) * 28;
          targetOx = (px / dist) * pull;
          targetOy = (py / dist) * pull;
        }
      }
      o.ox += (targetOx - o.ox) * 0.018;
      o.oy += (targetOy - o.oy) * 0.018;
      cx += o.ox;
      cy += o.oy;

      const r = o.radius * scaleFactor;
      const colA = isDark ? o.darkA : o.lightA;
      const colB = isDark ? o.darkB : o.lightB;

      // Dynamic elastic tension: stretches along major axis while narrowing minor axis
      const stretchWave = Math.sin(mt * 0.85 + o.seed);
      const sx = o.elongation * (1 + 0.16 * stretchWave);
      const sy = (1 / Math.sqrt(o.elongation)) * (1 - 0.12 * stretchWave);

      // 1. Primary expansive diffused veil
      drawTensionVeil(cx, cy, r, angle, sx, sy, mt, o.seed, o.wobble, colA);

      // 2. Pulled forward tension wing (gives sweeping stretched silhouette)
      const pullDist = r * (0.68 + 0.18 * Math.cos(mt * 0.72 + o.seed));
      const wingAngle = angle + 0.35 * Math.sin(mt * 0.55 + o.seed * 1.3);
      const wx = cx + Math.cos(wingAngle) * pullDist;
      const wy = cy + Math.sin(wingAngle) * pullDist;

      drawTensionVeil(
        wx,
        wy,
        r * 0.72,
        wingAngle + 0.4,
        1.72 + 0.2 * Math.cos(mt * 0.68 + o.seed),
        0.68 + 0.12 * Math.sin(mt * 0.62 + o.seed),
        mt * 1.12 + 1.8,
        o.seed + 5.3,
        o.wobble * 1.1,
        colB
      );

      // 3. Soft opposing trailing tail (creates organic pull & diffusion)
      const tailAngle = angle + Math.PI + 0.42 * Math.cos(mt * 0.48 + o.seed);
      const tailDist = r * (0.56 + 0.16 * Math.sin(mt * 0.66 + o.seed * 1.7));
      const tx = cx + Math.cos(tailAngle) * tailDist;
      const ty = cy + Math.sin(tailAngle) * tailDist;

      drawTensionVeil(
        tx,
        ty,
        r * 0.58,
        tailAngle - 0.3,
        1.55,
        0.74,
        mt * 0.92 + 3.6,
        o.seed + 9.7,
        o.wobble * 1.05,
        colA
      );
    }

    if (!reducedMotion.matches) {
      rafId = requestAnimationFrame(render);
    }
  }

  function start() {
    if (rafId !== null) cancelAnimationFrame(rafId);
    rafId = requestAnimationFrame(render);
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
    } else if (!reducedMotion.matches) {
      start();
    }
  });

  start();
})();
