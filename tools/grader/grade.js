// Temporary grading tool: previews tools/grade.py's Apple Log -> Rec.709 grade on one log still per clip.
// Global sliders apply to every clip, the small sliders under each still add to them for that clip only.
// "Download grade.json" saves the settings; put the file at tools/grade.json and run `python3 tools/grade.py encode`.
(function () {
  const host = document.getElementById("grader");
  if (!host) return;
  const names = window.GRADE_CLIPS || [];
  const KEY = "li-grade-draft";
  const DEFAULT = { global: { exposure: 1.0, temperature: 0, tint: 0, saturation: 1.1 }, clips: {} };
  const OLD = { exposure: Math.log2(1.6), temperature: 0, tint: 0, saturation: 1.1 }; // the grade the site used before

  // ---- the grade, identical to tools/grade.py ----
  const R0 = -0.05641088, Rt = 0.01, C = 47.28711236, B = 0.00964052, G = 0.08550479, D = 0.69336945, PT = C * (Rt - R0) ** 2;
  const decode = (p) => (p >= PT ? 2 ** ((p - D) / G) - B : p > 0 ? Math.sqrt(p / C) + R0 : R0);
  const DEC = Float32Array.from({ length: 256 }, (_, i) => decode(i / 255));
  const M = [1.6605, -0.5876, -0.0728, -0.1246, 1.1329, -0.0083, -0.0182, -0.1006, 1.1187];
  const aces = (x) => Math.min(1, Math.max(0, (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)));
  const srgb = (d) => (d <= 0.0031308 ? 12.92 * d : 1.055 * d ** (1 / 2.4) - 0.055);
  const TN = 8192, TMAX = 16; // tone table over linear 0..16
  const TONE = Uint8ClampedArray.from({ length: TN }, (_, i) => Math.round(255 * srgb(aces(((i / (TN - 1)) * TMAX) * 0.6))));
  const tone = (x) => TONE[x <= 0 ? 0 : x >= TMAX ? TN - 1 : (x * (TN - 1)) / TMAX | 0];

  function render(src, dst, s) {
    let gr = 2 ** (0.35 * s.temperature), gg = 2 ** (-0.35 * s.tint), gb = 2 ** (-0.35 * s.temperature);
    const n = (0.2126 * gr + 0.7152 * gg + 0.0722 * gb) / 2 ** s.exposure;
    gr /= n; gg /= n; gb /= n;
    const sat = s.saturation, a = src.data, o = dst.data;
    for (let i = 0; i < a.length; i += 4) {
      const r0 = DEC[a[i]], g0 = DEC[a[i + 1]], b0 = DEC[a[i + 2]];
      let r = Math.max(0, M[0] * r0 + M[1] * g0 + M[2] * b0) * gr;
      let g = Math.max(0, M[3] * r0 + M[4] * g0 + M[5] * b0) * gg;
      let b = Math.max(0, M[6] * r0 + M[7] * g0 + M[8] * b0) * gb;
      const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      o[i] = tone(y + sat * (r - y));
      o[i + 1] = tone(y + sat * (g - y));
      o[i + 2] = tone(y + sat * (b - y));
      o[i + 3] = 255;
    }
  }

  // ---- state ----
  let state = JSON.parse(JSON.stringify(DEFAULT));
  const load = () => { try { return JSON.parse(localStorage.getItem(KEY)); } catch (e) { return null; } };
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} };
  const clipOf = (n) => (state.clips[n] = state.clips[n] || { exposure: 0, temperature: 0, tint: 0 });
  const eff = (n) => {
    const c = state.clips[n] || {};
    const g = state.global;
    return { exposure: g.exposure + (c.exposure || 0), temperature: g.temperature + (c.temperature || 0), tint: g.tint + (c.tint || 0), saturation: g.saturation };
  };

  // ---- UI ----
  const GLOBAL = [
    ["exposure", "Exposure (stops)", -1, 3, 0.05],
    ["temperature", "Temperature (cool to warm)", -1, 1, 0.02],
    ["tint", "Tint (green to magenta)", -1, 1, 0.02],
    ["saturation", "Saturation", 0.5, 1.6, 0.02],
  ];
  const LOCAL = [["exposure", "Exposure", -1.5, 1.5, 0.05], ["temperature", "Temperature", -1, 1, 0.02], ["tint", "Tint", -1, 1, 0.02]];
  const fmt = (v) => (Math.abs(v) < 1e-9 ? "0" : (v > 0 ? "+" : "") + v.toFixed(2));
  const slider = (scope, k, label, lo, hi, step) =>
    `<label class="gr-s"><span>${label}</span><input type="range" min="${lo}" max="${hi}" step="${step}" data-scope="${scope}" data-k="${k}" /><output></output></label>`;

  host.innerHTML = `
    <style>
      .gr { display: grid; gap: 16px; }
      .gr-global { display: grid; gap: 8px 24px; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); padding: 12px 14px; border: 1px solid var(--line); }
      .gr-s { display: grid; grid-template-columns: 1fr auto; gap: 0 8px; font-size: 0.85rem; color: var(--muted); }
      .gr-s input { grid-column: 1 / -1; width: 100%; accent-color: var(--accent); }
      .gr-s output { grid-row: 1; grid-column: 2; font-variant-numeric: tabular-nums; color: var(--ink); }
      .gr-local .gr-s { font-size: 0.8rem; }
      .gr-actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
      .gr-actions .note { color: var(--muted); font-size: 0.85rem; }
      .gr-grid { display: grid; gap: 18px 14px; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); }
      .gr-card canvas { display: block; width: 100%; height: auto; background: #000; cursor: pointer; }
      .gr-card h4 { margin: 6px 0 4px; font-weight: 400; font-size: 0.95rem; display: flex; justify-content: space-between; }
      .gr-card h4 button { border: 0; background: none; color: var(--link); font: inherit; font-size: 0.8rem; cursor: pointer; padding: 0; }
      .gr-local { display: grid; gap: 2px; }
    </style>
    <div class="gr">
      <p class="gr-help">Press and hold a still to see the previous grade. Settings are kept in this browser. When they look right, download grade.json and send it over, and every clip gets re-rendered with it.</p>
      <div class="gr-global">${GLOBAL.map((s) => slider("global", ...s)).join("")}</div>
      <div class="gr-actions">
        <button type="button" class="toggle" data-act="download">Download grade.json</button>
        <button type="button" class="toggle" data-act="copy">Copy settings</button>
        <button type="button" class="toggle" data-act="reset">Reset all</button>
        <span class="note"></span>
      </div>
      <div class="gr-grid">${names
        .map(
          (n) => `
          <figure class="gr-card" data-n="${n}">
            <canvas width="960" height="540"></canvas>
            <h4><span>${n.replace(/_/g, " ")}</span><button type="button" data-act="reset-clip">reset</button></h4>
            <div class="gr-local">${LOCAL.map((s) => slider(n, ...s)).join("")}</div>
          </figure>`
        )
        .join("")}</div>
    </div>`;

  const cards = {};
  names.forEach((n) => {
    const fig = host.querySelector(`.gr-card[data-n="${n}"]`);
    const canvas = fig.querySelector("canvas");
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const card = (cards[n] = { canvas, ctx, src: null, out: null, old: false, dirty: true });
    const img = new Image();
    img.onload = () => {
      ctx.drawImage(img, 0, 0, 960, 540);
      card.src = ctx.getImageData(0, 0, 960, 540);
      card.out = ctx.createImageData(960, 540);
      card.dirty = true;
      schedule();
    };
    img.src = `/tools/grader/frames/${n}.png`;
    const hold = (on) => { card.old = on; card.dirty = true; schedule(); };
    canvas.addEventListener("pointerdown", () => hold(true));
    ["pointerup", "pointerleave", "pointercancel"].forEach((e) => canvas.addEventListener(e, () => card.old && hold(false)));
  });

  let raf = 0;
  function schedule() {
    if (!raf) raf = requestAnimationFrame(draw);
  }
  function draw() {
    raf = 0;
    names.forEach((n) => {
      const c = cards[n];
      if (!c.src || !c.dirty) return;
      c.dirty = false;
      render(c.src, c.out, c.old ? OLD : eff(n));
      c.ctx.putImageData(c.out, 0, 0);
    });
  }

  function syncInputs() {
    host.querySelectorAll("input[type=range]").forEach((inp) => {
      const v = inp.dataset.scope === "global" ? state.global[inp.dataset.k] : (state.clips[inp.dataset.scope] || {})[inp.dataset.k] || 0;
      inp.value = v;
      inp.nextElementSibling.textContent = inp.dataset.k === "saturation" ? Number(v).toFixed(2) : fmt(Number(v));
    });
  }
  const markAll = () => names.forEach((n) => (cards[n].dirty = true));

  host.addEventListener("input", (e) => {
    const inp = e.target;
    if (inp.type !== "range") return;
    const v = Number(inp.value);
    if (inp.dataset.scope === "global") {
      state.global[inp.dataset.k] = v;
      markAll();
    } else {
      clipOf(inp.dataset.scope)[inp.dataset.k] = v;
      cards[inp.dataset.scope].dirty = true;
    }
    inp.nextElementSibling.textContent = inp.dataset.k === "saturation" ? v.toFixed(2) : fmt(v);
    save();
    schedule();
  });

  const note = host.querySelector(".gr-actions .note");
  function exportJSON() {
    const clips = {};
    Object.entries(state.clips).forEach(([n, c]) => {
      if (c.exposure || c.temperature || c.tint) clips[n] = c;
    });
    return JSON.stringify({ global: state.global, clips }, null, 2) + "\n";
  }
  host.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-act]");
    if (!b) return;
    const act = b.dataset.act;
    if (act === "download") {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([exportJSON()], { type: "application/json" }));
      a.download = "grade.json";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      note.textContent = "Saved grade.json to your downloads.";
    } else if (act === "copy") {
      navigator.clipboard.writeText(exportJSON()).then(() => (note.textContent = "Copied."), () => (note.textContent = "Copy failed, use download."));
    } else if (act === "reset") {
      state = JSON.parse(JSON.stringify(DEFAULT));
      save(); syncInputs(); markAll(); schedule();
    } else if (act === "reset-clip") {
      const n = b.closest(".gr-card").dataset.n;
      delete state.clips[n];
      save(); syncInputs(); cards[n].dirty = true; schedule();
    }
  });

  // start from the draft in this browser, else from the grade the site was last rendered with
  const draft = load();
  const ready = draft ? Promise.resolve(draft) : fetch("/tools/grade.json").then((r) => (r.ok ? r.json() : null), () => null);
  ready.then((g) => {
    if (g && g.global) state = { global: { ...DEFAULT.global, ...g.global }, clips: g.clips || {} };
    syncInputs(); markAll(); schedule();
  });
})();
