/* Fig2Anim: three scroll-triggered SVG animations recreating parts of the paper's Figure 2
 * ("Two opportunities to reduce wall-clock learning time").
 *
 *   const ctl = Fig2Anim.mount(containerElement, "online" | "deploy" | "collapse");
 *   ctl.play(); ctl.seek(seconds); ctl.finish();   // optional manual control
 *
 * The SVG is rebuilt at the container's pixel width (so text stays legible on phones), starts when
 * the container is 40% in view, plays once, then offers a small "replay" button.
 * It plays even with the system Reduce Motion setting on. No dependencies.
 */
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  // Text takes the site's font from CSS (var(--font), see fig2anim.css); labels are re-measured when it changes.

  // Paper colours (make_figures.py), with the rgba() tints flattened onto white.
  const C = {
    INK: '#1A1A1A', GRAY: '#6B6B6B', SPINE: '#333333', WHITE: '#FFFFFF',
    IDLE: '#E7E7E7',                      // T2_IDLE
    GD: '#C2C2C2', GON: '#818181',        // T2_GD = BLACK@.30, T2_GON = BLACK@.62 (prior pipelines)
    BD: '#ABC5DE', BI: '#568CBD', BON: '#2C6FAD',  // T2_BD/BI/BON = BLUE@.4/.8/1 (Live Imitation)
    QRED: '#DF8C8C',                      // T2_QRED = RED@.6
    CELL_K: ['#DEDEDE', '#EFEFEF'],       // BLACK@.16 / .08 (batch-online policy cells)
    CELL_B: ['#C0D4E6', '#DDE8F2'],       // BLUE@.30 / .16 (fully online policy cells)
  };

  // ------------------------------------------------------------------ tiny tween engine
  const easeIO = p => (p < .5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);
  const easeOut = p => 1 - Math.pow(1 - p, 3);
  const lin = p => p;
  const lerp = (a, b, p) => a + (b - a) * p;
  const clamp01 = p => Math.max(0, Math.min(1, p));
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const mixColor = (a, b, p) => {
    const A = hex(a), B = hex(b);
    return 'rgb(' + A.map((v, i) => Math.round(lerp(v, B[i], p))).join(',') + ')';
  };
  let uidN = 0;
  const uids = new WeakMap();
  const uid = o => { if (!uids.has(o)) uids.set(o, ++uidN); return uids.get(o); };

  class Timeline {
    constructor() { this.tw = []; this.dur = 0; this.groups = null; }
    // Tweens sharing a key drive the same property; the latest one that has started wins,
    // and before any has started the earliest one holds its start value.
    add(key, t0, dur, fn, ez) {
      this.tw.push({ key, t0, dur: Math.max(dur, 1e-4), fn, ez: ez || easeIO });
      this.dur = Math.max(this.dur, t0 + dur); this.groups = null; return this;
    }
    attr(el, attrs, t0, dur, ez) {
      for (const a in attrs) {
        const [f, t] = attrs[a];
        const col = typeof f === 'string';
        this.add(uid(el) + ':' + a, t0, dur,
          p => el.setAttribute(a, col ? mixColor(f, t, p) : +lerp(f, t, p).toFixed(2)), ez);
      }
      return this;
    }
    fade(el, from, to, t0, dur) { return this.attr(el, { opacity: [from, to] }, t0, dur); }
    render(t) {
      if (!this.groups) {
        const g = new Map();
        for (const w of this.tw) { if (!g.has(w.key)) g.set(w.key, []); g.get(w.key).push(w); }
        for (const arr of g.values()) arr.sort((a, b) => a.t0 - b.t0);
        this.groups = [...g.values()];
      }
      for (const arr of this.groups) {
        let w = arr[0];
        for (const x of arr) if (x.t0 <= t) w = x;
        w.fn(w.ez(clamp01((t - w.t0) / w.dur)));
      }
    }
  }

  // ------------------------------------------------------------------ SVG helpers
  function mk(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  const rect = (p, x, y, w, h, fill, extra) => mk('rect', Object.assign({ x, y, width: Math.max(0, w), height: h, fill }, extra || {}), p);
  function txt(p, x, y, s, o) {
    o = o || {};
    const e = mk('text', {
      x, y, 'font-size': o.size || 13, fill: o.color || C.INK, 'text-anchor': o.anchor || 'start',
      'font-style': o.italic ? 'italic' : null, opacity: o.opacity,
    }, p);
    e.textContent = s;
    return e;
  }
  // a label centred in a bar
  const barLabel = (p, cx, yTop, h, s, color, size, opacity) =>
    txt(p, cx, yTop + h / 2 + size * .34, s, { size, color, anchor: 'middle', opacity });
  // shorten (or hide) a label that does not fit
  function fit(el, maxW, alts) {
    if (el.getComputedTextLength() <= maxW) return;
    for (const a of alts || []) { el.textContent = a; if (el.getComputedTextLength() <= maxW) return; }
    el.setAttribute('visibility', 'hidden');
  }
  function fitSize(el, maxW, minSize) {
    let s = +el.getAttribute('font-size');
    while (el.getComputedTextLength() > maxW && s > minSize) { s -= .5; el.setAttribute('font-size', s); }
  }
  // a horizontal arrow whose head sits at x2; set(x1, x2) redraws it
  function hArrow(p, y, color, sw) {
    const g = mk('g', {}, p);
    const l = mk('line', { y1: y, y2: y, stroke: color, 'stroke-width': sw || 1.1 }, g);
    const h = mk('path', { fill: color }, g);
    const hl = 7, hw = 3.2;
    return {
      g,
      set(x1, x2) {
        const d = x2 >= x1 ? 1 : -1;
        l.setAttribute('x1', x1); l.setAttribute('x2', x2 - d * hl * .8);
        h.setAttribute('d', `M${x2},${y}L${x2 - d * hl},${y - hw}L${x2 - d * hl},${y + hw}Z`);
      },
    };
  }
  function downArrow(p, x, yTop, yTip, color) {
    const g = mk('g', {}, p);
    mk('line', { x1: x, x2: x, y1: yTop, y2: yTip - 5, stroke: color, 'stroke-width': 1.4 }, g);
    mk('path', { d: `M${x},${yTip}L${x - 3.4},${yTip - 7}L${x + 3.4},${yTip - 7}Z`, fill: color }, g);
    return g;
  }
  function vline(p, x, y1, y2, color, sw, dash) {
    return mk('line', { x1: x, x2: x, y1, y2, stroke: color, 'stroke-width': sw, 'stroke-dasharray': dash }, p);
  }
  const setX = (el, x) => { el.setAttribute('x1', x); el.setAttribute('x2', x); };
  let clipN = 0;

  // ------------------------------------------------------------------ panel (a) layout, shared by "online" and "collapse"
  const D = 1.6, T = 1.4, I = .9, R = .9, P = D + T;   // demos, offline training, one interv. batch, one retraining
  const E1 = P + 3 * (I + R), E2 = P + 3 * I, E3 = D + 3 * I;   // row ends: a.1, a.2, a.3

  function layoutA(W) {
    const narrow = W < 560;
    const L = {
      narrow, W,
      x0: narrow ? 46 : 116, right: narrow ? 6 : 12,
      fsL: narrow ? 11.5 : 13.5, fsS: narrow ? 11 : 13, fsT: narrow ? 13.5 : 16,
      th: narrow ? 23 : 27, gap: 6,
    };
    L.sc = (W - L.x0 - L.right) / E1;
    L.sx = u => L.x0 + u * L.sc;
    L.tx = narrow ? 0 : L.x0;            // titles start at the bar start, or flush left on phones
    L.yTop = 15; L.yT = 50; L.yR = 62; L.yG = L.yR + L.th + L.gap;
    L.bot = L.yG + L.th;
    L.yAnno = L.bot + 21; L.yAxis = L.bot + 40; L.yAxisL = L.yAxis + 18; L.H = L.yAxisL + 6;
    return L;
  }
  function laneLabels(svg, L) {
    const o = { size: L.fsL, color: C.GRAY, anchor: 'end' };
    txt(svg, L.x0 - 8, L.yR + L.th / 2 + L.fsL * .34, L.narrow ? 'robot' : 'human + robot', o);
    txt(svg, L.x0 - 8, L.yG + L.th / 2 + L.fsL * .34, 'GPU', o);
  }
  function timeAxis(svg, L, x1, x2, label) {
    const a = hArrow(svg, L.yAxis, C.GRAY, 1);
    a.set(x1, x2);
    txt(svg, (x1 + x2) / 2, L.yAxisL, label, { size: L.fsL, color: C.GRAY, anchor: 'middle' });
  }
  function title(svg, L, s, opacity) {
    const e = txt(svg, L.tx, L.yT, s, { size: L.fsT, opacity });
    fitSize(e, L.W - L.tx - 2, 9);
    return e;
  }
  // a clip rect that reveals [x0, ...) like time passing, plus a thin "now" cursor
  function sweep(svg, tl, L, uEnd, t0, dur) {
    const id = 'f2a-clip-' + (++clipN);
    const cp = mk('clipPath', { id }, mk('defs', {}, svg));
    const cr = mk('rect', { x: L.x0 - 2, y: 0, width: 0, height: L.H }, cp);
    const g = mk('g', { 'clip-path': `url(#${id})` }, svg);
    const cur = vline(svg, L.x0, L.yR - 5, L.bot + 5, C.GRAY, 1, null);
    tl.add('sweep' + id, t0, dur, p => {
      const x = L.sx(uEnd * p);
      cr.setAttribute('width', p >= 1 ? L.W : x - L.x0 + 2);
      setX(cur, x);
    }, lin);
    tl.fade(cur, 0, .7, t0, .2).fade(cur, .7, 0, t0 + dur - .05, .35);
    return g;
  }
  function endMarker(svg, L, u) {
    return vline(svg, L.sx(u), L.yR - 5, L.bot + 5, C.INK, 1.5, null);
  }
  // dotted line at the old end, an arrow growing to the new end, and an italic note under the lanes
  // notePos: optional {x, y, anchor} for the note (default centred under the arrow)
  function savedTime(svg, tl, L, uOld, uNew, note, tGhost, tArrow, notePos) {
    const ghost = vline(svg, L.sx(uOld), L.yR - 5, L.bot + 5, C.GRAY, .9, '2 2.5');
    tl.fade(ghost, 0, 1, tGhost, .4);
    const ym = L.yG + L.th / 2;
    const a = hArrow(svg, ym, C.GRAY, 1.1);
    tl.add('arrow' + uid(a.g), tArrow, .6, p => {
      a.g.setAttribute('opacity', p > 0 ? 1 : 0);
      a.set(L.sx(uOld), lerp(L.sx(uOld), L.sx(uNew) + 4, Math.max(p, .02)));
    });
    const np = notePos || { x: L.sx((uOld + uNew) / 2), y: L.yAnno, anchor: 'middle' };
    const tw = txt(svg, np.x, np.y, note, { size: L.fsL, color: C.GRAY, anchor: np.anchor, italic: true, opacity: 0 });
    if (np.anchor === 'middle') {                               // keep it inside the SVG
      const w = tw.getComputedTextLength();
      tw.setAttribute('x', Math.min(Math.max(np.x, w / 2 + 2), L.W - w / 2 - 2));
    }
    tl.fade(tw, 0, 1, tArrow + .25, .5);
  }

  const SCENES = {};

  // ------------------------------------------------------------------ 1. online: a.1 -> a.2
  SCENES.online = function (svg, W) {
    const L = layoutA(W), tl = new Timeline(), sx = L.sx, sc = L.sc, th = L.th, yR = L.yR, yG = L.yG;
    const t1 = title(svg, L, '(a.1) Offline training, then batch-online');
    const t2 = title(svg, L, '(a.2) Offline training, then fully online', 0);
    laneLabels(svg, L);

    const S0 = .15, SD = 2.0;            // the sweep that draws a.1
    const g = sweep(svg, tl, L, E1, S0, SD);
    const railR = rect(g, sx(0), yR, E1 * sc, th, C.IDLE), railG = rect(g, sx(0), yG, E1 * sc, th, C.IDLE);
    rect(g, sx(0), yR, D * sc, th, C.GD);
    rect(g, sx(D), yG, T * sc, th, C.GD);
    // +1px so that, once slid together, neighbouring blocks overlap instead of showing anti-aliased seams
    const inter = [0, 1, 2].map(k => rect(g, sx(P + k * (I + R)), yR, I * sc + (k < 2 ? 1 : 0), th, C.GON));
    const retr = [0, 1, 2].map(k => rect(g, sx(P + k * (I + R) + I), yG, R * sc + (k < 2 ? 1 : 0), th, C.GON));
    const mergedR = rect(g, sx(P), yR, 3 * I * sc, th, C.GON, { opacity: 0 });   // hides seams once merged
    const mergedG = rect(g, sx(P), yG, 3 * I * sc, th, C.GON, { opacity: 0 });
    const fs = L.fsS, room = I * sc - 4;
    fit(barLabel(g, sx(D / 2), yR, th, 'demos', C.INK, fs), D * sc - 4);
    fit(barLabel(g, sx(D + T / 2), yR, th, 'idle', C.GRAY, fs), T * sc - 4);
    fit(barLabel(g, sx(D + T / 2), yG, th, 'train', C.INK, fs), T * sc - 4);
    const lInt = barLabel(g, sx(P + I / 2), yR, th, 'interv.', C.WHITE, fs); fit(lInt, room, ['int.']);
    const lIdle = barLabel(g, sx(P + I + R / 2), yR, th, 'idle', C.GRAY, fs); fit(lIdle, room);
    const lRet = barLabel(g, sx(P + I + R / 2), yG, th, 'retrain', C.WHITE, fs); fit(lRet, room, ['retr.']);
    const lInts = barLabel(g, sx(P + 1.5 * I), yR, th, 'interventions', C.WHITE, fs, 0); fit(lInts, 3 * I * sc - 4, ['interv.']);
    const lTon = barLabel(g, sx(P + 1.5 * I), yG, th, 'train online', C.WHITE, fs, 0); fit(lTon, 3 * I * sc - 4);

    // end marker + "same target performance", which travel left together. As in the paper, the label sits on two
    // lines just above the lanes, flush right with the marker; where that would run into the title (phones) it sits
    // on one line under the lanes, still flush right with the marker, and the note moves under the dotted old end.
    const end = endMarker(svg, L, E1);
    const stp = mk('g', { transform: `translate(${sx(E1)},0)` }, svg);
    const lineH = L.fsL * 1.08;
    const sa = txt(stp, -1, L.yR - 7 - lineH, 'same target', { size: L.fsL, color: C.GRAY, anchor: 'end' });
    const sb = txt(stp, -1, L.yR - 7, 'performance', { size: L.fsL, color: C.GRAY, anchor: 'end' });
    const titleEnd = L.tx + Math.max(t1.getComputedTextLength(), t2.getComputedTextLength());
    const wStp = Math.max(sa.getComputedTextLength(), sb.getComputedTextLength());
    let notePos = null;
    if (sx(E2) - wStp - 10 < titleEnd) {
      sa.remove(); sb.setAttribute('y', L.yAnno); sb.textContent = 'same target performance';
      const wOne = sb.getComputedTextLength(), note = 'idle time removed';
      const probe = txt(svg, 0, 0, note, { size: L.fsL, italic: true }); const wNote = probe.getComputedTextLength(); probe.remove();
      const nx = sx(E1) - 1;
      if (nx - wNote > sx(E2) + 8) notePos = { x: nx, y: L.yAnno, anchor: 'end' };
      else { notePos = { x: nx, y: L.yAnno + lineH + 3, anchor: 'end' }; L.yAxis += lineH + 3; L.yAxisL += lineH + 3; L.H += lineH + 3; }
      if (wOne > sx(E2) - 2) sb.setAttribute('font-size', L.fsL - 1);
    }
    timeAxis(svg, L, sx(0), sx(E1), 'wall-clock time');
    const TE = S0 + SD;
    tl.fade(end, 0, 1, TE - .05, .3).fade(stp, 0, 1, TE, .4);

    // morph
    const M = TE + .55, MD = 1.15;
    for (const e of [lInt, lIdle, lRet]) tl.fade(e, 1, 0, M, .35);
    tl.fade(t1, 1, 0, M, .45).fade(t2, 0, 1, M + .35, .5);
    inter.forEach((e, k) => tl.attr(e, { x: [sx(P + k * (I + R)), sx(P + k * I)] }, M + .15, MD));
    retr.forEach((e, k) => tl.attr(e, { x: [sx(P + k * (I + R) + I), sx(P + k * I)] }, M + .15, MD));
    for (const r of [railR, railG]) tl.attr(r, { width: [E1 * sc, E2 * sc] }, M + .15, MD);
    tl.add('end', M + .15, MD, p => {
      const x = lerp(sx(E1), sx(E2), p);
      setX(end, x); stp.setAttribute('transform', `translate(${x.toFixed(2)},0)`);
    });
    tl.fade(mergedR, 0, 1, M + .15 + MD, .05).fade(mergedG, 0, 1, M + .15 + MD, .05);
    tl.fade(lInts, 0, 1, M + MD, .45).fade(lTon, 0, 1, M + MD, .45);
    savedTime(svg, tl, L, E1, E2, 'idle time removed', M + .2, M + .15 + MD, notePos);
    return { tl, H: L.H };
  };

  // ------------------------------------------------------------------ 3. collapse: a.2 -> a.3
  SCENES.collapse = function (svg, W) {
    const L = layoutA(W), tl = new Timeline(), sx = L.sx, sc = L.sc, th = L.th, yR = L.yR, yG = L.yG;
    const t2 = title(svg, L, '(a.2) Offline training, then fully online');
    const t3 = title(svg, L, '(a.3) Live imitation (random weights, fully online)', 0);
    laneLabels(svg, L);
    timeAxis(svg, L, sx(0), sx(E1), 'wall-clock time');

    // the offline stage bracket (Q1)
    const br = mk('g', { opacity: 0 }, svg), yb = L.yTop + 9;
    mk('line', { x1: sx(0), x2: sx(P), y1: yb, y2: yb, stroke: C.QRED, 'stroke-width': 1.3 }, br);
    vline(br, sx(0), yb - 4, yb + 4, C.QRED, 1.3); vline(br, sx(P), yb - 4, yb + 4, C.QRED, 1.3);
    txt(br, sx(P / 2), L.yTop, 'offline stage', { size: L.fsL, color: C.QRED, anchor: 'middle' });

    const S0 = .1, SD = 1.2;
    const g = sweep(svg, tl, L, E2, S0, SD);
    const demos = rect(g, sx(0), yR, D * sc, th, C.GD);
    const idleR = rect(g, sx(D), yR, T * sc, th, C.IDLE);
    const ints = rect(g, sx(P), yR, 3 * I * sc, th, C.GON);
    const idleG = rect(g, sx(0), yG, D * sc, th, C.IDLE);
    const train = rect(g, sx(D), yG, T * sc, th, C.GD);
    const ton = rect(g, sx(P), yG, 3 * I * sc, th, C.GON);
    const fs = L.fsS;
    fit(barLabel(g, sx(D / 2), yR, th, 'demos', C.INK, fs), D * sc - 4);
    const lIdle = barLabel(g, sx(D + T / 2), yR, th, 'idle', C.GRAY, fs); fit(lIdle, T * sc - 4);
    const lTrain = barLabel(g, sx(D + T / 2), yG, th, 'train', C.INK, fs); fit(lTrain, T * sc - 4);
    const lInts = barLabel(g, sx(P + 1.5 * I), yR, th, 'interventions', C.WHITE, fs); fit(lInts, 3 * I * sc - 4, ['interv.']);
    const lTon = barLabel(g, sx(P + 1.5 * I), yG, th, 'train online', C.WHITE, fs); fit(lTon, 3 * I * sc - 4);

    const end = endMarker(svg, L, E2);
    const TE = S0 + SD;
    tl.fade(end, 0, 1, TE - .05, .3).fade(br, 0, 1, TE + .1, .45);

    // 1) idle time and offline training fade out; 2) online blocks slide to t = 0 and turn blue
    const F = TE + .75, M = F + .55, MD = 1.15;
    for (const e of [idleR, idleG, train, lIdle, lTrain]) tl.fade(e, 1, 0, F, .5);
    tl.fade(br, 1, 0, M + .2, .6);
    tl.attr(ints, { x: [sx(P), sx(D)] }, M, MD);
    tl.attr(lInts, { x: [sx(P + 1.5 * I), sx(D + 1.5 * I)] }, M, MD);
    tl.attr(ton, { x: [sx(P), sx(0)], width: [3 * I * sc, E3 * sc] }, M, MD);
    tl.attr(lTon, { x: [sx(P + 1.5 * I), sx(E3 / 2)] }, M, MD);
    tl.add('end', M, MD, p => setX(end, lerp(sx(E2), sx(E3), p)));
    tl.attr(demos, { fill: [C.GD, C.BD] }, M + .3, MD)
      .attr(ints, { fill: [C.GON, C.BI] }, M + .3, MD)
      .attr(ton, { fill: [C.GON, C.BON] }, M + .3, MD);
    tl.fade(t2, 1, 0, M, .45).fade(t3, 0, 1, M + .35, .5);
    savedTime(svg, tl, L, E2, E3, 'offline stage removed', M + .05, M + MD);
    return { tl, H: L.H };
  };

  // ------------------------------------------------------------------ 2. deploy: panel (b), batch-online vs fully online
  SCENES.deploy = function (svg, W) {
    const narrow = W < 560;
    const U = .75, x0 = narrow ? 2 : 116, right = narrow ? 8 : 14;
    const sc = (W - x0 - right) / U, sx = u => x0 + u * sc;
    const fsL = narrow ? 11.5 : 13.5, fsN = narrow ? 13 : 15, fsPi = narrow ? 13 : 15, th = narrow ? 28 : 32;
    const tl = new Timeline();
    const rows = [
      { name: 'Batch-online', b: [0, .25, .50, .75], cells: C.CELL_K },
      { name: 'Fully online', b: [0, .11, .22, .33, .44, .55], cells: C.CELL_B },
    ];
    // legend
    downArrow(svg, x0 + 5, 2, 17, C.QRED);
    txt(svg, x0 + 15, 14, 'updated weights deployed', { size: fsL, color: C.QRED });

    const C0 = .3, CD = 3.0;              // data collected at a constant rate in both rows (a race)
    const tc = u => C0 + u / U * CD;
    let y = 30;
    for (const r of rows) {
      if (narrow) { r.yName = y + 13; y += 19; }
      r.yA = y; r.y = y + 17; y = r.y + th + 28;
      const g = mk('g', {}, svg);
      if (!narrow) txt(svg, x0 - 12, r.y + th / 2 + fsN * .34, r.name, { size: fsN, anchor: 'end' });
      else txt(svg, x0, r.yName, r.name, { size: fsN });
      r.outline = rect(g, sx(0), r.y, 0, th, C.WHITE, { stroke: C.SPINE, 'stroke-width': 1 });
      r.cellEls = [];
      for (let j = 0; j < r.b.length - 1; j++) {
        const a = r.b[j], b = r.b[j + 1];
        r.cellEls.push(rect(g, sx(a), r.y + .5, 0, th - 1, r.cells[j % 2]));
        const t = mk('text', { x: sx((a + b) / 2), y: r.y + th / 2 + fsPi * .3, 'font-size': fsPi, fill: C.INK, 'text-anchor': 'middle', opacity: 0 }, g);
        mk('tspan', { 'font-style': 'italic' }, t).textContent = 'π';
        mk('tspan', { 'font-size': fsPi * .7, dy: fsPi * .28 }, t).textContent = String(j);
        tl.fade(t, 0, 1, tc(a + (b - a) * .3), .35);
      }
      for (const x of r.b.slice(1, -1)) {          // red divider + arrow where the deployed policy changes
        const dv = rect(g, sx(x) - 1.8, r.y, 3.6, th, C.QRED, { opacity: 0 });
        const ar = downArrow(g, sx(x), r.yA, r.y - 1, C.QRED);
        tl.fade(dv, 0, 1, tc(x), .25);
        tl.add('drop' + uid(ar), tc(x), .45, p => {
          ar.setAttribute('opacity', p); ar.setAttribute('transform', `translate(0,${(-9 * (1 - p)).toFixed(2)})`);
        }, easeOut);
      }
      r.end = vline(svg, sx(r.b[r.b.length - 1]), r.y - 5, r.y + th + 5, C.INK, 1.5);
      tl.fade(r.end, 0, 1, tc(r.b[r.b.length - 1]), .3);
    }
    tl.add('cursor', C0, CD, p => {
      const c = U * p;
      for (const r of rows) {
        const e = Math.min(c, r.b[r.b.length - 1]);
        r.outline.setAttribute('width', e * sc);
        r.outline.setAttribute('opacity', e > 0 ? 1 : 0);
        r.cellEls.forEach((el, j) => el.setAttribute('width', Math.max(0, Math.min(e, r.b[j + 1]) - r.b[j]) * sc));
      }
    }, lin);

    const [r1, r2] = rows, TE = C0 + CD;
    const stp = txt(svg, sx(.75), r1.y + th + 18, 'same target performance', { size: fsL, color: C.GRAY, anchor: 'end', opacity: 0 });
    tl.fade(stp, 0, 1, TE + .05, .45);
    // the fully online row needs less human data
    const ghost = vline(svg, sx(.75), r2.y, r2.y + th, C.GRAY, .9, '2 2.5');
    tl.fade(ghost, 0, 1, TE + .2, .4);
    const a = hArrow(svg, r2.y + th / 2, C.GRAY, 1.1);
    tl.add('arrow', TE + .35, .6, p => {
      a.g.setAttribute('opacity', p > 0 ? 1 : 0);
      a.set(sx(.75), lerp(sx(.75), sx(.55) + 5, Math.max(p, .02)));
    });
    const less = txt(svg, sx(.75), r2.y + th + 18, 'less human data', { size: fsL, color: C.GRAY, anchor: 'end', italic: true, opacity: 0 });
    tl.fade(less, 0, 1, TE + .6, .5);

    const yAx = r2.y + th + 36;
    const ax = hArrow(svg, yAx, C.GRAY, 1);
    ax.set(sx(0), sx(U));
    txt(svg, sx(U / 2), yAx + 18, 'human data collected', { size: fsL, color: C.GRAY, anchor: 'middle' });
    return { tl, H: yAx + 24 };
  };

  // ------------------------------------------------------------------ mounting
  // Rebuild (re-measure every label) when the site switches fonts (custom `fontchange` event on document) and
  // whenever a web font finishes loading.
  function watchFont(rebuild) {
    let pend = 0;
    const go = () => { cancelAnimationFrame(pend); pend = requestAnimationFrame(() => rebuild()); };
    document.addEventListener('fontchange', () => { go(); if (document.fonts) document.fonts.ready.then(go); });
    if (document.fonts) {
      if (document.fonts.addEventListener) document.fonts.addEventListener('loadingdone', go);
      document.fonts.ready.then(go);
    }
  }
  const reduced = () => false; // plays even with the system Reduce Motion setting on (author's choice)

  function mount(container, name) {
    if (!SCENES[name]) throw new Error('Fig2Anim: unknown animation "' + name + '"');
    const wrap = document.createElement('div');
    wrap.className = 'fig2anim fig2anim-' + name;
    const holder = document.createElement('div');
    holder.className = 'fig2anim-svg';
    const btn = document.createElement('button');
    btn.type = 'button'; btn.className = 'fig2anim-replay'; btn.textContent = 'replay';
    btn.setAttribute('aria-label', 'Replay animation');
    wrap.append(holder, btn);
    container.appendChild(wrap);

    const st = { t: 0, state: 'waiting', scene: null, raf: 0, width: 0, start: 0 };

    function build() {
      const W = Math.round(holder.clientWidth || container.clientWidth || 640);
      st.width = W;
      holder.textContent = '';
      const svg = mk('svg', { xmlns: NS, width: W, role: 'img' }, holder);
      const s = SCENES[name](svg, W);
      svg.setAttribute('height', Math.ceil(s.H));
      svg.setAttribute('viewBox', `0 0 ${W} ${Math.ceil(s.H)}`);
      st.scene = s;
      s.tl.render(st.t);
    }
    function showReplay(on) { wrap.classList.toggle('fig2anim-done', on); }
    function frame(now) {
      st.t = Math.min((now - st.start) / 1000, st.scene.tl.dur);
      st.scene.tl.render(st.t);
      if (st.t >= st.scene.tl.dur) { st.state = 'done'; st.raf = 0; showReplay(true); return; }
      st.raf = requestAnimationFrame(frame);
    }
    function play() {
      if (reduced()) return finish();
      cancelAnimationFrame(st.raf);
      st.state = 'playing'; st.t = 0; showReplay(false);
      st.scene.tl.render(0);
      st.start = performance.now();
      st.raf = requestAnimationFrame(frame);
    }
    function seek(t) {
      cancelAnimationFrame(st.raf); st.raf = 0;
      st.t = Math.max(0, Math.min(t, st.scene.tl.dur));
      st.state = st.t >= st.scene.tl.dur ? 'done' : 'paused';
      st.scene.tl.render(st.t); showReplay(st.state === 'done');
    }
    function finish() { seek(Infinity); if (reduced()) showReplay(false); }

    build();
    watchFont(build);
    btn.addEventListener('click', play);

    if (reduced()) finish();
    else if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver(es => {
        if (es.some(e => e.isIntersecting) && st.state === 'waiting') { io.disconnect(); play(); }
      }, { threshold: .4 });
      io.observe(wrap);
      st.io = io;
    } else finish();

    if ('ResizeObserver' in window) {
      let pend = 0;
      new ResizeObserver(() => {
        cancelAnimationFrame(pend);
        pend = requestAnimationFrame(() => {
          if (Math.abs((holder.clientWidth || 0) - st.width) > 1) build();
        });
      }).observe(holder);
    }
    return {
      play, seek, finish, element: wrap,
      get duration() { return st.scene.tl.dur; },
      stopObserving() { if (st.io) st.io.disconnect(); st.state = st.state === 'waiting' ? 'paused' : st.state; },
    };
  }

  window.Fig2Anim = { mount, names: Object.keys(SCENES) };
})();
