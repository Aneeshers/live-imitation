/* Fig6Anim: the paper's Figure 6 (main results) as a staged, scroll-triggered animation.
 *
 *   const ctl = Fig6Anim.mount(containerElement [, { data: window.RESULTS }]);
 *   ctl.play(); ctl.seek(seconds); ctl.finish(); ctl.view("power" | "online");
 *
 * Needs assets/results.js (window.RESULTS, written by tools/export_results.py from the paper's CSVs).
 * Story: a wall-clock cursor sweeps all four tasks from power-on (baselines' offline stages fill as bars, their
 * curves start after them, Live imitation rises from minute 0); then the offline stages collapse and every method
 * starts at online minute 0, and the gap at the end of the online budget is marked. Two toggles switch views after.
 * Text uses the site font through CSS (var(--font)); labels are re-measured on `fontchange` and font loads.
 */
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const C = { INK: '#1A1A1A', GRAY: '#6B6B6B', SPINE: '#333333', BLUE: '#2C6FAD', WHITE: '#FFFFFF' };
  const BAR_Y0 = -9, BAR_DY = 7;              // offline-stage bar slots, in success units (make_figures.py)
  const STAT = { a: 17, b: 40, c: 88, d: 100 }; // the seven-task claim (paper abstract)

  const clamp01 = p => Math.max(0, Math.min(1, p));
  const lerp = (a, b, p) => a + (b - a) * p;
  const easeIO = p => (p < .5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);
  const easeSine = p => (1 - Math.cos(Math.PI * p)) / 2;
  const easeOut = p => 1 - Math.pow(1 - p, 3);
  const fmtNum = v => String(+v.toFixed(2));
  const fmtPts = v => '+' + String(+v.toFixed(1)) + ' pts';

  function mk(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function txt(p, x, y, s, o) {
    o = o || {};
    const e = mk('text', {
      x, y, 'font-size': o.size || 12, fill: o.color || C.INK, 'text-anchor': o.anchor || 'start',
      'font-style': o.italic ? 'italic' : null, opacity: o.opacity, transform: o.transform, class: o.cls,
    }, p);
    e.textContent = s;
    return e;
  }
  const html = (tag, cls, parent, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  };

  // points of a polyline up to x <= c (interpolating the cut)
  function cutAt(xs, ys, c) {
    const out = [];
    for (let i = 0; i < xs.length; i++) {
      if (xs[i] <= c) out.push([xs[i], ys[i]]);
      else {
        if (i > 0 && xs[i - 1] < c) {
          const t = (c - xs[i - 1]) / (xs[i] - xs[i - 1]);
          out.push([c, lerp(ys[i - 1], ys[i], t)]);
        }
        break;
      }
    }
    return out;
  }
  function yAt(xs, ys, x) {
    if (x <= xs[0]) return ys[0];
    for (let i = 1; i < xs.length; i++) if (x <= xs[i]) return lerp(ys[i - 1], ys[i], (x - xs[i - 1]) / (xs[i] - xs[i - 1]));
    return ys[ys.length - 1];
  }

  // ------------------------------------------------------------------ data prep
  function prepare(R) {
    return R.tasks.map(T => {
      const lx = [], ly = [];
      for (const pc of T.live.pieces) pc.x.forEach((x, i) => {
        if (lx.length && Math.abs(lx[lx.length - 1] - x) < 1e-9) return;   // the shared point at switch_min
        lx.push(x); ly.push(pc.y[i]);
      });
      const order = ['hilserl', 'expo_ft', 'bc_warm'];
      const slots = order.filter(a => T.baselines.some(b => b.arm === a && b.prep_min > 0));
      const base = order.map(a => T.baselines.find(b => b.arm === a)).filter(Boolean)
        .map(b => Object.assign({}, b, { slot: slots.indexOf(b.arm), xp: b.x.map(v => v + b.prep_min) }));
      return { T, lx, ly, base, nslots: slots.length, d: T.derived };
    });
  }

  // ------------------------------------------------------------------ layout
  function layout(W, n) {
    const cols = W >= 720 ? 4 : 2, narrow = cols < 4;
    const L = { W, cols, rows: Math.ceil(n / cols), narrow };
    L.left = narrow ? 38 : 54; L.right = narrow ? 6 : 8; L.gx = narrow ? 18 : 24;
    L.pw = (W - L.left - L.right - (cols - 1) * L.gx) / cols;
    L.ph = narrow ? Math.round(Math.max(104, Math.min(140, L.pw * .8))) : Math.round(Math.max(120, Math.min(165, L.pw * .66)));
    L.fsT = narrow ? 13.5 : 15.5; L.fsK = narrow ? 11 : 12.5; L.fsA = narrow ? 12.5 : 14; L.lw = narrow ? 2 : 2.5;
    L.titleH = narrow ? 24 : 28; L.rowH = L.titleH + L.ph + (narrow ? 44 : 50);
    L.H = L.rows * L.rowH + 2;
    L.panel = k => {
      const col = k % cols, row = Math.floor(k / cols);
      const x0 = L.left + col * (L.pw + L.gx), top = row * L.rowH + L.titleH;
      return { col, row, x0, top, bot: top + L.ph, rowLast: row === L.rows - 1 };
    };
    return L;
  }

  // ------------------------------------------------------------------ the SVG scene
  function buildScene(svg, L, P, R) {
    const panels = [];
    const tick = (g, x1, y1, x2, y2) => mk('line', { x1, y1, x2, y2, stroke: C.SPINE, 'stroke-width': 1 }, g);
    // y label and x-axis titles, one per grid row
    for (let r = 0; r < L.rows; r++) {
      const top = r * L.rowH + L.titleH, cy = top + L.ph / 2;
      txt(svg, 0, 0, 'Success (%)', { size: L.fsA, anchor: 'middle', transform: `translate(${L.narrow ? 11 : 14},${cy}) rotate(-90)` });
    }
    const axisTitles = [];
    for (let r = 0; r < L.rows; r++) {
      const y = r * L.rowH + L.titleH + L.ph + (L.narrow ? 37 : 42);
      const cx = L.left + (L.W - L.left - L.right) / 2;
      const a = txt(svg, cx, y, 'Minutes from power-on', { size: L.fsA, anchor: 'middle' });
      const b = txt(svg, cx, y, 'Online minutes', { size: L.fsA, anchor: 'middle', opacity: 0 });
      axisTitles.push([a, b]);
    }
    const clock = txt(svg, L.W - L.right, (L.rows - 1) * L.rowH + L.titleH + L.ph + (L.narrow ? 37 : 42), '',
      { size: L.fsK, color: C.GRAY, anchor: 'end', italic: true, opacity: 0 });

    P.forEach((D, k) => {
      const T = D.T, g0 = L.panel(k), pw = L.pw, ph = L.ph;
      const g = mk('g', {}, svg);
      const titleX = L.narrow ? g0.x0 : g0.x0 + pw / 2;
      txt(g, titleX, g0.top - (L.narrow ? 9 : 11), T.title, { size: L.fsT, anchor: L.narrow ? 'start' : 'middle' });
      const id = 'f6clip' + (++clipN);
      const clipX = mk('clipPath', { id }, svg.querySelector('defs'));
      mk('rect', { x: g0.x0 - 3, y: g0.top - 40, width: pw + 6, height: ph + 80 }, clipX);

      const spL = tick(g, g0.x0, 0, g0.x0, 0), spB = tick(g, g0.x0, 0, g0.x0 + pw, 0);
      const yt = [0, 50, 100].map(v => ({
        v, line: tick(g, g0.x0 - 3, 0, g0.x0, 0),
        lab: g0.col === 0 ? txt(g, g0.x0 - 5, 0, String(v), { size: L.fsK, anchor: 'end' }) : null,
      }));
      // x ticks for both views, each at its own final positions; they cross-fade
      const xTicks = (ticks, xmax) => {
        const tg = mk('g', {}, g);
        let tv = ticks.slice();
        if (tv.length > 3 && pw < 170) tv = tv.filter((_, i) => i % 2 === 0);   // min_ticks: narrow panels keep every other
        tv.forEach((v, i) => {
          const x = g0.x0 + v / xmax * pw;
          tick(tg, x, g0.bot, x, g0.bot + 3);
          const anchor = tv.length > 1 && i === 0 ? 'start' : (i === tv.length - 1 && tv.length > 1 && v >= 0.97 * xmax ? 'end' : 'middle');   // a last tick short of the axis end stays centred
          txt(tg, x, g0.bot + 4 + L.fsK, fmtNum(v) + ' min', { size: L.fsK, anchor });
        });
        return tg;
      };
      const xtP = xTicks(T.power_axis.xticks, T.power_axis.xmax);
      const xtO = xTicks(T.online_axis.xticks, T.online_axis.xmax - T.online_axis.xmin);

      const plot = mk('g', { 'clip-path': `url(#${id})` }, g);
      const bars = [];
      for (const b of D.base) for (const s of b.bars) {
        bars.push({ b, s, el: mk('rect', { fill: R.phases[s.phase].color, height: 0 }, plot) });
      }
      const curves = D.base.map(b => ({
        b, el: mk('path', {
          fill: 'none', stroke: b.color, 'stroke-opacity': b.alpha, 'stroke-width': L.lw,
          'stroke-linecap': 'round', 'stroke-linejoin': 'round',
        }, plot),
      }));
      const live = mk('path', {
        fill: 'none', stroke: T.live.color, 'stroke-width': L.lw, 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
      }, plot);
      const cursor = mk('line', { stroke: '#9A9A9A', 'stroke-width': 1, opacity: 0 }, g);

      // variant tag ("+ IDQL", "+ residual RL") at the end of the live curve, as in the paper
      let tagP = null, tagO = null;
      if (T.live.tag) {
        tagP = txt(g, 0, 0, T.live.tag, { size: L.fsK + .5, color: T.live.tag_color, opacity: 0, cls: 'f6-halo' });
        tagO = txt(g, 0, 0, T.live.tag, { size: L.fsK + .5, color: T.live.tag_color, anchor: 'end', opacity: 0, cls: 'f6-halo' });
      }
      // annotation (power-on view): Live imitation's end point, before the first baseline starts online learning
      let annA = null;
      if (D.d.high_before_baselines_online) {
        annA = {
          line: mk('line', { stroke: C.GRAY, 'stroke-width': 1, 'stroke-dasharray': '2 2.5', opacity: 0 }, g),
          text: txt(g, 0, 0, `${Math.round(D.d.live_end_success)}% at ${fmtNum(D.d.live_end_min)} min`,
            { size: L.fsK, color: C.BLUE, italic: true, opacity: 0, cls: 'f6-halo' }),
        };
      }
      // annotation (online view): gap to the best baseline at the end of the budget
      const annB = {
        g: mk('g', { opacity: 0 }, g),
      };
      annB.path = mk('path', { fill: 'none', stroke: C.BLUE, 'stroke-width': 1.2 }, annB.g);
      annB.text = txt(annB.g, 0, 0, fmtPts(D.d.gap_points), { size: L.fsK, color: C.BLUE, anchor: 'end', cls: 'f6-halo' });

      panels.push({ D, T, g0, spL, spB, yt, xtP, xtO, bars, curves, live, cursor, tagP, tagO, annA, annB });
    });

    // place each gap label in the online view where no curve passes (right edge, near the bracket)
    panels.forEach(pn => {
      const { D, T, g0 } = pn, xmax = T.online_axis.xmax - T.online_axis.xmin;
      const Y = v => g0.top + (103 - v) / 106 * L.ph, X = v => g0.x0 + v / xmax * L.pw;
      const w = pn.annB.text.getComputedTextLength(), h = L.fsK;
      const xR = X(xmax) - 5, xL = xR - w;
      const series = [{ x: D.lx, y: D.ly }].concat(D.base.map(b => ({ x: b.x, y: b.y })));
      const obst = [];
      if (pn.tagO) {
        const tw = pn.tagO.getComputedTextLength(), ex = X(D.d.live_end_min), ey = Y(D.d.live_end_success);
        obst.push([ex - 3 - tw, ey - 4 - h, ex - 3, ey - 2]);
      }
      const yLive = Y(D.d.live_end_success), yBase = Y(D.d.best_baseline_final), ymid = (yLive + yBase) / 2;
      let best = null;
      for (let yc = Y(100) + h / 2; yc <= Y(2) - h / 2; yc += 1) {
        let clr = Infinity;
        for (let i = 0; i <= 12; i++) {
          const xs = lerp(xL - 3, xR + 3, i / 12), v = (xs - g0.x0) / L.pw * xmax;
          for (const s of series) clr = Math.min(clr, Math.abs(Y(yAt(s.x, s.y, Math.min(v, s.x[s.x.length - 1]))) - yc) - h / 2 - L.lw / 2);
        }
        for (const o of obst) if (!(xR < o[0] || xL > o[2])) clr = Math.min(clr, Math.max(o[1] - (yc + h / 2), (yc - h / 2) - o[3]));
        const score = clr >= 3 ? -Math.abs(yc - ymid) : -1e6 + clr;
        if (!best || score > best.score) best = { yc, score };
      }
      pn.annB.text.setAttribute('x', xR);
      pn.annB.text.setAttribute('y', best.yc + h * .35);
      const bx = X(xmax) + 4;
      pn.annB.path.setAttribute('d', `M${bx - 3},${yLive}H${bx}V${yBase}H${bx - 3}`);
    });
    return { panels, axisTitles, clock, cmax: Math.max(...P.map(D => D.T.power_axis.xmax)) };
  }
  let clipN = 0;

  // ------------------------------------------------------------------ drawing a state
  // s = { c: wall-clock cursor (min from power-on), q: 0 power-on view .. 1 online view, axes, annA[k], gap[k], clock }
  function draw(S, L, s) {
    const e = easeIO(clamp01(s.q));
    S.axisTitles.forEach(([a, b]) => { a.setAttribute('opacity', clamp01(1 - e * 2)); b.setAttribute('opacity', clamp01(e * 2 - 1)); });
    S.clock.setAttribute('opacity', s.clockOp || 0);
    if (s.clockOp) S.clock.textContent = `${Math.round(s.c)} min` + (L.narrow ? '' : ' from power-on');
    S.panels.forEach((pn, k) => {
      const { D, T, g0 } = pn, pw = L.pw, ph = L.ph;
      const xmaxO = T.online_axis.xmax - T.online_axis.xmin, xmaxP = T.power_axis.xmax;
      const Dq = lerp(xmaxP, xmaxO, e);
      const ylo = lerp(D.nslots ? BAR_Y0 - BAR_DY * (D.nslots - 1) - 4 : -3, -3, e);
      const X = v => g0.x0 + v / Dq * pw, Y = v => g0.top + (103 - v) / (103 - ylo) * ph;
      setLine(pn.spL, g0.x0, Y(lerp(0, -3, e)), g0.x0, Y(lerp(100, 103, e)));
      setLine(pn.spB, g0.x0, g0.bot, g0.x0 + pw, g0.bot);
      for (const t of pn.yt) {
        const y = Y(t.v);
        setLine(t.line, g0.x0 - 3, y, g0.x0, y);
        if (t.lab) t.lab.setAttribute('y', y + L.fsK * .34);
      }
      pn.xtP.setAttribute('opacity', clamp01(1 - e * 2));
      pn.xtO.setAttribute('opacity', clamp01(e * 2 - 1));
      // offline-stage bars: fill as the cursor passes, then collapse to nothing with the view change
      const bh = Math.max(3, BAR_DY / (103 - ylo) * ph * .72);
      for (const br of pn.bars) {
        const a = br.s.x0, b = Math.min(br.s.x1, s.c);
        const yb = Y(BAR_Y0 - BAR_DY * br.b.slot);
        br.el.setAttribute('x', X(a * (1 - e)));
        br.el.setAttribute('width', Math.max(0, X(b * (1 - e)) - X(a * (1 - e))));
        br.el.setAttribute('y', yb - bh / 2); br.el.setAttribute('height', bh);
        br.el.setAttribute('opacity', b > a ? 1 - e : 0);
      }
      for (const cv of pn.curves) {
        const b = cv.b, pts = cutAt(b.xp, b.y, s.c);
        cv.el.setAttribute('d', pathD(pts, x => X(x - b.prep_min * e), Y));
      }
      pn.live.setAttribute('d', pathD(cutAt(D.lx, D.ly, s.c), X, Y));
      // the cursor
      const cOn = s.cursorOp && s.c <= xmaxP ? s.cursorOp * clamp01((xmaxP - s.c) / (xmaxP * .04)) : 0;
      pn.cursor.setAttribute('opacity', cOn);
      if (cOn) setLine(pn.cursor, X(s.c), g0.top - 4, X(s.c), g0.bot);
      // tags
      const xe = D.d.live_end_min, ye = D.d.live_end_success;
      const reached = clamp01((s.c - xe) / 5);
      if (pn.tagP) {
        pn.tagP.setAttribute('x', X(xe) + 4); pn.tagP.setAttribute('y', Y(ye) + L.fsK * .36);
        pn.tagO.setAttribute('x', X(xe) - 3); pn.tagO.setAttribute('y', Y(ye) - 5);
        pn.tagP.setAttribute('opacity', reached * clamp01(1 - e * 2));
        pn.tagO.setAttribute('opacity', reached * clamp01(e * 2 - 1));
      }
      if (pn.annA) {
        const a = s.annA[k] || 0, fx = D.d.first_baseline_online_min;
        const lineOp = a * clamp01((s.c - fx) / 5), textOp = a * reached;
        const textY = Y(ye) + L.fsK * .36 + (pn.tagP ? L.fsK + 4 : 0);
        setLine(pn.annA.line, X(fx), Y(BAR_Y0) - bh, X(fx), Math.max(Y(80), textY + 6));
        pn.annA.line.setAttribute('opacity', lineOp);
        pn.annA.text.setAttribute('x', X(xe) + 5);
        pn.annA.text.setAttribute('y', textY);
        pn.annA.text.setAttribute('opacity', textOp);
      }
      pn.annB.g.setAttribute('opacity', s.gap[k] || 0);
    });
  }
  function setLine(l, x1, y1, x2, y2) {
    l.setAttribute('x1', x1.toFixed(2)); l.setAttribute('y1', y1.toFixed(2));
    l.setAttribute('x2', x2.toFixed(2)); l.setAttribute('y2', y2.toFixed(2));
  }
  function pathD(pts, X, Y) {
    if (pts.length < 2) return '';
    return pts.map((p, i) => (i ? 'L' : 'M') + X(p[0]).toFixed(2) + ',' + Y(p[1]).toFixed(2)).join('');
  }

  // ------------------------------------------------------------------ the story (seconds)
  const TL = { axes: [0, .5], stat: [.35, 2.0], sweep: [.5, 5.6], hold: .5, trans: 1.5, gapStag: .14, gapDur: .45 };
  TL.transAt = TL.sweep[0] + TL.sweep[1] + TL.hold;            // 6.6
  TL.gapAt = TL.transAt + TL.trans + .1;                        // 8.2
  TL.callBAt = TL.gapAt + 4 * TL.gapStag + .2;                  // 8.96
  TL.end = TL.callBAt + .6;                                     // about 9.6

  function storyState(t, S, P) {
    const sp = clamp01((t - TL.sweep[0]) / TL.sweep[1]);
    const c = t < TL.sweep[0] ? -1 : S.cmax * easeSine(sp);
    const q = clamp01((t - TL.transAt) / TL.trans);
    const fadeA = 1 - clamp01(q * 2.5);
    const flagged = P.filter(D => D.d.high_before_baselines_online);
    const cA = Math.max(...flagged.map(D => Math.max(D.d.first_baseline_online_min, D.d.live_end_min)), 0);
    return {
      c, q,
      cursorOp: t >= TL.sweep[0] && sp < 1 ? 1 : (sp >= 1 ? 1 - clamp01((t - TL.sweep[0] - TL.sweep[1]) / .3) : 0),
      clockOp: t >= TL.sweep[0] ? clamp01((t - TL.sweep[0]) / .3) * (1 - clamp01((t - TL.sweep[0] - TL.sweep[1]) / .4)) : 0,
      annA: P.map(() => fadeA),
      gap: P.map((_, k) => clamp01((t - TL.gapAt - k * TL.gapStag) / TL.gapDur)),
      callA: clamp01((c - cA - 2) / 8) * fadeA,
      callB: clamp01((t - TL.callBAt) / .5),
      axes: clamp01((t - TL.axes[0]) / TL.axes[1]),
      stat: easeOut(clamp01((t - TL.stat[0]) / TL.stat[1])),
    };
  }
  function viewState(q, P, S) {
    const fadeA = 1 - clamp01(q * 2.5), b = clamp01((q - .8) / .2);
    return { c: S.cmax + 1, q, cursorOp: 0, clockOp: 0, annA: P.map(() => fadeA), gap: P.map(() => b),
      callA: fadeA, callB: b, axes: 1, stat: 1 };
  }

  // ------------------------------------------------------------------ mounting
  const reduced = () => false; // plays even with the system Reduce Motion setting on (author's choice)

  function mount(container, opts) {
    const R = (opts && opts.data) || window.RESULTS;
    if (!R) throw new Error('Fig6Anim: window.RESULTS is missing (load assets/results.js first)');
    const P = prepare(R);
    const nHigh = P.filter(D => D.d.high_before_baselines_online).length;
    const gaps = P.map(D => D.d.gap_points);
    const gapText = `+${Math.floor(Math.min(...gaps))}–${Math.round(Math.max(...gaps))} points over the best baseline at the same online learning time`;

    const wrap = html('div', 'fig6anim', container);
    const head = html('div', 'f6-head', wrap);
    const stat = html('p', 'f6-stat', head);
    const statV = html('span', 'f6-stat-v', stat);
    const statL = html('span', 'f6-stat-l', stat);
    const tg = html('div', 'f6-toggles', head);
    tg.setAttribute('role', 'group'); tg.setAttribute('aria-label', 'Time axis');
    const bPow = html('button', 'f6-toggle', tg, 'From power-on'), bOn = html('button', 'f6-toggle', tg, 'Online minutes');
    bPow.type = bOn.type = 'button';
    const holder = html('div', 'f6-svg', wrap);
    const calls = html('div', 'f6-callouts', wrap);
    const callA = html('p', 'f6-call', calls, `${nHigh} of ${P.length} tasks reach high success before any baseline begins online learning`);
    const callB = html('p', 'f6-call', calls, gapText);
    const legend = html('div', 'f6-legend', wrap);
    const row1 = html('div', 'f6-leg-row', legend), row2 = html('div', 'f6-leg-row', legend);
    const sw = (row, color, alpha, label) => {
      const it = html('span', 'f6-leg-item', row);
      const s = html('i', 'f6-sw', it);
      s.style.background = alpha != null ? flatten(color, alpha) : color;
      html('span', null, it, label);
    };
    for (const l of R.legend) sw(row1, l.color, l.alpha, l.label);
    for (const k of ['collect', 'train', 'reward']) sw(row2, R.phases[k].color, null, R.phases[k].label);
    const foot = html('div', 'f6-foot', wrap);
    const replay = html('button', 'f6-replay', foot, 'replay');
    replay.type = 'button'; replay.setAttribute('aria-label', 'Replay animation');

    const st = { t: 0, mode: 'waiting', q: 0, raf: 0, S: null, L: null, width: 0, anim: null, target: 'power' };

    function setStat(p) {
      const r = v => Math.round(v * p);
      statV.textContent = `${r(STAT.a)}–${r(STAT.b)} min`;
      statL.textContent = ` from robot power-on to ${r(STAT.c)}–${r(STAT.d)}% success on seven tasks`;
    }
    function apply(s) {
      draw(st.S, st.L, s);
      holder.style.opacity = s.axes;
      callA.style.opacity = s.callA; callB.style.opacity = s.callB;
      callA.setAttribute('aria-hidden', s.callA < .5); callB.setAttribute('aria-hidden', s.callB < .5);
      setStat(s.stat);
      const online = s.q >= .5;
      bPow.setAttribute('aria-pressed', !online); bOn.setAttribute('aria-pressed', online);
    }
    function current() {
      return st.mode === 'view' ? viewState(st.q, P, st.S) : storyState(st.t, st.S, P);
    }
    function build() {
      const W = Math.round(holder.clientWidth || container.clientWidth || 800);
      st.width = W;
      holder.textContent = '';
      st.L = layout(W, P.length);
      wrap.classList.toggle('f6-narrow', st.L.narrow && W < 520);
      const svg = mk('svg', { xmlns: NS, width: W, height: st.L.H, viewBox: `0 0 ${W} ${st.L.H}`, role: 'img',
        'aria-label': 'Success against minutes from power-on and against online minutes on four tasks' }, holder);
      mk('defs', {}, svg);
      st.S = buildScene(svg, st.L, P, R);
      apply(current());
    }
    function done(on) { wrap.classList.toggle('f6-done', on && !reduced()); }
    function frame(now) {
      st.t = Math.min((now - st.start) / 1000, TL.end);
      apply(storyState(st.t, st.S, P));
      if (st.t >= TL.end) { st.raf = 0; toView(1, true); done(true); return; }
      st.raf = requestAnimationFrame(frame);
    }
    function play() {
      if (reduced()) return finish();
      cancelAnimationFrame(st.raf);
      st.mode = 'story'; st.t = 0; done(false);
      st.start = performance.now();
      st.raf = requestAnimationFrame(frame);
    }
    function seek(t) {
      cancelAnimationFrame(st.raf); st.raf = 0;
      st.t = Math.max(0, Math.min(t, TL.end));
      if (st.t >= TL.end) { toView(1, true); done(true); return; }
      st.mode = 'story'; done(false);
      apply(storyState(st.t, st.S, P));
    }
    function finish() { seek(Infinity); }
    // switch views after (or instead of) the story; q animates unless reduced motion or instant
    function toView(q1, instant) {
      cancelAnimationFrame(st.raf); st.raf = 0;
      const q0 = st.mode === 'story' ? storyState(st.t, st.S, P).q : st.q;
      st.mode = 'view'; done(true);
      if (instant || reduced() || Math.abs(q1 - q0) < 1e-3) { st.q = q1; apply(viewState(q1, P, st.S)); return; }
      const t0 = performance.now(), dur = 1300 * Math.abs(q1 - q0);
      const step = now => {
        const p = clamp01((now - t0) / dur);
        st.q = lerp(q0, q1, p);
        apply(viewState(st.q, P, st.S));
        if (p < 1) st.raf = requestAnimationFrame(step); else st.raf = 0;
      };
      st.raf = requestAnimationFrame(step);
    }
    bPow.addEventListener('click', () => { if (st.io) st.io.disconnect(); toView(0); });
    bOn.addEventListener('click', () => { if (st.io) st.io.disconnect(); toView(1); });
    replay.addEventListener('click', play);

    build();
    watchFont(build);
    if (reduced()) finish();
    else if ('IntersectionObserver' in window) {
      st.io = new IntersectionObserver(es => {
        if (es.some(e => e.isIntersecting) && st.mode === 'waiting') { st.io.disconnect(); play(); }
      }, { threshold: .35 });
      st.io.observe(holder);
    } else finish();
    if ('ResizeObserver' in window) {
      let pend = 0;
      new ResizeObserver(() => {
        cancelAnimationFrame(pend);
        pend = requestAnimationFrame(() => { if (Math.abs((holder.clientWidth || 0) - st.width) > 1) build(); });
      }).observe(holder);
    }
    return {
      play, seek, finish, element: wrap, duration: TL.end,
      view: (v, instant) => toView(v === 'online' ? 1 : 0, instant),
      stopObserving() { if (st.io) st.io.disconnect(); if (st.mode === 'waiting') st.mode = 'story'; },
    };
  }

  function watchFont(rebuild) {
    let pend = 0;
    const go = () => { cancelAnimationFrame(pend); pend = requestAnimationFrame(() => rebuild()); };
    document.addEventListener('fontchange', () => { go(); if (document.fonts) document.fonts.ready.then(go); });
    if (document.fonts) {
      if (document.fonts.addEventListener) document.fonts.addEventListener('loadingdone', go);
      document.fonts.ready.then(go);
    }
  }
  function flatten(hex, a) {   // an rgba() line color on white, for the legend swatch
    const n = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
    return 'rgb(' + n.map(v => Math.round(255 - a * (255 - v))).join(',') + ')';
  }

  window.Fig6Anim = { mount, duration: TL.end };
})();
