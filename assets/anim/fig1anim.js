/* Fig1Anim: what the x axis counts. One method, one task, against online samples and then wall-clock time,
 * with the method's machinery added one item at a time.
 *
 *   const ctl = Fig1Anim.mount(containerElement);
 *   ctl.play(); ctl.seek(seconds); ctl.finish(); ctl.view("samples" | "wallclock" [, instant]);
 *
 * The container may hold a `.mech` list of boxes (plain HTML, with citation links), one per piece of machinery:
 *   <span class="bubble" data-kind="offline|compute|rounds" data-i="0..7">label <span class="cite">..</span></span>
 * It is kept as live HTML and moved to the top of the figure; the box being applied gets class `on`, the ones
 * still to come `wait`, the applied ones `done`.
 *
 * Story: a success curve drawn against online samples rises quickly to a high plateau, so the method looks
 * efficient. The x axis label changes to wall-clock time from power-on (it slides and is briefly highlighted),
 * and nothing else moves yet. Then each piece of machinery is applied in turn. An offline item adds a bar before
 * online learning and pushes the curve right. A compute item slowly stretches the curve (dots at equal sample counts, in the item's color,
 * spread apart). Retraining rounds insert flat idle gaps. A red bracket from power-on to the plateau ends it.
 * A toggle flips views. Text uses the site font through CSS (var(--font)); labels are re-measured on
 * `fontchange` and font loads.
 */
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const C = { INK: '#1A1A1A', GRAY: '#6B6B6B', SPINE: '#333333', BASE: '#555555', RED: '#C94040' };
  // The eight items, in the order of the boxes. Offline ones add a bar (width as a fraction of the time axis;
  // colors from assets/results.js phases, plus a muted lavender for offline value data). Compute ones multiply the
  // time per sample. Rounds add a flat gap of width GAP after every ROUND of the samples axis.
  // step = seconds the story gives the item, dur = seconds its effect takes to apply. Compute items are slow so each
  // stretch can be seen, and each has its own color: its box swatch, and the dots on the curve while it applies.
  const ITEMS = [
    { kind: 'offline', w: .06, color: '#E6C77A', step: 1.35, dur: 1.1 },    // offline demonstrations (collect demonstrations)
    { kind: 'offline', w: .05, color: '#AECFBD', step: 1.35, dur: 1.1 },    // offline pretraining (train offline)
    { kind: 'offline', w: .045, color: '#C4B7D4', step: 1.35, dur: 1.1 },   // offline data for value learning
    { kind: 'offline', w: .045, color: '#8A96A3', step: 1.35, dur: 1.1 },   // reward classifiers (train reward classifier)
    { kind: 'compute', g: .16, color: '#5E9C98', step: 1.6, dur: 1.35 }, // many gradient updates per sample (muted teal)
    { kind: 'compute', g: .15, color: '#A8834F', step: 1.6, dur: 1.35 }, // ensembles of critics (ochre brown)
    { kind: 'compute', g: .12, color: '#B97F8E', step: 1.6, dur: 1.35 }, // joint imitation and RL objectives (dusty rose)
    { kind: 'rounds', color: '#555555', step: 1.7, dur: 1.5 },             // retraining rounds (drawn as idle steps in the curve)
  ];
  const ROUND = .08, GAP = .035, NGAP = 5;   // the first NGAP idle gaps (the ones on screen) open one at a time
  // success against online samples u (axis fraction), f(u) = P (1 - exp(-(u/tau)^k)); 95% of P at u = .33
  const CURVE = { P: 90, tau: .159, k: 1.5 };
  const PLATEAU_U = CURVE.tau * Math.pow(3, 1 / CURVE.k);
  const f = u => CURVE.P * (1 - Math.exp(-Math.pow(Math.max(u, 0) / CURVE.tau, CURVE.k)));
  const DOT_DU = .025;

  const clamp01 = p => Math.max(0, Math.min(1, p));
  const lerp = (a, b, p) => a + (b - a) * p;
  const easeIO = p => (p < .5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);
  const easeSine = p => (1 - Math.cos(Math.PI * p)) / 2;
  const easeOut = p => 1 - Math.pow(1 - p, 3);
  const lin = p => p;
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const mixColor = (a, b, p) => {
    const A = hex(a), B = hex(b);
    return 'rgb(' + A.map((v, i) => Math.round(lerp(v, B[i], p))).join(',') + ')';
  };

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
      'font-style': o.italic ? 'italic' : null, opacity: o.opacity, transform: o.transform,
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
  function setLine(l, x1, y1, x2, y2) {
    l.setAttribute('x1', x1.toFixed(2)); l.setAttribute('y1', y1.toFixed(2));
    l.setAttribute('x2', x2.toFixed(2)); l.setAttribute('y2', y2.toFixed(2));
  }

  // ------------------------------------------------------------------ the time map
  // m[i] in 0..1 is how far item i has been applied. Returns the offline bars and x(u) on the time axis.
  function timeMap(m) {
    const p = m.map((v, i) => (ITEMS[i].kind === 'compute' ? easeSine : ITEMS[i].kind === 'rounds' ? lin : easeIO)(clamp01(v)));
    let off = 0, kw = 1, pr = 0;
    const bars = [];
    ITEMS.forEach((it, i) => {
      if (it.kind === 'offline') { bars.push({ i, x0: off, x1: off + it.w * p[i] }); off += it.w * p[i]; }
      else if (it.kind === 'compute') kw *= 1 + it.g * p[i];
      else pr = p[i];
    });
    const G = [0];                                   // G[k] = idle time added by the first k rounds
    for (let k = 1; k <= 1 / ROUND + 1; k++) G.push(G[k - 1] + GAP * easeIO(clamp01(pr * NGAP - (Math.min(k, NGAP) - 1))));
    const lane = Math.max(...ITEMS.map((it, i) => (it.kind === 'offline' ? p[i] : 0)));
    const rounds = u => Math.floor(u / ROUND + 1e-9);
    return { bars, lane, off, kw, x: (u, k) => off + kw * u + G[Math.min(G.length - 1, k == null ? rounds(u) : k)] };
  }

  // ------------------------------------------------------------------ layout
  function layout(W) {
    const narrow = W < 520;
    const L = { W, narrow };
    L.fsA = narrow ? 12.5 : 14; L.fsX = narrow ? 13.5 : 15.5; L.fsK = narrow ? 11 : 12.5; L.fsN = narrow ? 12 : 13.5; L.lw = 2.3;
    L.left = narrow ? 36 : 48; L.right = narrow ? 8 : 14;
    L.pw = W - L.left - L.right;
    L.ph = Math.round(narrow ? Math.max(170, Math.min(220, L.pw * .6)) : Math.max(200, Math.min(290, L.pw * .38)));
    L.top = Math.round(L.fsN + 18);
    L.bot = L.top + L.ph;
    L.H = Math.ceil(L.bot + L.fsX + 22);
    L.lane = narrow ? 18 : 22;                        // px under the 0% line that hold the offline-stage bars
    L.bh = narrow ? 7 : 9;
    L.yloW = -103 * L.lane / (L.ph - L.lane);
    L.dotR = narrow ? 2.8 : 3.4;
    return L;
  }

  // ------------------------------------------------------------------ the SVG scene
  let clipN = 0;
  function buildScene(svg, L) {
    const x0 = L.left, x1 = L.left + L.pw;
    const line = (attrs, p) => mk('line', Object.assign({ stroke: C.SPINE, 'stroke-width': .9 }, attrs), p || svg);
    const id = 'f1clip' + (++clipN);
    const cp = mk('clipPath', { id }, mk('defs', {}, svg));
    mk('rect', { x: x0 + .5, y: L.top - 4, width: L.pw, height: L.ph + 4 }, cp);

    txt(svg, 0, 0, 'Success (%)', { size: L.fsA, anchor: 'middle', transform: `translate(${L.narrow ? 10 : 13},${L.top + L.ph / 2}) rotate(-90)` });
    const yt = [0, 100].map(v => ({ v, tick: line({}), lab: txt(svg, x0 - 6, 0, String(v), { size: L.fsK, anchor: 'end' }) }));
    line({ x1: x0, y1: L.top, x2: x0, y2: L.bot });
    line({ x1: x0, y1: L.bot, x2: x1, y2: L.bot });
    const cx = x0 + L.pw / 2, ty = L.bot + L.fsX + 9;
    const titleS = txt(svg, cx, ty, 'Online samples', { size: L.fsX, anchor: 'middle' });
    const titleW = txt(svg, cx, ty, 'Wall-clock time from power-on', { size: L.fsX, anchor: 'middle', opacity: 0 });
    const twW = titleW.getComputedTextLength();
    const under = line({ stroke: C.RED, 'stroke-width': 1.2, opacity: 0 });
    const title = { cx, ty, titleS, titleW, twW, under };

    const plot = mk('g', { 'clip-path': `url(#${id})` }, svg);
    const bars = {};
    ITEMS.forEach((it, i) => { if (it.kind === 'offline') bars[i] = mk('rect', { fill: it.color, height: L.bh, width: 0 }, plot); });
    const curve = mk('path', {
      fill: 'none', stroke: C.BASE, 'stroke-width': L.lw, 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
    }, plot);
    const dotsG = mk('g', { fill: ITEMS[4].color, opacity: 0 }, plot);
    const dots = [];
    for (let u = DOT_DU; u <= 1 + 1e-9; u += DOT_DU) dots.push({ u, el: mk('circle', { r: L.dotR, stroke: '#fff', 'stroke-width': 1.2 }, dotsG) });

    // annotation (wall-clock view): from power-on to where the curve plateaus
    const ann = { g: mk('g', { opacity: 0 }, svg) };
    ann.drop = line({ stroke: C.RED, 'stroke-width': 1, 'stroke-dasharray': '2 2.5' }, ann.g);
    ann.bar = line({ stroke: C.RED, 'stroke-width': 1.2 }, ann.g);
    ann.tickL = line({ stroke: C.RED, 'stroke-width': 1.2 }, ann.g); ann.tickR = line({ stroke: C.RED, 'stroke-width': 1.2 }, ann.g);
    ann.text = txt(ann.g, 0, 0, 'hours or even days', { size: L.fsN, color: C.RED, italic: true, anchor: 'middle' });
    ann.tw = ann.text.getComputedTextLength();
    return { x0, x1, yt, title, bars, curve, dotsG, dots, ann };
  }

  // ------------------------------------------------------------------ drawing a state
  // s = { c: samples drawn so far (axis fraction), lab: 0..1 axis label change, m: [8] machinery applied,
  //       ann: 0..1 bracket, hl: 0..1 highlight on the wall-clock label, dots: 0..1 }
  function draw(S, L, s) {
    const M = timeMap(s.m);
    const ylo = lerp(-3, L.yloW, M.lane);
    const X = u => S.x0 + u * L.pw, Y = v => L.top + (103 - v) / (103 - ylo) * L.ph;
    for (const t of S.yt) {
      const y = Y(t.v);
      setLine(t.tick, S.x0 - 3, y, S.x0, y);
      t.lab.setAttribute('y', (y + L.fsK * .34).toFixed(2));
    }
    // the axis label: the old one slides out to the left, the new one slides in from the right
    const e = easeIO(clamp01(s.lab));
    const T = S.title, slide = L.narrow ? 16 : 24, pa = clamp01(e * 2), pb = clamp01(e * 2 - 1);
    T.titleS.setAttribute('opacity', 1 - pa);
    T.titleS.setAttribute('transform', `translate(${(-slide * easeOut(pa)).toFixed(2)},0)`);
    T.titleW.setAttribute('opacity', pb);
    T.titleW.setAttribute('transform', `translate(${(slide * (1 - easeOut(pb))).toFixed(2)},0)`);
    const hl = clamp01(s.hl || 0) * pb;
    T.titleW.setAttribute('fill', mixColor(C.INK, C.RED, hl));
    const uw = T.twW / 2 * easeOut(clamp01(hl * 1.5)), uy = T.ty + 5;
    setLine(T.under, T.cx - uw, uy, T.cx + uw, uy);
    T.under.setAttribute('opacity', hl);

    // offline bars, one after another in a lane under the 0% line
    const yb = (Y(0) + L.bot) / 2 - L.bh / 2;
    for (const b of M.bars) {
      const r = S.bars[b.i], a = X(b.x0), w = Math.max(0, X(b.x1) - a - .6);
      r.setAttribute('x', a.toFixed(2)); r.setAttribute('width', w.toFixed(2));
      r.setAttribute('y', yb.toFixed(2)); r.setAttribute('opacity', w > 0 ? 1 : 0);
    }

    // the curve, one piece per retraining round; consecutive pieces join with a flat idle gap
    const cmax = Math.min(1, s.c), pts = [];
    if (s.c > 0) {
      const nr = Math.ceil(cmax / ROUND);
      outer: for (let k = 0; k < nr; k++) {
        const u0 = k * ROUND, u1 = Math.min(cmax, (k + 1) * ROUND), n = Math.max(2, Math.ceil((u1 - u0) / .004));
        for (let i = 0; i <= n; i++) {
          const u = lerp(u0, u1, i / n), x = M.x(u, k);
          pts.push((pts.length ? 'L' : 'M') + X(x).toFixed(2) + ',' + Y(f(u)).toFixed(2));
          if (x > 1.02) break outer;
        }
      }
    }
    S.curve.setAttribute('d', pts.length > 1 ? pts.join('') : '');

    // dots at equal sample counts along the curve: they spread apart as each sample takes longer
    S.dotsG.setAttribute('opacity', clamp01(s.dots || 0));
    if (s.dotColor) S.dotsG.setAttribute('fill', s.dotColor);
    if (s.dots > 0) for (const d of S.dots) {
      const x = M.x(d.u, Math.floor(d.u / ROUND - 1e-9));
      const on = d.u <= cmax && x <= 1;
      d.el.setAttribute('cx', X(Math.min(x, 1)).toFixed(2)); d.el.setAttribute('cy', Y(f(d.u)).toFixed(2));
      d.el.setAttribute('opacity', on ? 1 : 0);
    }

    // annotation, from power-on to the plateau as it now stands
    const A = S.ann, a = clamp01(s.ann);
    A.g.setAttribute('opacity', clamp01(a * 2.5));
    if (a > 0) {
      const xb = S.x0, xg = X(Math.min(1, M.x(PLATEAU_U)));
      const yA = L.top - 8, xe = lerp(xb, xg, easeOut(a));
      setLine(A.bar, xb, yA, xe, yA);
      setLine(A.tickL, xb, yA, xb, yA + 5);
      setLine(A.tickR, xe, yA, xe, yA + 5);
      setLine(A.drop, xg, yA + 5, xg, Y(f(PLATEAU_U)) - 4);
      A.drop.setAttribute('opacity', clamp01((a - .7) / .3));
      A.tickR.setAttribute('opacity', clamp01((a - .7) / .3));
      const half = A.tw / 2 + 2, mid = Math.max(S.x0 + half, Math.min(S.x1 - half, (xb + xg) / 2));
      A.text.setAttribute('x', mid.toFixed(2)); A.text.setAttribute('y', (yA - 6).toFixed(2));
      A.text.setAttribute('opacity', clamp01((a - .35) / .5));
    }
  }

  // ------------------------------------------------------------------ the story (seconds)
  const TL = { axes: [0, .4], draw: [.3, 1.2], hold: 1.1, lab: 1.8, annDur: 1.1 };
  TL.labAt = TL.draw[0] + TL.draw[1] + TL.hold;             // 2.6, the axis label changes
  TL.hlAt = TL.labAt + .8;                                  // 3.4, highlight as the new label slides in
  TL.hlOff = TL.labAt + TL.lab + .8;                        // 5.2
  TL.mechAt = TL.labAt + TL.lab + .6;                       // 5.0, the first piece of machinery, after a short hold
  TL.starts = ITEMS.reduce((a, it) => a.concat(a[a.length - 1] + it.step), [TL.mechAt]);
  TL.stepAt = i => TL.starts[i];
  TL.mechEnd = TL.stepAt(ITEMS.length);                     // 16.9
  const COMPUTE = ITEMS.map((it, i) => i).filter(i => ITEMS[i].kind === 'compute');
  TL.computeAt = TL.stepAt(COMPUTE[0]);                     // 10.4
  TL.roundsAt = TL.stepAt(ITEMS.findIndex(it => it.kind === 'rounds'));
  TL.annAt = TL.mechEnd + .1;                               // 17.0
  TL.end = TL.annAt + TL.annDur + .3;                       // 18.4

  function storyState(t) {
    const dp = clamp01((t - TL.draw[0]) / TL.draw[1]);
    let active = null;
    if (t >= TL.mechAt - .1 && t < TL.mechEnd) { active = 0; while (active < ITEMS.length - 1 && t >= TL.stepAt(active + 1)) active++; }
    // dots take the color of the compute item being applied, blending in as each one starts
    let dotColor = ITEMS[COMPUTE[0]].color;
    for (let j = 1; j < COMPUTE.length; j++) {
      const p = clamp01((t - TL.stepAt(COMPUTE[j])) / .3);
      if (p > 0) dotColor = mixColor(ITEMS[COMPUTE[j - 1]].color, ITEMS[COMPUTE[j]].color, p);
    }
    return {
      c: dp >= 1 ? Infinity : easeSine(dp),
      lab: clamp01((t - TL.labAt) / TL.lab),
      m: ITEMS.map((it, i) => clamp01((t - TL.stepAt(i)) / it.dur)),
      ann: clamp01((t - TL.annAt) / TL.annDur),
      axes: clamp01((t - TL.axes[0]) / TL.axes[1]),
      hl: easeIO(clamp01((t - TL.hlAt) / .4)) * (1 - easeIO(clamp01((t - TL.hlOff) / .7))),
      dots: clamp01((t - TL.computeAt + .2) / .3) * (1 - clamp01((t - TL.roundsAt) / .4)),
      dotColor,
      boxes: active == null ? null : ITEMS.map((_, i) => (i < active ? 'done' : i === active ? 'on' : 'wait')),
    };
  }
  // after the story the toggle flips the label first, then applies (or removes) all the machinery at once;
  // flipping to the wall-clock view flashes its label once on the way
  const viewState = (q, dir) => {
    const lab = clamp01(q / .45), mq = clamp01((q - .35) / .55);
    return { c: Infinity, lab, m: ITEMS.map(() => mq), ann: clamp01((q - .88) / .12), axes: 1,
      hl: dir > 0 ? Math.sin(Math.PI * clamp01((lab - .5) / .5)) * (1 - mq) : 0, dots: 0, boxes: null };
  };

  // ------------------------------------------------------------------ mounting
  const reduced = () => false; // plays even with the system Reduce Motion setting on (author's choice)

  function mount(container) {
    const mech = container.querySelector('.mech');
    const wrap = html('div', 'fig1anim', container);
    let boxes = [];
    if (mech) {
      wrap.appendChild(mech);                                   // moved, not copied: the citation links stay live
      boxes = ITEMS.map((_, i) => mech.querySelector(`[data-i="${i}"]`));
      boxes.forEach((b, i) => { if (b && ITEMS[i].color) b.style.setProperty('--f1-sw', ITEMS[i].color); });
    }
    const head = html('div', 'f1-head', wrap);
    const tg = html('div', 'f1-toggles', head);
    tg.setAttribute('role', 'group'); tg.setAttribute('aria-label', 'Horizontal axis');
    const bS = html('button', 'f1-toggle', tg, 'Online samples'), bW = html('button', 'f1-toggle', tg, 'Wall-clock time');
    bS.type = bW.type = 'button';
    const holder = html('div', 'f1-svg', wrap);
    const foot = html('div', 'f1-foot', wrap);
    const replay = html('button', 'f1-replay', foot, 'replay');
    replay.type = 'button'; replay.setAttribute('aria-label', 'Replay animation');

    const st = { t: 0, mode: 'waiting', q: 0, raf: 0, S: null, L: null, width: 0, boxKey: '' };

    function setBoxes(cls) {
      const key = cls ? cls.join() : '';
      if (key === st.boxKey) return;
      st.boxKey = key;
      boxes.forEach((b, i) => {
        if (!b) return;
        for (const c of ['on', 'wait', 'done']) b.classList.toggle(c, !!cls && cls[i] === c);
      });
      if (mech) mech.classList.toggle('f1-active', !!cls);
    }
    function apply(s) {
      draw(st.S, st.L, s);
      holder.style.opacity = s.axes;
      setBoxes(s.boxes);
      const wall = s.lab >= .5;
      bS.setAttribute('aria-pressed', !wall); bW.setAttribute('aria-pressed', wall);
    }
    const current = () => (st.mode === 'view' ? viewState(st.q, 0) : storyState(st.t));
    function build() {
      const W = Math.round(holder.clientWidth || container.clientWidth || 760);
      st.width = W;
      holder.textContent = '';
      st.L = layout(W);
      wrap.classList.toggle('f1-narrow', st.L.narrow);
      const svg = mk('svg', { xmlns: NS, width: W, height: st.L.H, viewBox: `0 0 ${W} ${st.L.H}`, role: 'img',
        'aria-label': 'Success of a sample-efficient method. Against online samples it rises quickly to a high plateau. '
          + 'Against wall-clock time from power-on, offline demonstrations, pretraining, offline value data and a reward '
          + 'classifier come first, extra compute per sample stretches the curve, and retraining rounds add idle gaps, '
          + 'so the same plateau takes hours or even days.' }, holder);
      st.S = buildScene(svg, st.L);
      apply(current());
    }
    function done(on) { wrap.classList.toggle('f1-done', on && !reduced()); }
    function frame(now) {
      st.t = Math.min((now - st.start) / 1000, TL.end);
      apply(storyState(st.t));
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
      apply(storyState(st.t));
    }
    function finish() { seek(Infinity); }
    function toView(q1, instant) {
      cancelAnimationFrame(st.raf); st.raf = 0;
      // from mid-story, start the flip from the closest view
      const q0 = st.mode === 'view' ? st.q : (storyState(st.t).lab >= .5 ? 1 : 0);
      st.mode = 'view'; done(true);
      if (instant || reduced() || Math.abs(q1 - q0) < 1e-3) { st.q = q1; apply(viewState(q1, 0)); return; }
      const t0 = performance.now(), dur = 2000 * Math.abs(q1 - q0);
      const step = now => {
        const p = clamp01((now - t0) / dur);
        st.q = lerp(q0, q1, p);
        apply(viewState(st.q, q1 - q0));
        if (p < 1) st.raf = requestAnimationFrame(step); else st.raf = 0;
      };
      st.raf = requestAnimationFrame(step);
    }
    bS.addEventListener('click', () => { if (st.io) st.io.disconnect(); toView(0); });
    bW.addEventListener('click', () => { if (st.io) st.io.disconnect(); toView(1); });
    replay.addEventListener('click', play);

    build();
    watchFont(build);
    if (reduced()) finish();
    else if ('IntersectionObserver' in window) {
      st.io = new IntersectionObserver(es => {
        if (es.some(e => e.isIntersecting) && st.mode === 'waiting') { st.io.disconnect(); play(); }
      }, { threshold: st.L.narrow ? .85 : .35 });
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
      view: (v, instant) => toView(v === 'samples' ? 0 : 1, instant),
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

  window.Fig1Anim = { mount, duration: TL.end };
})();
