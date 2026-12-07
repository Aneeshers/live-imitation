(function renderPaperSite() {
  const data = window.PAPER_SITE;
  if (!data) throw new Error("PAPER_SITE is not defined.");

  const $ = (id) => document.getElementById(id);
  const root = document.documentElement;
  const STAGE_NAME = { demo: "Demonstrations", intervention: "Interventions", autonomous: "Autonomous" };
  const reduceMotion = false; // the intro and reveals play even with the system Reduce Motion setting on (author's choice)
  const params = new URLSearchParams(location.search);
  const store = {
    get: (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } },
    set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) {} },
  };

  function updateMetadata() {
    document.title = data.meta.title;
    const set = (sel, v) => {
      const el = document.querySelector(sel);
      if (el) el.setAttribute("content", v);
    };
    set('meta[name="description"]', data.meta.description);
    set('meta[property="og:title"]', data.meta.title);
    set('meta[property="og:description"]', data.meta.description);
    set('meta[property="og:image"]', data.meta.ogImage);
    set('meta[name="twitter:image"]', data.meta.ogImage);
  }

  const escapeHTML = (t) =>
    t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");

  // Phones get the 1080p copy of each graded clip (tools/grade.py small); larger screens get 4K. The reels have one size.
  const SMALL_SCREEN = window.matchMedia && window.matchMedia("(max-width: 820px)").matches;
  const sized = (src) => (SMALL_SCREEN && /^assets\/video\/(?!reel_)[\w-]+\.mp4$/.test(src) ? src.replace(/\.mp4$/, "_1080.mp4") : src);

  function mediaTag(src, alt, opts = {}) {
    if (/\.(mp4|webm|mov)$/i.test(src)) {
      src = sized(src);
      const poster = opts.poster ? ` poster="${opts.poster}"` : "";
      const auto = opts.manual ? "" : opts.lazy ? ' data-lazy="1"' : " autoplay";
      const loop = opts.noloop ? "" : " loop";
      return `<video src="${src}"${poster}${auto}${loop} muted playsinline preload="${opts.lazy ? "none" : "auto"}" aria-label="${alt || ""}"></video>`;
    }
    return `<img src="${src}" alt="${alt || ""}" loading="lazy" />`;
  }

  // ---------- font picker ----------

  function setupFonts() {
    const fonts = data.fonts || [];
    const bar = $("fontbar");
    if (!fonts.length || !bar) return;
    bar.innerHTML = `<span class="fontbar-label">For feedback, which font looks best?</span>${fonts
      .map((f, i) => `<button type="button" data-i="${i}" style="font-family:${f.stack.replace(/"/g, "&quot;")}">${f.name}</button>`)
      .join("")}`;
    function apply(i) {
      const f = fonts[i] || fonts[0];
      root.style.setProperty("--font", f.stack);
      bar.querySelectorAll("button").forEach((b) => b.classList.toggle("on", Number(b.dataset.i) === i));
      store.set("li-font", f.name);
      document.dispatchEvent(new CustomEvent("fontchange", { detail: f }));
    }
    bar.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (b) apply(Number(b.dataset.i));
    });
    let i = fonts.findIndex((f) => f.name === store.get("li-font"));
    if (i < 0) i = 0;
    apply(i);
  }

  // ---------- citations ----------

  const order = [];
  function citeHTML(html) {
    return html.replace(/\{\{([^}]+)\}\}/g, (_, keys) => {
      const links = keys
        .split(",")
        .map((k) => k.trim())
        .filter((k) => data.refs[k])
        .map((k) => {
          if (!order.includes(k)) order.push(k);
          const r = data.refs[k];
          return `<a class="cite-n" href="https://arxiv.org/abs/${r.arxiv}" target="_blank" rel="noopener" title="${escapeHTML(r.t)}">${order.indexOf(k) + 1}</a>`;
        });
      return links.length ? `<span class="cite">[${links.join(", ")}]</span>` : "";
    });
  }

  function referencesHTML() {
    return `<ol class="refs">${order
      .map((k, i) => {
        const r = data.refs[k];
        return `<li id="ref-${i + 1}"><span class="ref-n">[${i + 1}]</span><span>${r.a}. <a href="https://arxiv.org/abs/${r.arxiv}" target="_blank" rel="noopener">${r.t}</a>. <em>${r.v}</em>.</span></li>`;
      })
      .join("")}</ol>`;
  }

  // ---------- header + intro ----------

  function renderHero() {
    const p = data.paper;
    const it = data.intro;
    $("hero").innerHTML = `
      <div class="hero-copy">
        <h1><span class="title-lead">${p.titleLead}</span> ${p.titleRest}</h1>
        <p class="authors-line">${p.authors.map((a) => (a.href ? `<a href="${a.href}">${a.name}</a>` : a.name)).join(", ")}</p>
        <p class="affil-line">${p.affiliations
          .map((a) => {
            const inner = a.wordmark ? `<img class="wordmark" src="${a.logo}" alt="${a.name}" />` : `<img src="${a.logo}" alt="" />${a.name}`;
            return a.href ? `<a class="affil" href="${a.href}" target="_blank" rel="noopener">${inner}</a>` : `<span class="affil">${inner}</span>`;
          })
          .join("")}</p>
        <div class="hero-links">
          ${p.links
            .map((l) => `<a class="paper-link" href="${l.href}"><img class="paper-link-icon" src="${l.icon}" alt="" aria-hidden="true" /><span>${l.label}</span></a>`)
            .join("")}
        </div>
      </div>
      <div class="intro">
        <p class="question">${it.question}</p>
        <div class="stage" data-phase="0">
          <figure class="st-power">
            ${mediaTag(it.power.src, it.power.label, { poster: it.power.poster, manual: true, noloop: true })}
            <figcaption>${it.power.label}</figcaption>
          </figure>
          <div class="st-vline" aria-hidden="true">
            <div class="st-vline-clip"><svg viewBox="0 0 10 100" preserveAspectRatio="none"><line class="dash" x1="5" y1="0" x2="5" y2="96" /><path class="tip" d="M1.5 91 L5 100 L8.5 91" /></svg></div>
            <span class="st-vline-text"><span class="st-min"><span class="st-min-n">0</span> min</span><span class="st-line-label">${it.line.label}</span></span>
          </div>
          <div class="st-line" aria-hidden="true">
            <span class="st-min"><span class="st-min-n">0</span> min</span>
            <div class="st-line-clip">
              <svg viewBox="0 0 100 10" preserveAspectRatio="none"><line class="dash" x1="0" y1="5" x2="97" y2="5" /><path class="tip" d="M94 1.5 L100 5 L94 8.5" /></svg>
            </div>
            <span class="st-line-label">${it.line.label}</span>
          </div>
          <figure class="st-result">
            ${mediaTag(it.result.src, it.result.label, { poster: it.result.poster, manual: true, noloop: true })}
            <figcaption>${it.result.label}</figcaption>
          </figure>
          <button type="button" class="st-sound" aria-pressed="false"></button>
          <button type="button" class="st-replay" aria-label="Replay">&#8635; replay</button>
        </div>
      </div>
    `;
  }

  function setupIntro() {
    const stage = document.querySelector(".stage");
    if (!stage) return;
    const power = stage.querySelector(".st-power video");
    const result = stage.querySelector(".st-result video");
    const nums = stage.querySelectorAll(".st-min-n");
    const num = { set textContent(v) { nums.forEach((n) => (n.textContent = v)); } };
    const target = data.intro.line.minutes;
    let timers = [];
    const later = (fn, ms) => timers.push(setTimeout(fn, ms));
    const phase = (k) => (stage.dataset.phase = String(k));

    function countUp(ms) {
      let t0 = null;
      const step = (now) => {
        if (t0 === null) t0 = now;
        const f = Math.min(1, Math.max(0, (now - t0) / ms));
        num.textContent = String(Math.round(target * (1 - Math.pow(1 - f, 2))));
        if (f < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }

    function afterPower() {
      if (stage.dataset.phase !== "0") return;
      if (data.intro.power.end) power.poster = data.intro.power.end;
      phase(1);
      later(() => {
        phase(2);
        countUp(1600);
      }, 1000);
      later(() => {
        phase(3);
        result.currentTime = 0;
        result.play().catch(() => {});
        playAudio(resultAudio);
      }, 2800);
    }

    const forced = params.get("phase");
    if (forced !== null) {
      stage.classList.add("no-anim");
      root.classList.add("static");
      phase(Number(forced));
      num.textContent = Number(forced) >= 2 ? String(target) : "0";
      return;
    }

    function start() {
      timers.forEach(clearTimeout);
      timers = [];
      num.textContent = "0";
      result.pause();
      result.currentTime = 0;
      [powerAudio, resultAudio].forEach((a) => a.pause());
      if (reduceMotion) {
        phase(4);
        return;
      }
      phase(0);
      power.currentTime = 0;
      const go = () => later(afterPower, (power.duration || 4.4) * 1000 + 400);
      power.play().then(go, () => later(afterPower, 600));
      playAudio(powerAudio);
    }

    // Sound lives in separate audio files so the videos themselves (and any downloaded copy) are silent.
    // Sound starts off. The visitor turns it on with the button, which replays the intro with sound.
    let sound = false;
    const powerAudio = new Audio(data.intro.power.audio);
    const resultAudio = new Audio(data.intro.result.audio);
    [powerAudio, resultAudio].forEach((a) => (a.preload = "auto"));
    function playAudio(a) {
      if (!sound) return;
      a.wanted = true;
      a.currentTime = 0;
      a.play().catch(() => setSound(false));
    }
    // Safari lets a media element play with sound only if play() was first called during a click. The match
    // sound starts seconds after the click, so it is started and paused inside the click to unlock it
    // (the power-on sound already plays inside the click).
    function unlockAudio() {
      const a = resultAudio;
      a.wanted = false;
      const p = a.play();
      if (p) p.then(() => { if (!a.wanted) { a.pause(); a.currentTime = 0; } }, () => {});
    }
    const soundBtn = stage.querySelector(".st-sound");
    const SPEAKER = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2 6h3l4-3v10L5 10H2z" fill="currentColor"/>';
    function setSound(on) {
      sound = on;
      if (!on) [powerAudio, resultAudio].forEach((a) => a.pause());
      soundBtn.setAttribute("aria-pressed", String(on));
      soundBtn.innerHTML = on
        ? `${SPEAKER}<path d="M11 5.5a3.5 3.5 0 0 1 0 5M12.5 3.5a6 6 0 0 1 0 9" fill="none" stroke="currentColor" stroke-width="1.3"/></svg>Sound on`
        : `${SPEAKER}<path d="M11 6l4 4M15 6l-4 4" stroke="currentColor" stroke-width="1.3"/></svg>Play with sound`;
    }
    setSound(false);
    soundBtn.addEventListener("click", () => {
      if (sound) return setSound(false);
      setSound(true);
      start();
      unlockAudio();
    });
    power.addEventListener("ended", afterPower);
    result.addEventListener("ended", () => phase(4));
    stage.querySelector(".st-replay").addEventListener("click", () => { start(); if (sound) unlockAudio(); });
    document.addEventListener("visibilitychange", () => document.hidden && [powerAudio, resultAudio].forEach((a) => a.pause()));
    start();
  }

  // ---------- blocks ----------

  function renderReel(block) {
    return `
      <figure class="block reel reveal" data-reel="${block.reel}">
        ${block.headline ? `<div class="reel-headline">${block.headline}</div>` : ""}
        <div class="reel-video">
          ${mediaTag(block.src, block.headline, { poster: block.poster, lazy: true })}
          <span class="reel-badge"></span>
        </div>
        <div class="reel-track" role="slider" aria-label="Session timeline" tabindex="0">
          <canvas class="reel-control"></canvas>
          <div class="reel-future"></div>
          <div class="reel-playhead"></div>
        </div>
        <div class="reel-meta"><span class="reel-chapters"></span></div>
        <figcaption>${block.caption}</figcaption>
      </figure>`;
  }

  function renderTable(b) {
    const isBest = (r, c) => b.best.some(([rr, cc]) => rr === r && cc === c);
    let col = 0;
    const groupStarts = b.groups.map(([, span]) => {
      const s = col;
      col += span;
      return s;
    });
    const sep = (c) => (groupStarts.includes(c) && c > 0 ? ' class="gsep"' : "");
    return `
      <figure class="block table-block reveal">
        <div class="table-scroll">
          <table>
            <thead>
              <tr><th></th>${b.groups.map(([g, span], i) => `<th colspan="${span}"${i ? ' class="gsep"' : ""}>${g}</th>`).join("")}</tr>
              <tr><th class="lvl-head">Online steps to reach</th>${b.levels.map((l, c) => `<th${sep(c)}>${l}</th>`).join("")}</tr>
            </thead>
            <tbody>
              ${b.rows
                .map(
                  ([name, vals], r) =>
                    `<tr${r === 0 ? ' class="ours"' : ""}><th>${name}</th>${vals
                      .map((v, c) => {
                        const cls = [isBest(r, c) ? "best" : "", groupStarts.includes(c) && c > 0 ? "gsep" : ""].filter(Boolean).join(" ");
                        return `<td${cls ? ` class="${cls}"` : ""}>${v}</td>`;
                      })
                      .join("")}</tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
        <figcaption>${b.caption} <span class="table-note">${b.note}</span></figcaption>
      </figure>`;
  }

  function renderBlock(block) {
    switch (block.type) {
      case "prose":
        return `<div class="block prose-block reveal">${block.paragraphs.map((p) => `<p>${p}</p>`).join("")}</div>`;
      case "headline":
        return `<p class="block headline reveal${block.small ? " small" : ""}">${block.html}</p>`;
      case "bubbles": {
        return `
          <div class="block bubbles-block">
            <p class="bubbles-lead reveal">${block.lead}</p>
            <div class="bubbles boxed">${block.items
              .map(([t, c], i) => `<span class="bubble reveal" style="--d:${150 + i * 140}ms">${t}${c ? ` {{${c}}}` : ""}</span>`)
              .join("")}</div>
            ${block.after ? `<p class="bubbles-after reveal" style="--d:${300 + block.items.length * 140}ms">${block.after}</p>` : ""}
          </div>`;
      }
      case "recipe":
        return `<div class="block recipe recipe-rail">${block.items
          .map(([h, t], i) => `<div class="recipe-item reveal" style="--d:${i * 160}ms"><b class="recipe-h">${h}</b> <span class="recipe-t">${t}</span></div>`)
          .join("")}</div>`;
      case "step":
        return `<p class="block step reveal"><span class="hl"><span class="step-n">${block.n})</span> ${block.html}</span></p>`;
      case "anim":
        return `<div class="block anim-block" data-anim="${block.name}"></div>`;
      case "axisAnim":
        // the machinery boxes are plain HTML (so their citations link to arXiv); Fig1Anim highlights them as it adds each cost
        return `
          <div class="block axis-anim-block">
            ${block.lead ? `<p class="bubbles-lead reveal">${block.lead}</p>` : ""}
            <div class="axis-anim">
              <div class="bubbles boxed mech">${(block.items || [])
                .map(([t, c, k], i) => `<span class="bubble" data-kind="${k}" data-i="${i}">${t}${c ? ` {{${c}}}` : ""}</span>`)
                .join("")}</div>
            </div>
            ${block.after ? `<p class="bubbles-after reveal">${block.after}</p>` : ""}
          </div>`;
      case "resultsAnim":
        return `<div class="block results-anim" data-fallback="${block.fallback}"></div>`;
      case "code":
        return `<pre class="block code-block"><code>${escapeHTML(block.code)}</code></pre>`;
      case "figure":
        return `
          <figure class="block figure-block reveal"${block.maxWidth ? ` style="width:100%;max-width:${block.maxWidth};margin-left:auto;margin-right:auto"` : ""}>
            <div class="fig-scroll">${mediaTag(block.src, block.alt)}</div>
            <figcaption>${block.caption}</figcaption>
          </figure>`;
      case "split":
        return `
          <div class="block split reveal">
            <div class="split-media">${mediaTag(block.media.src, "", { poster: block.media.poster, lazy: true })}<span class="task-speed">${block.media.speed || "1&times;"}</span></div>
            <div class="split-text prose-block">${block.html}</div>
          </div>`;
      case "table":
        return renderTable(block);
      case "reelLegend":
        return `
          <div class="block reel-legend reveal">
            <span><i class="sw sw-human"></i>Operator controls the arms</span>
            <span><i class="sw sw-autonomous"></i>Policy controls the arms</span>
          </div>`;
      case "reel":
        return renderReel(block);
      case "related":
        return `<div class="block related reveal">${block.items.map((r) => `<a class="paper-link" href="${r.href}" target="_blank" rel="noopener">${r.name}</a>`).join("")}</div>`;
      case "references":
        return `<div class="block refs-block"><!--REFS--></div>`;
      case "taskGrid":
        return `
          <div class="block task-grid">
            ${block.items
              .map(
                (t, i) => `
                <figure class="task reveal" style="--d:${(i % 3) * 120}ms">
                  <div class="task-media">
                    ${t.src ? mediaTag(t.src, t.name, { poster: t.src.replace(/\.mp4$/, ".jpg"), lazy: true }) : `<div class="task-placeholder">video coming soon</div>`}
                    ${t.src ? `<span class="task-speed">${t.speed || "1&times;"}</span>` : ""}
                  </div>
                  <figcaption>
                    <span class="task-name">${t.name}</span>
                    <span class="task-result">${t.result}${t.note ? ` <em>${t.note}</em>` : ""}</span>
                  </figcaption>
                </figure>`
              )
              .join("")}
          </div>`;
      default:
        return "";
    }
  }

  const LOCAL = /^(127\.0\.0\.1|localhost)$/.test(location.hostname);

  function renderSections() {
    const html = data.sections
      .filter((s) => !s.localOnly || LOCAL)
      .map(
        (s) => `
          <section class="paper-section" id="${s.id}">
            ${s.title ? `<div class="section-heading reveal"><h2>${s.title}</h2></div>` : ""}
            <div class="section-body">${s.blocks.map(renderBlock).join("")}</div>
          </section>`
      )
      .join("");
    $("sections").innerHTML = citeHTML(html).replace("<!--REFS-->", referencesHTML());
  }

  function renderFooter() {
    const f = data.footer;
    $("footer").innerHTML = `
      <div class="footer-logos">${f.logos.map((l) => (l.href ? `<a href="${l.href}" target="_blank" rel="noopener"><img src="${l.src}" alt="${l.alt}" /></a>` : `<img src="${l.src}" alt="${l.alt}" />`)).join("")}</div>
      <nav class="footer-links">${f.links.map((l) => `<a href="${l.href}">${l.label}</a>`).join("")}</nav>`;
  }

  // ---------- reels ----------

  function reelModel(key) {
    const r = (window.REELS || {})[key];
    if (!r) return null;
    const n = r.control.length;
    const control = r.control.split("").map((c) => ({ h: "human", p: "policy", r: "reset" })[c]);
    let stage;
    if (r.clips) {
      stage = new Array(n);
      r.clips.forEach((c) => {
        for (let i = c.start; i < c.end; i += 1) stage[i] = c.stage;
      });
    } else {
      stage = r.stage.split("").map((c) => ({ d: "demo", i: "intervention", a: "autonomous", r: "reset" })[c]);
    }
    for (let i = 1; i < n; i += 1) if (!stage[i] || stage[i] === "reset") stage[i] = stage[i - 1];
    return { fps: r.fps, n, control, stage };
  }

  const runs = (arr) => {
    const out = [];
    arr.forEach((v, i) => {
      if (!out.length || out[out.length - 1].v !== v) out.push({ v, a: i, b: i + 1 });
      else out[out.length - 1].b = i + 1;
    });
    return out;
  };

  function setupReel(fig) {
    const m = reelModel(fig.dataset.reel);
    if (!m) return;
    const q = (s) => fig.querySelector(s);
    const video = q("video"), track = q(".reel-track"), canvas = q(".reel-control");
    const future = q(".reel-future"), head = q(".reel-playhead"), badge = q(".reel-badge"), chapters = q(".reel-chapters");
    const dur = m.n / m.fps;
    const pct = (i) => `${(100 * i) / m.n}%`;

    chapters.innerHTML = ["demo", "intervention", "autonomous"]
      .map((s) => ({ s, i: m.stage.indexOf(s) }))
      .filter((c) => c.i >= 0)
      .map((c) => `<button type="button" class="chip chip-${c.s}" data-i="${c.i}">${STAGE_NAME[c.s]}</button>`)
      .join("");
    chapters.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      video.currentTime = Number(b.dataset.i) / m.fps + 0.01;
      video.play().catch(() => {});
    });

    const css = getComputedStyle(root);
    const COLOR = { human: css.getPropertyValue("--human").trim(), policy: css.getPropertyValue("--policy").trim(), reset: css.getPropertyValue("--reset").trim() };
    function drawControl() {
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round(track.clientWidth * dpr));
      canvas.height = Math.round(14 * dpr);
      const ctx = canvas.getContext("2d");
      runs(m.control).forEach((s) => {
        ctx.fillStyle = COLOR[s.v];
        const x0 = (s.a / m.n) * canvas.width, x1 = (s.b / m.n) * canvas.width;
        ctx.fillRect(Math.floor(x0), 0, Math.max(1, Math.ceil(x1 - x0)), canvas.height);
      });
    }
    drawControl();
    window.addEventListener("resize", drawControl);

    let last = -1;
    function update() {
      const t = video.currentTime || 0;
      const i = Math.min(m.n - 1, Math.max(0, Math.floor(t * m.fps)));
      const f = Math.min(1, t / dur);
      head.style.left = `${f * 100}%`;
      future.style.left = `${f * 100}%`;
      if (i !== last) {
        last = i;
        const who = m.control[i] === "reset" ? "" : m.control[i];
        badge.textContent = who;
        badge.className = `reel-badge badge-${who}`;
        chapters.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.classList.contains(`chip-${m.stage[i]}`)));
      }
      if (!video.paused) requestAnimationFrame(update);
    }
    ["play", "seeked", "loadedmetadata"].forEach((ev) => video.addEventListener(ev, () => requestAnimationFrame(update)));
    update();

    function seek(x) {
      const r = track.getBoundingClientRect();
      video.currentTime = Math.min(1, Math.max(0, (x - r.left) / r.width)) * (video.duration || dur);
      update();
    }
    let drag = false;
    track.addEventListener("pointerdown", (e) => {
      drag = true;
      track.setPointerCapture(e.pointerId);
      seek(e.clientX);
    });
    track.addEventListener("pointermove", (e) => drag && seek(e.clientX));
    track.addEventListener("pointerup", () => {
      drag = false;
      video.play().catch(() => {});
    });
    track.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") video.currentTime = Math.min(dur, video.currentTime + 2);
      if (e.key === "ArrowLeft") video.currentTime = Math.max(0, video.currentTime - 2);
      if (e.key === " ") {
        e.preventDefault();
        video.paused ? video.play() : video.pause();
      }
    });
    video.addEventListener("click", () => (video.paused ? video.play() : video.pause()));
  }

  // ---------- scroll behaviour ----------

  function setupObservers() {
    const vids = document.querySelectorAll("video[data-lazy]");
    const reveals = document.querySelectorAll(".reveal");
    if (!("IntersectionObserver" in window) || reduceMotion) {
      reveals.forEach((el) => el.classList.add("visible"));
    } else {
      const ro = new IntersectionObserver(
        (entries) => entries.forEach((e) => e.isIntersecting && (e.target.classList.add("visible"), ro.unobserve(e.target))),
        { threshold: 0.2, rootMargin: "0px 0px -6% 0px" }
      );
      reveals.forEach((el) => ro.observe(el));
    }
    if (!("IntersectionObserver" in window)) {
      vids.forEach((v) => v.play().catch(() => {}));
      return;
    }
    const vo = new IntersectionObserver(
      (entries) =>
        entries.forEach((e) => {
          const v = e.target;
          if (e.isIntersecting) {
            if (v.preload === "none") v.preload = "auto";
            v.play().catch(() => {});
          } else v.pause();
        }),
      { threshold: 0.25 }
    );
    vids.forEach((v) => vo.observe(v));
  }

  function mountAnims() {
    const isStatic = root.classList.contains("static");
    document.querySelectorAll("[data-anim]").forEach((el) => {
      if (window.Fig2Anim && window.Fig2Anim.mount) {
        const ctl = window.Fig2Anim.mount(el, el.dataset.anim);
        el.anim = ctl; // tools/render_readme_gifs.mjs steps through it frame by frame
        if (ctl && isStatic) ctl.finish();
      } else el.innerHTML = `<p class="anim-missing">animation: ${el.dataset.anim}</p>`;
    });
    document.querySelectorAll(".axis-anim").forEach((el) => {
      if (window.Fig1Anim && window.Fig1Anim.mount) {
        const ctl = window.Fig1Anim.mount(el);
        el.anim = ctl; // tools/render_readme_gifs.mjs steps through it frame by frame
        if (ctl && isStatic && ctl.finish) ctl.finish();
      }
    });
    document.querySelectorAll(".results-anim").forEach((el) => {
      if (window.Fig6Anim && window.Fig6Anim.mount) {
        const ctl = window.Fig6Anim.mount(el);
        el.anim = ctl; // tools/render_readme_gifs.mjs steps through it frame by frame
        if (ctl && isStatic && ctl.finish) ctl.finish();
      } else el.innerHTML = `<figure class="figure-block"><img src="${el.dataset.fallback}" alt="Success against wall-clock time on four tasks" /></figure>`;
    });
  }

  updateMetadata();
  setupFonts();
  renderHero();
  renderSections();
  renderFooter();
  setupIntro();
  document.querySelectorAll(".reel").forEach(setupReel);
  mountAnims();
  setupObservers();
})();
