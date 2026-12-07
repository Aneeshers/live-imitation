// Renders GIFs for the code repo's README from the site itself, so they look the same as on the website.
//   python3 -m http.server 8000 --bind 127.0.0.1   (from the site folder, in another shell)
//   node tools/render_readme_gifs.mjs OUT_DIR [name ...]
// Reels need a server with range requests to seek the video (python's http.server has none), so for them set
// BASE=https://aneeshers.github.io/live-imitation to render from the deployed site.
// Animations (anim_wallclock, anim_results) are stepped with their seek(t) controller (script.js stores it as el.anim).
// The fig2 step animations (anim_online, anim_deploy, anim_collapse) render the same way. MP4=1 also writes an
// H.264 .mp4 next to each GIF (for posting on social media, where MP4 looks better than GIF).
// Reels (reel_bow_arrow, reel_match_striking) are the session reels with their control bar, seeked frame by frame.
import { spawn, execFileSync } from 'node:child_process';
import { mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const OUT = process.argv[2] || '.', ONLY = process.argv.slice(3), BASE = process.env.BASE || 'http://127.0.0.1:8000';
const FPS = 15, DPR = 1.5, WIDTH = 860, HOLD = 2.5;
const ANIMS = [
  { name: 'anim_wallclock', sel: '.axis-anim', fig: '.fig1anim' },
  { name: 'anim_results', sel: '.results-anim', fig: '.fig6anim' },
  { name: 'anim_online', sel: '[data-anim="online"]', fig: '[data-anim="online"] .fig2anim' },
  { name: 'anim_deploy', sel: '[data-anim="deploy"]', fig: '[data-anim="deploy"] .fig2anim' },
  { name: 'anim_collapse', sel: '[data-anim="collapse"]', fig: '[data-anim="collapse"] .fig2anim' },
].filter(a => !ONLY.length || ONLY.includes(a.name));
const REELS = [
  { name: 'reel_bow_arrow', reel: 'bow' },
  { name: 'reel_match_striking', reel: 'match_ep' },
].filter(a => !ONLY.length || ONLY.includes(a.name));
// REEL_FPS, REEL_WIDTH and REEL_DPR override the README sizes, e.g. for a full-quality MP4 (with MP4=1 NOGIF=1)
const REEL_FPS = +(process.env.REEL_FPS || 6), REEL_WIDTH = +(process.env.REEL_WIDTH || 420), REEL_DPR = +(process.env.REEL_DPR || 1);
function toGif(dir, fps, gif, colors, video = false) {   // 64 colors keep a reel near 10 MB
  if (!process.env.NOGIF) execFileSync('ffmpeg', ['-v', 'error', '-y', '-framerate', String(fps), '-i', join(dir, '%04d.png'), '-vf',
    `crop=trunc(iw/2)*2:trunc(ih/2)*2,split[a][b];[a]palettegen=max_colors=${colors}:stats_mode=full[p];[b][p]paletteuse=dither=${video ? 'bayer:bayer_scale=5:diff_mode=rectangle' : 'none'}`,
    '-loop', '0', gif]);
  if (process.env.MP4) execFileSync('ffmpeg', ['-v', 'error', '-y', '-framerate', String(fps), '-i', join(dir, '%04d.png'), '-vf',
    'crop=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p', '-c:v', 'libx264', '-crf', '18', '-preset', 'slow', '-movflags', '+faststart',
    gif.replace(/\.gif$/, '.mp4')]);
}
const prof = join(tmpdir(), 'li_render_' + Date.now());
const chrome = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ['--headless=new', '--remote-debugging-port=9335', '--user-data-dir=' + prof, '--hide-scrollbars', 'about:blank'], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws;
for (let i = 0; i < 50 && !ws; i++) {
  try { const t = (await (await fetch('http://127.0.0.1:9335/json')).json()).find(x => x.type === 'page'); ws = new WebSocket(t.webSocketDebuggerUrl); }
  catch { await sleep(200); }
}
await new Promise(r => (ws.onopen = r));
let id = 0; const pend = {};
ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id && pend[d.id]) pend[d.id](d); };
const send = (method, params = {}) => new Promise(r => { const i = ++id; pend[i] = r; ws.send(JSON.stringify({ id: i, method, params })); });
const ev = async e => (await send('Runtime.evaluate', { expression: e, awaitPromise: true, returnByValue: true })).result?.result?.value;

await send('Network.setCacheDisabled', { cacheDisabled: true });
await send('Emulation.setDeviceMetricsOverride', { width: WIDTH, height: 1600, deviceScaleFactor: DPR, mobile: false });
await send('Page.navigate', { url: BASE + '/?phase=4' });
await sleep(2500);
await ev(`document.fonts.ready.then(() => {
  const s = document.createElement('style');
  s.textContent = '.fontbar, .cite, .f1-replay, .f6-replay, .fig2anim-replay { display: none !important } * { transition: none !important; animation: none !important }';
  document.head.appendChild(s); return 1; })`);
await sleep(500);

for (const a of ANIMS) {
  const dir = join(prof, a.name); mkdirSync(dir, { recursive: true });
  const dur = await ev(`(() => { const el = document.querySelector('${a.sel}'); scrollTo(0, el.getBoundingClientRect().top + scrollY - 20);
    el.anim.stopObserving && el.anim.stopObserving(); return el.anim.duration; })()`);
  const n = Math.ceil((dur + HOLD) * FPS);
  for (let i = 0; i < n; i++) {
    const t = i / FPS;
    const clip = await ev(`(() => { const el = document.querySelector('${a.sel}'); el.anim.seek(${t >= dur ? 'Infinity' : t});
      const b = document.querySelector('${a.fig}').getBoundingClientRect();
      return { x: b.left - 12, y: b.top + scrollY - 12, width: b.width + 24, height: b.height + 16, scale: 1 }; })()`);
    await sleep(15);
    const shot = await send('Page.captureScreenshot', { format: 'png', clip });
    writeFileSync(join(dir, String(i).padStart(4, '0') + '.png'), Buffer.from(shot.result.data, 'base64'));
  }
  const gif = join(OUT, a.name + '.gif');
  toGif(dir, FPS, gif, 128);
  console.log(gif, n, 'frames');
}

// reels: a narrower page, so the GIF fits half of the README width
if (REELS.length) {
  await send('Emulation.setDeviceMetricsOverride', { width: REEL_WIDTH + 32, height: 1200, deviceScaleFactor: REEL_DPR, mobile: false });
  await sleep(800);
}
for (const a of REELS) {
  const dir = join(prof, a.name); mkdirSync(dir, { recursive: true });
  const R = `document.querySelector('[data-reel="${a.reel}"]')`;
  const dur = await ev(`(async () => { const f = ${R}; scrollTo(0, f.getBoundingClientRect().top + scrollY - 20);
    const v = f.querySelector('video'); v.preload = 'auto'; v.muted = true; v.pause();
    if (!(v.readyState >= 1)) await new Promise(r => v.addEventListener('loadedmetadata', r, { once: true }));
    v.pause(); return v.duration; })()`);
  const n = Math.floor(dur * REEL_FPS);
  for (let i = 0; i < n; i++) {
    const clip = await ev(`(async () => { const f = ${R}, v = f.querySelector('video'); v.pause();
      await new Promise(r => { v.addEventListener('seeked', r, { once: true }); v.currentTime = ${(i / REEL_FPS + 0.001).toFixed(3)}; });
      await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
      const a = f.querySelector('.reel-video').getBoundingClientRect(), b = f.querySelector('.reel-meta').getBoundingClientRect();
      return { x: a.left, y: a.top + scrollY, width: a.width, height: b.bottom - a.top, scale: 1 }; })()`);
    const shot = await send('Page.captureScreenshot', { format: 'png', clip });
    writeFileSync(join(dir, String(i).padStart(4, '0') + '.png'), Buffer.from(shot.result.data, 'base64'));
  }
  const gif = join(OUT, a.name + '.gif');
  toGif(dir, REEL_FPS, gif, 64, true);
  console.log(gif, n, 'frames');
}
chrome.kill();
if (process.env.KEEP) console.log('frames kept in', prof); else rmSync(prof, { recursive: true, force: true });
process.exit(0);
