# Live Imitation project page

Project page for **Live Imitation: Robot Learning in Minutes**. It is a static site with no build step: `content.js` holds all the text and data, `script.js` renders it, and `styles.css` styles it.

To preview it, run `python3 -m http.server 8000` in this folder and open http://localhost:8000.

## What gets published

Only `index.html`, `styles.css`, `content.js`, `script.js`, `assets/` and `.nojekyll` are published. The Pages workflow copies exactly these files. `tools/` holds the scripts that build the media and is never published.

Every video is already trimmed, graded and silent. Nothing beyond the curated portion of any recording is ever placed under `assets/`. The opening clips' sound is a separate trimmed `.m4a`.

## Media

See `tools/README.md`. In short:
- `tools/clips.json` lists every graded clip, with its source, in and out points and speed.
- `tools/grade.json` holds the grade.
- `python3 tools/grade.py encode` renders each clip at 4K, plus a 1080p copy for phones.

The two session reels come from `tools/render_reels.py` and `tools/render_match_episodes.py`. The results data comes from `tools/export_results.py`. The static figures come from `tools/render_figures_inter.py`.

Animations are in `assets/anim/`: `fig1anim` (samples to wall-clock), `fig2anim` (the three how-it-works steps) and `fig6anim` (results). `assets/anim/demo.html` previews them on their own.
