# Site tools (not published)

Everything a visitor can reach is already graded and trimmed. No source clip, raw frame, or audio outside the curated range is ever placed under `assets/`.

- `clips.json` lists every graded clip: its source, its in and out points, its speed, and its audio range for the hero clips.
- `grade.json` holds the grade, as exposure (stops), temperature, tint and saturation, plus optional offsets for each clip.
- `grade.py`:
  - `frames` writes log stills for the grading tool into `tools/grader/frames/`. These are gitignored and never published.
  - `luts` writes one .cube per clip into `tools/luts/`.
  - `encode [names]` renders 4K silent H.264 into `assets/video/`, plus the posters and, for the hero clips, the trimmed .m4a sound.
- Grading tool: `tools/grader/grade.js` and its stills are kept, but the page no longer loads it. To use it again, add back a section with an element whose id is `grader`, and load `tools/grader/clips.js` and `tools/grader/grade.js` on localhost only. Then download grade.json, save it as `tools/grade.json`, and run `python3 tools/grade.py encode`.
- `render_reels.py` and `render_match_episodes.py` build the two session reels from copies of the Iris recordings.
- `export_results.py` builds `assets/results.js` from the paper's CSVs.
- `render_figures_inter.py` re-renders the paper figures in Inter as SVG.
