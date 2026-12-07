"""Grade and encode the site's videos from Apple Log sources, with settings from tools/grade.json.

  python3 tools/grade.py frames            log stills for the local grading tool -> tools/grader/ (never published)
  python3 tools/grade.py luts              one .cube per clip -> tools/luts/
  python3 tools/grade.py encode [name ...] luts, then 4K silent H.264 (+ 1080p copy for phones, poster, .m4a for hero clips)
  python3 tools/grade.py small             only the 1080p copies, from the encoded 4K files

grade.json = {"global": {exposure, temperature, tint, saturation}, "clips": {name: {exposure, temperature, tint}}}.
Exposure is in stops; temperature (warm +) and tint (magenta +) run -1..1; per-clip values add to the global ones.
The same math is in tools/grader/grade.js, so what the tool previews is what the LUT renders.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SITE = Path(__file__).resolve().parents[1]
CLIPS = json.loads((SITE / "tools/clips.json").read_text())
GRADE_FILE = SITE / "tools/grade.json"
VIDEO = SITE / "assets/video"
LUTS = SITE / "tools/luts"

# Apple Log (Apple's "Apple Log Profile" white paper), Rec.2020 -> Rec.709, ACES (Narkowicz) tone curve, sRGB encode
R0, Rt, C_, B_, G_, D_ = -0.05641088, 0.01, 47.28711236, 0.00964052, 0.08550479, 0.69336945
PT = C_ * (Rt - R0) ** 2
M = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]])
LUMA = np.array([0.2126, 0.7152, 0.0722])


def decode(p):
    return np.where(p >= PT, 2 ** ((p - D_) / G_) - B_, np.where(p > 0, np.sqrt(np.maximum(p, 0) / C_) + R0, R0))


def aces(x):
    return np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def settings(name):
    g = json.loads(GRADE_FILE.read_text())
    s = dict(g["global"])
    for k, v in g.get("clips", {}).get(name, {}).items():
        s[k] = s.get(k, 0) + v
    return s


def grade(rgb, s):
    lin = np.maximum(decode(rgb) @ M.T, 0)
    gains = np.array([2 ** (0.35 * s["temperature"]), 2 ** (-0.35 * s["tint"]), 2 ** (-0.35 * s["temperature"])])
    gains = gains / (gains @ LUMA) * 2 ** s["exposure"]
    lin = lin * gains
    y = (lin @ LUMA)[..., None]
    lin = y + s["saturation"] * (lin - y)
    disp = aces(np.maximum(lin, 0) * 0.6)
    return np.where(disp <= 0.0031308, 12.92 * disp, 1.055 * disp ** (1 / 2.4) - 0.055)


def write_lut(name, n=33):
    LUTS.mkdir(exist_ok=True)
    v = np.linspace(0, 1, n)
    b, g, r = np.meshgrid(v, v, v, indexing="ij")  # cube order, red fastest
    enc = grade(np.stack([r, g, b], -1).reshape(-1, 3), settings(name))
    path = LUTS / f"{name}.cube"
    with open(path, "w") as f:
        f.write(f'TITLE "{name}"\nLUT_3D_SIZE {n}\n')
        f.writelines("%.6f %.6f %.6f\n" % tuple(x) for x in enc)
    return path


def run(args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


IN = "in_color_matrix=bt2020:in_range=tv"


def frames():
    out = SITE / "tools/grader"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for c in CLIPS["clips"]:
        run(["-ss", str(c["frame"]), "-i", f'{CLIPS["root"]}/{c["src"]}', "-frames:v", "1",
             "-vf", f"scale=960:540:{IN},format=rgb24", str(out / f'frames/{c["name"]}.png')])
        print("frame", c["name"])
    (out / "clips.js").write_text("window.GRADE_CLIPS = " + json.dumps([c["name"] for c in CLIPS["clips"]]) + ";\n")


def encode(names):
    X264 = ["-c:v", "libx264", "-preset", "medium", "-crf", "21", "-profile:v", "high", "-level", "5.1", "-an", "-dn",
            "-map_metadata", "-1", "-movflags", "+faststart", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    for c in CLIPS["clips"]:
        if names and c["name"] not in names:
            continue
        lut = write_lut(c["name"])
        g = f"scale=3840:2160:{IN},format=rgb48le,lut3d={lut},scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
        src = f'{CLIPS["root"]}/{c["src"]}'
        mp4 = VIDEO / f'{c["name"]}.mp4'
        if "segments" in c:
            parts = [f"[0:v]trim={a}:{b},setpts=(PTS-STARTPTS)/{sp}[s{i}]" for i, (a, b, sp) in enumerate(c["segments"])]
            cat = "".join(f"[s{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1,fps=30,{g}[v]"
            run(["-hwaccel", "videotoolbox", "-i", src, "-filter_complex", ";".join(parts) + ";" + cat, "-map", "[v]", *X264, str(mp4)])
        else:
            run(["-hwaccel", "videotoolbox", "-ss", str(c["start"]), "-t", str(c["dur"]), "-i", src,
                 "-vf", f'setpts=PTS/{c["speed"]},fps=30,{g}', *X264, str(mp4)])
        if "audio" in c:  # sound is kept out of the video file and played in sync by script.js
            a, d = c["audio"]
            run(["-ss", str(a), "-t", str(d), "-i", src, "-vn", "-af",
                 f"loudnorm=I=-20:TP=-1.5,afade=t=in:d=0.15,afade=t=out:st={d - 0.5:.2f}:d=0.45", "-c:a", "aac", "-b:a", "128k",
                 str(VIDEO / f'{c["name"]}.m4a')])
        run(["-i", str(mp4), "-frames:v", "1", "-vf", "scale=1920:-2", "-q:v", "3", str(VIDEO / f'{c["name"]}.jpg')])
        if c["name"] == "hero_power":
            run(["-sseof", "-0.1", "-i", str(mp4), "-frames:v", "1", "-vf", "scale=1920:-2", "-q:v", "3", str(VIDEO / "hero_power_end.jpg")])
        small(c["name"])
        print("encoded", c["name"], f"{mp4.stat().st_size / 1e6:.1f} MB")


def small(name):
    """1080p copy of an encoded clip, which script.js serves to phones instead of the 4K file."""
    run(["-i", str(VIDEO / f"{name}.mp4"), "-vf", "scale=1920:1080:flags=lanczos", "-c:v", "libx264", "-preset", "medium", "-crf", "22",
         "-an", "-dn", "-map_metadata", "-1", "-movflags", "+faststart", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-colorspace", "bt709", str(VIDEO / f"{name}_1080.mp4")])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "frames":
        frames()
    elif cmd == "luts":
        for c in CLIPS["clips"]:
            print(write_lut(c["name"]))
    elif cmd == "small":
        for c in CLIPS["clips"]:
            small(c["name"])
    elif cmd == "encode":
        encode(sys.argv[2:])
    else:
        print(__doc__)
