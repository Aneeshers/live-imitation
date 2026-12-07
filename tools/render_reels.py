# Re-render the two README reels for the website, without the burned-in bar, plus their timeline JSON.
# usage: python3 tools/render_reels.py SRC_DIR TIMELINE_JSON   (SRC_DIR holds attempt_*_C920.mp4, *_logitech.json, the hyperlapse mp4)
import json, subprocess, sys, os, tempfile
src, tl = sys.argv[1], json.load(open(sys.argv[2]))
O = 'assets/video'; os.makedirs(O, exist_ok=True)
X264 = ['-c:v', 'libx264', '-preset', 'slow', '-crf', '19', '-tune', 'film', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an']
# bow: each clip cut between the logitech episode start/end, at 7x, 30 fps (3 frames per 10 fps timeline frame)
b = tl['bow']; tmp = tempfile.mkdtemp(); parts = []
for c in b['clips']:
    a = 'attempt_%06d' % c['attempt']
    lj = json.load(open(f'{src}/{a}_logitech.json'))['cameras']['C920']
    s0 = lj['episode_starts_at_s']; n = c['end'] - c['start']
    p = f'{tmp}/{a}.mp4'; parts.append(p)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(s0), '-i', f'{src}/{lj["file"]}', '-vf',
                    f'setpts=(PTS-STARTPTS)/{c["speed"]},fps=30,scale=1280:720:flags=lanczos', '-frames:v', str(3 * n)] + X264 + [p], check=True)
open(f'{tmp}/list.txt', 'w').write(''.join(f"file '{p}'\n" for p in parts))
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', f'{tmp}/list.txt'] + X264 + [f'{O}/reel_bow_arrow.mp4'], check=True)
for n in ('reel_bow_arrow',):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', f'{O}/{n}.mp4', '-frames:v', '1', '-q:v', '4', f'{O}/{n}.jpg'], check=True)
# compact timeline for the page
m = tl['match']
out = dict(
    bow=dict(fps=b['fps'], control=''.join('h' if f else 'p' for f in b['frames']),
             clips=[dict(attempt=c['attempt'], start=c['start'], end=c['end'], stage=c['stage'], minute=c['minute']) for c in b['clips']],
             total_attempts=b['total_attempts']),
    match=dict(fps=m['fps'], control=''.join('phr'[f[0]] for f in m['frames']), stage=''.join(f[1] for f in m['frames']),
               minute=[f[2] for f in m['frames']], speed=[f[3] for f in m['frames']]))
open('assets/reels.js', 'w').write('window.REELS = ' + json.dumps(out, separators=(',', ':')) + ';\n')
print('ok', os.path.getsize(f'{O}/reel_bow_arrow.mp4') // 1000, 'kB')
