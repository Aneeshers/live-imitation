# Match-striking reel with the resets cut out: only frames inside episodes (and the real-time final success) are kept.
# usage: python3 tools/render_match_episodes.py HYPERLAPSE_MP4 TIMELINE_JSON
import json, subprocess, sys
src, tl = sys.argv[1], json.load(open(sys.argv[2]))
m = tl['match']; fr = m['frames']; STEP = 6            # timeline frame k = source frames 6k .. 6k+5 (30 fps source)
keep = [k for k, f in enumerate(fr) if f[0] != 2 or f[3] == 1]
segs = []
for k in keep:
    if segs and segs[-1][1] == k: segs[-1][1] = k + 1
    else: segs.append([k, k + 1])
sel = '+'.join(f'between(n,{a*STEP},{b*STEP-1})' for a, b in segs)
open('/tmp/_sel.txt', 'w').write(sel)
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-filter_complex_script', '/dev/stdin', '-map', '[v]',
                '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-tune', 'film', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an',
                'assets/video/reel_match_episodes.mp4'],
               input=f"[0:v]select='{sel}',setpts=N/30/TB,crop=870:494:1050:0,fps=30[v]".encode(), check=True)
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', '3', '-i', 'assets/video/reel_match_episodes.mp4', '-frames:v', '1', '-q:v', '4',
                'assets/video/reel_match_episodes.jpg'], check=True)
kept = [fr[k] for k in keep]
ticks, pos = [], 0
for a, b in segs[1:-0 or None]:
    pass
pos = 0
for a, b in segs:
    if pos: ticks.append(pos)
    pos += b - a
s = open('assets/reels.js').read()
d = json.loads(s[len('window.REELS = '):].rstrip().rstrip(';'))
d['match_ep'] = dict(fps=m['fps'], control=''.join('phr'[f[0]] for f in kept), stage=''.join(f[1] if f[1] != 'r' else 'a' for f in kept),
                     minute=[f[2] for f in kept], speed=[f[3] for f in kept], ticks=ticks)
open('assets/reels.js', 'w').write('window.REELS = ' + json.dumps(d, separators=(',', ':')) + ';\n')
print('kept', len(kept), 'of', len(fr), 'timeline frames,', len(segs), 'segments,', round(len(kept) / m['fps'], 1), 's')
