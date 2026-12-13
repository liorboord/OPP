"""One turn as a short video, drawn like the paper's Figure 1: the caller speaks, the silence, then (with OPP) the matching
prefix clip leaves the catalog, drops into the timeline and plays, then the live voice. The audio is what the caller heard.

    python demo/make_video.py demo/turn.json opp      --caller caller.wav --heard heard.wav -o opp.mp4
    python demo/make_video.py demo/turn.json baseline --caller caller.wav --heard heard.wav -o baseline.mp4

caller.wav: the caller's turn. heard.wav: the agent's audio as heard, from first audio on (with OPP: the clip, then the live
voice; the gap is placed from turn.json). Both videos share one time axis, so they can be shown side by side.
Needs numpy, scipy, soundfile, Pillow and ffmpeg. No audio ships with the repository (docs/reproduce.md).
"""
import argparse
import json
import math
import pathlib
import subprocess

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import resample_poly

W, H, S, FPS, SR = 1280, 500, 2, 30, 24000      # S: drawn at S times the size, then scaled down for smooth edges
INK, MUTED, RULE, NEUTRAL, BG = '#1a1a1a', '#555555', '#b5b5b5', '#e9e9e9', '#ffffff'
# Figure 1's colours (paper repository, figures/make_figures.py): speech is green, silence red
CLIP_GREEN, PAUSE_GREEN, LIVE_GREEN = '#4c9f6b', '#cfe9d6', '#1b6a36'   # the clip, the pause after it, the live voice
PREFIX_INK = '#ffd75e'                                                  # the prefix's words, wherever they are spoken
SILENCE, SILENCE_TINT = '#b3261e', '#fbe6e3'
X0, X1 = 70, 1210                                            # the time axis, in 1x pixels
BAND, BAND_H = 168, 84                                       # the timeline row
FONTS = ['/System/Library/Fonts/Helvetica.ttc', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 'DejaVuSans.ttf']


def font(size, bold=False):
    for f in FONTS:
        try: return ImageFont.truetype(f, size * S, index=1 if bold and f.endswith('.ttc') else 0)
        except OSError: continue
    return ImageFont.load_default(size * S)


def load(path, sr=SR):
    x, r = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if r != sr:
        g = math.gcd(r, sr); x = resample_poly(x, sr // g, r // g).astype(np.float32)
    return x


def audible(x, rel=0.1, win=0.01):
    """(start, end) in seconds of the part of x louder than rel of its own peak, in win-second frames."""
    n = int(win * SR)
    e = np.array([np.abs(x[i:i + n]).max() for i in range(0, len(x), n)]) if len(x) else np.zeros(1)
    on = np.flatnonzero(e > rel * (e.max() or 1))
    return (on[0] * win, (on[-1] + 1) * win) if len(on) else (0.0, 0.0)


class Turn:
    """Times in seconds from the moment the caller is last heard (t = 0), the zero the call page measured from.
    turn.json gives when each part of the agent's audio was started; a part can open with a little silence, so the
    timeline draws each part from when it is audible, and the time to first audio is the first audible moment."""
    def __init__(self, spec, cond, caller, heard):
        c = spec[cond]
        self.cond, self.spec = cond, spec
        self.detect = c['detect_ms'] / 1000
        ca, cb = audible(caller)
        self.caller_s = cb - ca                                # the caller's speech, ending at 0
        out_parts = []
        self.clip = None
        if cond == 'opp':
            k = int(c['clip_ms'] / 1000 * SR)
            clip, live = heard[:k], heard[k:]
            s = c['clip_start_ms'] / 1000; a, b = audible(clip); self.clip = (s + a, s + b)
            out_parts.append((clip, s))
            self.read_end = self.detect + c['read_ms'] / 1000
        else:
            live = heard
        s = c['live_start_ms'] / 1000; a, b = audible(live); self.live = (s + a, s + b)
        out_parts.append((live, s))
        self.first = self.clip[0] if self.clip else self.live[0]
        ends = [spec[k]['live_start_ms'] + spec[k]['live_ms'] for k in ('opp', 'baseline') if k in spec]
        self.t0, self.t1 = -(cb + 0.3), max(ends) / 1000 + 0.6   # the same axis for both conditions
        self.end = self.t1 + 1.2
        out = np.zeros(int((self.end - self.t0) * SR) + SR, np.float32)
        def put(x, t): i = int(round((t - self.t0) * SR)); out[i:i + len(x)] += x[:max(0, len(out) - i)]
        put(caller, -cb)
        for x, t in out_parts: put(x, t)
        self.audio = np.clip(out[:int((self.end - self.t0) * SR)], -1, 1)
        step = int(0.03 * SR)                                  # 30 ms peaks of the caller's speech, for the timeline
        sp = caller[int(ca * SR):int(cb * SR)]
        self.peaks = np.array([np.abs(sp[i:i + step]).max() for i in range(0, len(sp), step)]) if len(sp) else np.zeros(1)
        self.peaks = self.peaks / (self.peaks.max() or 1)

    def x(self, t): return X0 + (min(max(t, self.t0), self.t1) - self.t0) / (self.t1 - self.t0) * (X1 - X0)


class Canvas:
    def __init__(self):
        self.im = Image.new('RGB', (W * S, H * S), BG); self.d = ImageDraw.Draw(self.im)

    def p(self, *v): return [int(round(a * S)) for a in v]
    def rect(self, a, b, y, h, fill=None, outline=None, width=1, r=4):
        if b - a < 1: return
        self.d.rounded_rectangle(self.p(a, y, b, y + h), radius=r * S, fill=fill, outline=outline, width=int(width * S))
    def dashed(self, a, b, y, h, colour, dash=5, gap=4):
        if b - a < 1: return
        for (x1, y1, x2, y2) in ((a, y, b, y), (a, y + h, b, y + h), (a, y, a, y + h), (b, y, b, y + h)):
            n = max(1, int(math.hypot(x2 - x1, y2 - y1) / (dash + gap)) + 1)
            for i in range(n):
                f0, f1 = i * (dash + gap), min(i * (dash + gap) + dash, math.hypot(x2 - x1, y2 - y1))
                L = math.hypot(x2 - x1, y2 - y1) or 1
                if f0 >= L: break
                self.d.line(self.p(x1 + (x2 - x1) * f0 / L, y1 + (y2 - y1) * f0 / L, x1 + (x2 - x1) * f1 / L, y1 + (y2 - y1) * f1 / L), fill=colour, width=int(1.2 * S))
    def text(self, x, y, s, size, colour=INK, anchor='la', bold=False, box=None):
        f = font(size, bold)
        if box:
            l, t, r, b = self.d.textbbox(self.p(x, y), s, font=f, anchor=anchor)
            self.d.rounded_rectangle((l - 5 * S, t - 3 * S, r + 5 * S, b + 3 * S), radius=3 * S, fill=box)
        self.d.text(self.p(x, y), s, font=f, fill=colour, anchor=anchor)
    def width(self, s, size, bold=False): return self.d.textlength(s, font=font(size, bold)) / S
    def frame(self): return self.im.resize((W, H), Image.LANCZOS)


def fit(c, s, size, room, bold=False):
    """s cut to fit room pixels, with an ellipsis."""
    if c.width(s, size, bold) <= room: return s
    while s and c.width(s + '…', size, bold) > room: s = s[:-1]
    return (s + '…') if s else ''


def label(c, cx, cy, s, room):
    """The clip's words in a narrow block: one line if it fits at 16 px, else its words on two lines, smaller if need be."""
    if c.width(s, 16, True) <= room:
        c.text(cx, cy, s, 16, PREFIX_INK, anchor='mm', bold=True); return
    w = s.split(); k = max(1, len(w) // 2)
    lines = [' '.join(w[:k]), ' '.join(w[k:])] if len(w) > 1 else [s]
    size = 16
    while size > 10 and max(c.width(l, size, True) for l in lines) > room: size -= 1
    for i, l in enumerate(lines):
        c.text(cx, cy + (i - (len(lines) - 1) / 2) * size * 1.15, l, size, PREFIX_INK, anchor='mm', bold=True)


def chips_layout(c, items, y):
    out, x, row = [], 70, 0
    for s in items:
        w = c.width(s, 19) + 26
        if x + w > W - 70: x, row = 70, row + 1
        out.append((s, x, y + row * 50, w)); x += w + 12
    return out


def ease(u): u = min(max(u, 0), 1); return u * u * (3 - 2 * u)


def draw(turn, t):
    c, spec, opp = Canvas(), turn.spec, turn.cond == 'opp'
    x, said = turn.x, spec['opp']['clip']
    spoken = ' '.join(spec['response'].split()[:len(said.split())])   # the same words as the response writes them ("Of course,")
    # heading and the time to first audio
    c.text(70, 44, 'With OPP' if opp else 'Without OPP', 34, bold=True)
    c.text(W - 70, 44, 'time to first audio', 16, MUTED, anchor='ra')
    if t >= turn.first: c.text(W - 70, 66, f'{turn.first:.2f} s', 44, LIVE_GREEN if opp else SILENCE, anchor='ra', bold=True)
    elif t >= 0: c.text(W - 70, 66, f'{t:.2f} s', 44, MUTED, anchor='ra', bold=True)
    else: c.text(W - 70, 66, '–', 44, RULE, anchor='ra', bold=True)
    # the timeline, as in Figure 1: user, silence, clip, pause, live voice
    y, h = BAND, BAND_H
    c.d.line(c.p(x(0), y - 30, x(0), y + h + 12), fill=INK, width=int(1 * S))
    c.text(x(0) - 6, y - 26, 'user stops', 13, MUTED, anchor='ra')
    a, b = x(-turn.caller_s), x(min(t, 0))
    if b > a:
        c.rect(a, b, y, h, fill=NEUTRAL, outline=INK, width=0.8)
        for i, p in enumerate(turn.peaks):
            ti = -turn.caller_s + i * 0.03
            if ti > min(t, 0): break
            bh = 6 + p * (h - 20)
            c.d.rounded_rectangle(c.p(x(ti), y + (h - bh) / 2, x(ti) + 2.4, y + (h + bh) / 2), radius=S, fill='#9a9a9a')
    if t > 0:
        a, b = x(0), x(min(t, turn.first))
        c.rect(a, b, y, h, fill=SILENCE_TINT, r=0); c.dashed(a, b, y, h, SILENCE, dash=4, gap=3)
        if b - a > c.width('silence', 16) + 8: c.text((a + b) / 2, y + h / 2, 'silence', 16, SILENCE, anchor='mm')
    if turn.clip and t >= turn.clip[0]:                        # the chip has landed: the clip, played from here
        a, b = x(turn.clip[0]), x(turn.clip[1])
        c.rect(a, b, y, h, fill=CLIP_GREEN, outline=INK, width=0.8)
        label(c, (a + b) / 2, y + h / 2, said, b - a - 8)
        if t > turn.clip[1] and turn.live[0] > turn.clip[1]:
            a, b = x(turn.clip[1]), x(min(t, turn.live[0]))
            c.rect(a, b, y, h, fill=PAUSE_GREEN, outline=INK, width=0.8)
            if t >= turn.live[0] and b - a > 50: c.text((a + b) / 2, y + h / 2, 'pause', 14, MUTED, anchor='mm')
    if t >= turn.live[0]:
        a, b = x(turn.live[0]), x(min(t, turn.live[1]))
        c.rect(a, b, y, h, fill=LIVE_GREEN, outline=INK, width=0.8)
        rest = spec['response'][len(spoken):].strip()
        parts = [(spoken + ' ', PREFIX_INK, True)] if not opp else []    # the baseline says the prefix's words itself
        room = b - a - 20 - sum(c.width(w, 17, bo) for w, _, bo in parts)
        parts.append((fit(c, rest, 17, room), '#ffffff', False))
        if room > 30:
            xx = (a + b) / 2 - sum(c.width(w, 17, bo) for w, _, bo in parts) / 2
            for w, col, bo in parts: c.text(xx, y + h / 2, w, 17, col, anchor='lm', bold=bo); xx += c.width(w, 17, bo)
    if t >= turn.first:                                        # Figure 1's arrow: from the user stopping to first audio
        ay = y - 12
        c.d.line(c.p(x(0), ay, x(turn.first), ay), fill=INK, width=int(1.2 * S))
        for xx, d in ((x(0), 1), (x(turn.first), -1)): c.d.polygon(c.p(xx, ay, xx + 7 * d, ay - 4, xx + 7 * d, ay + 4), fill=INK)
    if turn.t0 < t < turn.t1: c.d.line(c.p(x(t), y - 6, x(t), y + h + 6), fill=INK, width=int(2 * S))
    # the axis
    ay = y + h + 18
    c.d.line(c.p(X0, ay, X1, ay), fill=MUTED, width=int(1 * S))
    for k in range(math.ceil(turn.t0), math.floor(turn.t1) + 1):
        c.d.line(c.p(x(k), ay, x(k), ay + 5), fill=MUTED, width=int(1 * S))
        c.text(x(k), ay + 9, f'{k:+d}'.replace('+0', '0').replace('-', '−') + ' s', 13, MUTED, anchor='ma')
    c.text((X0 + X1) / 2, ay + 32, 'time since the end of user speech', 14, MUTED, anchor='ma')
    # the prefix catalog: with OPP, the match lights up and every other clip fades
    cy = 352
    c.d.line(c.p(70, cy - 14, W - 70, cy - 14), fill=NEUTRAL, width=int(1 * S))
    c.text(70, cy, 'PREFIX CATALOG', 13, MUTED, bold=True)
    c.text(205, cy - 1, 'recorded clips of common ways to start a response' + ('' if opp else ' · not used without OPP'), 14, MUTED)
    lay = chips_layout(c, spec['catalog'], cy + 34)
    matched = opp and t >= turn.read_end
    for s, cx, cyy, w in lay:
        on, faded = matched and s == said, not opp or (matched and s != said)
        c.rect(cx, cx + w, cyy, 36, fill=CLIP_GREEN if on else BG, outline=INK if on else NEUTRAL if faded else RULE, width=1.2, r=8)
        c.text(cx + w / 2, cyy + 18, s, 19, PREFIX_INK if on else RULE if faded else MUTED, anchor='mm', bold=on)
    if opp and turn.read_end <= t < turn.clip[0]:              # the clip flies from the catalog into the timeline
        s, cx, cyy, w = next(l for l in lay if l[0] == said)
        u = ease((t - turn.read_end) / max(1e-3, turn.clip[0] - turn.read_end))
        tx, ty = x(turn.clip[0]), BAND + BAND_H / 2 - 18
        gx, gy = cx + (tx - cx) * u, cyy + (ty - cyy) * u
        c.rect(gx, gx + w, gy, 36, fill=CLIP_GREEN, outline=INK, width=1.2, r=8)
        c.text(gx + w / 2, gy + 18, s, 19, PREFIX_INK, anchor='mm', bold=True)
    return c.frame()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('turn', type=pathlib.Path); ap.add_argument('cond', choices=('opp', 'baseline'))
    ap.add_argument('--caller', required=True); ap.add_argument('--heard', required=True)
    ap.add_argument('-o', '--out', type=pathlib.Path, required=True)
    ap.add_argument('--still', type=float, help='write one frame at this time (s) as a PNG instead of the video')
    a = ap.parse_args(argv)
    spec = json.loads(a.turn.read_text())
    turn = Turn(spec, a.cond, load(a.caller), load(a.heard))
    if a.still is not None:
        draw(turn, a.still).save(a.out); return
    wav = a.out.with_suffix('.wav'); sf.write(wav, turn.audio, SR, subtype='PCM_16')
    n = int((turn.end - turn.t0) * FPS)
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                           '-i', '-', '-i', str(wav), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-c:a', 'aac', '-b:a', '128k',
                           '-shortest', '-movflags', '+faststart', str(a.out)], stdin=subprocess.PIPE)
    for i in range(n): ff.stdin.write(draw(turn, turn.t0 + i / FPS).tobytes())
    ff.stdin.close(); ff.wait(); wav.unlink()
    if ff.returncode: raise SystemExit('ffmpeg failed')


if __name__ == '__main__':
    main()
