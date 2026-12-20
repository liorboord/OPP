"""Making and checking the catalog's clips, for any model that can say a given text (ModelAdapter.generate_audio_from_text) and any speech recognizer.
The rules are the paper's; opp_minicpmo/render_clips.py applies them to MiniCPM-o with Whisper.

  whole       the model says the prefix's text; its silence is cut, it must be heard as exactly its words, and must be short
              enough (0.6 s + 0.4 s per word); seeds 7 to 11 are tried in order.
  cut         the model says the prefix followed by a carrier ("Okay, let me check that."); the take is cut at the pause after
              the comma: from the first voiced 10 ms frame to the release below -50 dBFS plus 40 ms, only if a pause of at least
              150 ms follows, the clip 0.25 to 2 s long, and heard as exactly the prefix's words. Carriers, then seeds, are tried
              in turn, at most six times.
  first word  the model says "word, um..." or "word, uh..."; the take must be heard as the word and a hesitation sound.
              A recognizer often leaves the hesitation out, so a second pass with a prompt written in hesitations decides.

The model and the recognizer are passed in as callables (say, transcribe, words_at), so this module is tested without a GPU."""
import re

import numpy as np

from opp import language

_W = language.load()['clips']

SAMPLE_RATE_HZ = 24000
FRAME = SAMPLE_RATE_HZ // 100                 # 10 ms
RELEASE_DB = -50.0
TAIL_MS = 40
GAP_MIN_MS = 30
HINT_WINDOW_S = 0.25
HEAD_S = 2.6
FADE_OUT_MS = 30
MIN_CLIP_S, MAX_CLIP_S = 0.25, 2.0
CUT_TRIES = 6
CUT_MIN_PAUSE_MS = 150
WHOLE_SEEDS = (7, 8, 9, 10, 11)
SPARE_SEEDS = (11, 12, 13)
HESITATIONS = tuple(_W['hesitations'])          # hesitation sounds as a recognizer writes them
HUM, HUM_WORD = _W['hum']['pattern'], _W['hum']['word']   # a hum, however a recognizer spells it, as one word
CANON = _W['spellings']                         # words a recognizer spells either way, as one spelling


# -- words as heard ---------------------------------------------------------------------------------------------------------------

def get_heard_words(s):
    """Words as a recognizer writes them, case and punctuation aside; a hum however spelled (hmm/hmmm/mm) counts as one word."""
    return [(HUM_WORD if re.fullmatch(HUM, w) else w) for w in re.findall(r"[a-z'-]+", (s or '').lower())]


def get_normalized_heard_words(s):
    """As get_heard_words, with OK = okay and alright = all right, which a recognizer spells either way."""
    out = []
    for w in re.findall(r"[a-z'-]+", (s or '').lower().replace('’', "'")):
        w = HUM_WORD if re.fullmatch(HUM, w) else w
        out += CANON.get(w, [w])
    return out


def fold(w):
    """A word with repeated letters folded, case and punctuation aside ("Weee" = "We")."""
    return re.sub(r'(.)\1+', r'\1', re.sub(r"[^a-z']", '', (w or '').lower().replace('’', "'")))


def is_heard_as(kind, word, heard):
    """'hesitation': the word and only hesitation sounds were heard; 'plain': exactly the words."""
    got = [fold(w) for w in re.findall(r"[A-Za-z']+", (heard or '').replace('’', "'")) if fold(w)]
    want = [fold(w) for w in re.findall(r"[A-Za-z']+", word or '')]
    if kind == 'hesitation': got = [g for g in got if g not in HESITATIONS]
    return got == want


def has_hesitation(heard):
    return any(fold(w) in HESITATIONS for w in re.findall(r"[A-Za-z']+", (heard or '').replace('’', "'")))


# -- audio ------------------------------------------------------------------------------------------------------------------------

def without_silence(x):
    """A take without its silence: from one 20 ms frame before the first frame above RMS 0.01 to 100 ms after the last one."""
    x = np.asarray(x, np.float32)
    env = np.array([np.sqrt(np.mean(x[i:i + 480] ** 2)) for i in range(0, len(x) - 479, 480)])
    v = np.where(env > 0.01)[0]
    return x[max(0, v[0] - 1) * 480:(v[-1] + 5) * 480] if len(v) else x


def fade_out(x, ms=FADE_OUT_MS):
    x = np.array(x, np.float32)
    n = min(len(x), SAMPLE_RATE_HZ * ms // 1000)
    if n: x[-n:] *= np.linspace(1, 0, n)
    return x


def to_pcm16(x):
    return (np.clip(np.asarray(x, np.float32), -1, 1) * 32767).astype(np.int16)


def get_frame_levels_db(x):
    x = np.asarray(x, np.float64)
    n = -(-len(x) // FRAME)
    if n == 0: return np.zeros(0)
    e = np.sqrt(np.mean(np.pad(x, (0, n * FRAME - len(x))).reshape(n, FRAME) ** 2, axis=1))
    return 20 * np.log10(np.maximum(e, 1e-10))


def find_quiet_runs(db, start, min_frames):
    out, i, n = [], start, len(db)
    while i < n:
        if db[i] <= RELEASE_DB:
            j = i
            while j < n and db[j] <= RELEASE_DB: j += 1
            if j - i >= min_frames or j == n: out.append((i, j))
            i = j
        else: i += 1
    return out


def find_prefix_end_time(word_times, prefix):
    """Where the recognizer's word timing ([(text, start_s, end_s)]) says the prefix's last word ends: (end_s, next_start_s,
    None), or (None, None, why) when its first words are not the prefix's."""
    want, got, i = get_normalized_heard_words(prefix), [], 0
    while i < len(word_times) and len(got) < len(want):
        got += get_normalized_heard_words(word_times[i][0]); i += 1
    if got != want: return None, None, f'heard {" ".join(got)!r} at the start, not {" ".join(want)!r}'
    end = word_times[i - 1][2] if word_times[i - 1][2] is not None else word_times[i - 1][1]
    nxt = word_times[i][1] if i < len(word_times) else None
    return (float(end) if end is not None else None), (float(nxt) if nxt is not None else None), None


def find_cut(audio, hint_s=None, min_pause_ms=CUT_MIN_PAUSE_MS, tail_ms=TAIL_MS):
    """Where to cut the prefix out of a longer take. Start: the first frame above -50 dBFS. End: the quiet run (>= 30 ms)
    nearest hint_s (within 0.25 s), or without a hint the first run as long as the pause gate; the clip ends at the run's
    start plus tail_ms, never past the next onset. Gates: pause >= min_pause_ms (unless the take ends there), clip 0.25-2 s.
    Returns dict(ok, reason, start, end, clip_ms, pause_ms, boundary, ended)."""
    x = np.asarray(audio, np.float32)
    db = get_frame_levels_db(x)
    out = dict(ok=False, reason='', start=None, end=None, clip_ms=None, pause_ms=None,
               boundary='recognizer' if hint_s is not None else 'energy', ended=False)
    loud = np.flatnonzero(db > RELEASE_DB)
    if not len(loud): return dict(out, reason='no speech')
    on = int(loud[0])
    runs = [r for r in find_quiet_runs(db, on, max(1, GAP_MIN_MS // 10)) if r[0] > on]
    if hint_s is not None:
        h = hint_s * 100
        def dist(r): return 0.0 if r[0] <= h <= r[1] else min(abs(h - r[0]), abs(h - r[1]))
        near = [r for r in runs if dist(r) <= HINT_WINDOW_S * 100]
        if not near: return dict(out, reason=f'no gap within {int(HINT_WINDOW_S * 1000)} ms of the end heard ({hint_s:.2f} s)')
        run = min(near, key=dist)
    else:
        long = [r for r in runs if (r[1] - r[0]) * 10 >= min_pause_ms or r[1] == len(db)]
        if not long: return dict(out, reason=f'no pause of {min_pause_ms} ms after the prefix')
        run = long[0]
    rel, nxt = run
    ended = nxt == len(db)
    pause_ms = (min(len(x), nxt * FRAME) - rel * FRAME) * 1000 // SAMPLE_RATE_HZ
    start, end = on * FRAME, min(rel * FRAME + SAMPLE_RATE_HZ * tail_ms // 1000, min(len(x), nxt * FRAME))
    out.update(start=start, end=end, clip_ms=round((end - start) * 1000 / SAMPLE_RATE_HZ), pause_ms=int(pause_ms), ended=ended)
    if pause_ms < min_pause_ms and not ended: return dict(out, reason=f'pause {pause_ms} ms after the prefix, under {min_pause_ms}')
    if not MIN_CLIP_S <= (end - start) / SAMPLE_RATE_HZ <= MAX_CLIP_S:
        return dict(out, reason=f'clip {out["clip_ms"]} ms, outside {int(MIN_CLIP_S * 1000)}-{int(MAX_CLIP_S * 1000)}')
    return dict(out, ok=True, reason='cut')


def cut_from(audio, prefix, words_at, transcribe, min_pause_ms=CUT_MIN_PAUSE_MS):
    """Cut prefix from a take of it followed by more speech. Returns (pcm16 or None, info)."""
    x = np.asarray(audio, np.float32)
    loud = np.flatnonzero(get_frame_levels_db(x) > RELEASE_DB)
    if not len(loud): return None, dict(reason='no speech')
    head_end = min(len(x), int(loud[0]) * FRAME + int(HEAD_S * SAMPLE_RATE_HZ))
    wt = words_at(x[:head_end])
    hint, _, why = find_prefix_end_time(wt, prefix) if wt else (None, None, 'no word timing')
    c = find_cut(x, hint, min_pause_ms)
    info = dict(pause_ms=c['pause_ms'], clip_ms=c['clip_ms'], boundary=c['boundary'], ended=c['ended'], timing_note=why)
    if not c['ok']: return None, dict(info, reason=c['reason'])
    pcm = to_pcm16(fade_out(x[c['start']:c['end']]))
    heard = transcribe(pcm.astype(np.float32) / 32768)
    if get_normalized_heard_words(heard) != get_normalized_heard_words(prefix): return None, dict(info, reason=f'heard {heard!r}, not {prefix!r}', heard=heard)
    return pcm, dict(info, reason='verified', heard=heard)


# -- the three kinds of take ------------------------------------------------------------------------------------------------------

def render_whole(text, say, transcribe16, seeds=WHOLE_SEEDS):
    """(pcm16 or None, info). transcribe16(pcm16 at 16 kHz) -> text, as the test run's server checked whole takes."""
    n_words = len(re.findall(r"[A-Za-z']+", text))
    spoken = text[:-1] + '.' if text.endswith(',') else text      # a final comma invites the model to keep talking
    tries = []
    for seed in seeds:
        x = without_silence(say(spoken, seed))
        heard = transcribe16(x)
        fits = len(x) / SAMPLE_RATE_HZ <= 0.6 + 0.4 * n_words
        ok = fits and get_heard_words(heard) == get_heard_words(text)
        tries.append(dict(seed=seed, seconds=round(len(x) / SAMPLE_RATE_HZ, 2), heard=heard, ok=ok))
        if ok: return to_pcm16(fade_out(x)), dict(seed=seed, heard=heard, tries=tries)
    return None, dict(tries=tries)


def render_cut(text, carriers, say, words_at, transcribe, tries=CUT_TRIES):
    """(pcm16 or None, info): carriers in order, then the next seed, from seed 7."""
    attempts = []
    for i in range(tries):
        carrier, seed = carriers[i % len(carriers)], 7 + i // len(carriers)
        pcm, info = cut_from(say(f'{text} {carrier}', seed), text, words_at, transcribe)
        if pcm is not None and info.get('ended'):
            pcm, info = None, dict(info, reason='the take ended after the prefix: the carrier was not said')
        attempts.append(dict(carrier=carrier, seed=seed, reason=info['reason']))
        if pcm is not None: return pcm, dict(info, carrier=carrier, seed=seed, attempts=attempts)
    return None, dict(attempts=attempts)


def render_first_word(word, form, seed, say, transcribe, transcribe_prompted, seconds=None, spare=True):
    """(pcm16 or None, info) for "word + hesitation". seconds: an allowed length window, when the word has one."""
    tries = []
    for sd in ((seed,) + SPARE_SEEDS) if spare else (seed,):
        x = without_silence(say(form, sd))
        heard = transcribe(x)
        ok = is_heard_as('hesitation', word, heard)
        if ok and not has_hesitation(heard):
            second = transcribe_prompted(x)
            ok, heard = is_heard_as('hesitation', word, second) and has_hesitation(second), f'{heard} / prompted: {second}'
        if ok and seconds and not seconds[0] <= len(x) / SAMPLE_RATE_HZ <= seconds[1]: ok = False
        tries.append(dict(seed=sd, seconds=round(len(x) / SAMPLE_RATE_HZ, 2), heard=heard, ok=ok))
        if ok: return to_pcm16(fade_out(x)), dict(seed=sd, heard=heard, tries=tries)
    return None, dict(tries=tries)


def render_plain(text, seed, say, transcribe):
    """(pcm16 or None, info) for a content phrase said as written."""
    tries = []
    for sd in (seed,) + SPARE_SEEDS:
        x = without_silence(say(text, sd))
        heard = transcribe(x)
        ok = is_heard_as('plain', text, heard)
        tries.append(dict(seed=sd, seconds=round(len(x) / SAMPLE_RATE_HZ, 2), heard=heard, ok=ok))
        if ok: return to_pcm16(fade_out(x)), dict(seed=sd, heard=heard, tries=tries)
    return None, dict(tries=tries)
