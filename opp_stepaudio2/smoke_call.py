"""A short call through OPP on Step-Audio 2 mini, to check the adapter on a GPU. No dataset needed. Not yet run.

    python opp_stepaudio2/smoke_call.py OUT_DIR [--seed 900041100] [--lines FILE] [--caller-text]

The caller's lines (languages/en_US/domains/booking/caller_lines.txt, or one per line in FILE) are spoken by the model itself
before the call, in its default male voice, then heard in 1 s chunks (--caller-text: fed as text instead, as the feasibility
runs did). Each turn runs steps 1 to 3 (opp.turn) with the catalog's clips that are on disk (render them first:
opp_stepaudio2/render_clips.py). The call runs twice from the same seed, OPP on and OPP off (the baseline).

Checked per turn, and counted in OUT_DIR/report.json, as opp_minicpmo/smoke_call.py does:
  read_rolled_back   the context is as long after step 1 as before it
  starts_as_read     when a clip played and step 1 read past it, the response heard starts with the text step 1 read
  outcome            'ok', 'prefix_only' or 'empty' (resume.live_voice); an exception fails the run
and one more, which this model needs (the played words enter its context as speech, feasibility run 2):
  said_again         when a clip played, Whisper hears the live voice alone say the played words again
Each turn's audio, as the caller hears it (clip, then the live voice), is written to OUT_DIR/<condition>/turnNN.wav for
listening, and the live voice alone to turnNN_live.wav. Exit status 0 when every check passes."""
import argparse
import json
import pathlib
import re
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from opp import catalog as cat, render, resume, select as sel, speed, turn  # noqa: E402
from opp_stepaudio2 import config  # noqa: E402

CALLER = config.CALLER_LINES      # languages/en_US/domains/booking/caller_lines.txt
SR = 24000


def words(text):
    return re.findall(r"[a-z0-9']+", (text or '').lower().replace('’', "'"))


def said_again(played, heard):
    """The live voice (heard: its transcript) starts by saying the played words again, all of them or the last one, as
    feasibility run 2 counted it."""
    pw, hw = words(played), words(heard)
    return bool(pw) and (hw[:len(pw)] == pw or (len(hw) > 0 and hw[0] == pw[-1]))


def caller_audio(adapter, lines, seed, voice=None):
    """Each line said by the model, at 16 kHz int16. A context of its own: the call is not touched."""
    import librosa
    out = []
    for i, line in enumerate(lines):
        x = adapter.say(line, seed + i, voice=voice)
        out.append((np.clip(librosa.resample(x, orig_sr=SR, target_sr=16000), -1, 1) * 32767).astype(np.int16))
    return out


def run_call(adapter, catalog, caller, cfg, seed, out_dir, transcribe):
    """caller: per turn, int16 16 kHz audio or a text line. transcribe(x24) -> text, for the live voice."""
    import soundfile as sf
    adapter.new_call('smoke')
    call, rotation, rows = turn.Call(), cat.Rotation(), []
    out_dir.mkdir(parents=True, exist_ok=True)
    for t, line in enumerate(caller, 1):
        if isinstance(line, str): adapter.hear_text(line)
        else:
            for k in range(0, len(line), 16000):
                chunk = line[k:k + 16000]
                adapter.hear(np.pad(chunk, (0, 16000 - len(chunk))), last=k + 16000 >= len(line))
        n0 = adapter.context_length()
        t0 = time.perf_counter()
        plan = turn.plan_turn(adapter, catalog, rotation, call, seed=seed + t, cfg=cfg)
        ms_plan = (time.perf_counter() - t0) * 1000
        rolled_back = adapter.context_length() == n0
        s = plan.selection
        clip = []
        if s.clip is not None:
            clip.append(speed.stretch_pcm16(sf.read(catalog.clip_path(s.clip), dtype='int16')[0],
                                            config.VOICE['speech_speed']).astype(np.float32) / 32768)
        live, first = [], []
        stretch = speed.Stretcher(config.VOICE['speech_speed'])
        t1 = time.perf_counter()

        def on_audio(a, txt):
            if not first and len(a): first.append((time.perf_counter() - t1) * 1000)
            live.append(stretch.feed(a))

        outcome, said = turn.speak(adapter, plan, call, on_audio=on_audio, seed=seed + t)
        live.append(stretch.finish())
        check = None
        if s.form != sel.NONE and resume.words_after(plan.read.get('text', ''), s.played):
            check = resume.starts_as_read(plan.read['text'], said)
        y = np.concatenate([a for a in live if len(a)]) if any(len(a) for a in live) else np.zeros(0, np.float32)
        heard_live = transcribe(y) if len(y) else ''
        again = said_again(s.played, heard_live) if s.form != sel.NONE else None
        x = np.concatenate(clip + [y])
        sf.write(out_dir / f'turn{t:02d}.wav', x, SR, subtype='PCM_16')
        sf.write(out_dir / f'turn{t:02d}_live.wav', y, SR, subtype='PCM_16')
        rows.append(dict(turn=t, read=plan.read.get('text'), read_tokens=len(plan.read.get('ids', [])), ms_plan=round(ms_plan, 1),
                         form=s.form, played=s.played, reason=s.reason, forced=len(plan.forced_ids), outcome=outcome,
                         response=said, live_heard=heard_live, said_again=again, read_rolled_back=rolled_back,
                         starts_as_read=check, ms_first_live_audio=round(first[0], 1) if first else None,
                         clip_seconds=round(len(clip[0]) / SR, 2) if clip else None, seconds=round(len(x) / SR, 2)))
        print(json.dumps(rows[-1]), flush=True)
    return rows


def failed(rows):
    return [r['turn'] for r in rows if not r['read_rolled_back'] or r['starts_as_read'] is False or r['said_again']]


def summary(rows):
    return dict(turns=len(rows), forms={f: sum(r['form'] == f for r in rows) for f in {r['form'] for r in rows}},
                outcomes={o: sum(r['outcome'] == o for r in rows) for o in {r['outcome'] for r in rows}},
                starts_as_read_checked=sum(r['starts_as_read'] is not None for r in rows),
                said_again=sum(bool(r['said_again']) for r in rows), failed_turns=failed(rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out', type=pathlib.Path)
    ap.add_argument('--seed', type=int, default=900041100)
    ap.add_argument('--lines', type=pathlib.Path)
    ap.add_argument('--caller-text', action='store_true', help="feed the caller's lines as text, not audio")
    ap.add_argument('--catalog', default=str(config.CATALOG))
    ap.add_argument('--clips', default=str(config.CLIPS))
    a = ap.parse_args(argv)
    from opp_stepaudio2.adapter import StepAudio2
    lines = [l for l in (a.lines.read_text().splitlines() if a.lines else CALLER) if l.strip()]
    catalog = cat.load(a.catalog, clips=a.clips, on_disk=True)
    print(f'catalog: {len(catalog.prefixes)} prefixes and {sum(map(len, catalog.first_words.values()))} first-word clips on disk')
    adapter = StepAudio2.load()
    w = render.Whisper(config.WHISPER_LANGUAGE, config.WHISPER_HESITATION_PROMPT)
    if a.caller_text: caller = lines
    else:
        voice = config.CODE_DIR / config.CALLER_VOICE_FILE
        caller = caller_audio(adapter, lines, a.seed, str(voice) if voice.exists() else None)
    report = {}
    for name, cfg in (('opp', config.OPP), ('baseline', config.BASELINE)):
        report[name] = run_call(adapter, catalog, caller, cfg, a.seed, a.out / name, w.text)
    s = summary(report['opp'])
    json.dump(dict(summary=s, **report), open(a.out / 'report.json', 'w'), indent=1)
    print(json.dumps(s))
    return 1 if s['failed_turns'] else 0


if __name__ == '__main__':
    sys.exit(main())
