"""A short call through OPP on MiniCPM-o, to check the adapter on a GPU. No dataset needed.

    OPP_VOICE=/path/to/ref_en_dlc_1.wav python opp_minicpmo/smoke_call.py OUT_DIR [--seed 900041100] [--lines FILE]

The caller's lines (languages/en_US/domains/booking/caller_lines.txt, or one per line in FILE) are spoken by the model itself, before the call, then heard in
1 s chunks as the test run fed caller audio. Each turn runs steps 1 to 3 (opp.turn) with the catalog's clips that are on
disk (render them first: opp_minicpmo/render_clips.py). The call runs twice from the same seed, OPP on and OPP off (the baseline).

Checked per turn, and counted in OUT_DIR/report.json:
  read_rolled_back   the context is as long after step 1 as before it
  starts_as_read     when a clip played and step 1 read past it, the response heard starts with the text step 1 read
  outcome            'ok', 'prefix_only' or 'empty' (resume.live_voice); an exception fails the run
Each turn's audio, as the caller hears it (clip, then the live voice, both at the configured speech speed), is written to
OUT_DIR/<condition>/turnNN.wav for listening. Exit status 0 when every check passes."""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from opp import catalog as cat, resume, select as sel, speed, turn  # noqa: E402
from opp_minicpmo import config  # noqa: E402

CALLER = config.CALLER_LINES      # languages/en_US/domains/booking/caller_lines.txt


def caller_audio(adapter, lines, seed):
    """Each line said by the model (teacher-forced), at 16 kHz int16. Rendered before the call: rendering resets the session."""
    import librosa
    out = []
    for i, line in enumerate(lines):
        x = adapter.say(line, seed + i, max_new_tokens=120)
        out.append((np.clip(librosa.resample(x, orig_sr=24000, target_sr=16000), -1, 1) * 32767).astype(np.int16))
    return out


def run_call(adapter, catalog, audio, cfg, seed, out_dir):
    adapter.new_call('smoke')
    call, rotation, rows = turn.Call(), cat.Rotation(), []
    for t, pcm in enumerate(audio, 1):
        for k in range(0, len(pcm), 16000):
            chunk = pcm[k:k + 16000]
            adapter.hear(np.pad(chunk, (0, 16000 - len(chunk))), last=k + 16000 >= len(pcm))
        n0 = adapter.context_length()
        t0 = time.perf_counter()
        plan = turn.plan_turn(adapter, catalog, rotation, call, seed=seed + t, cfg=cfg)
        ms_plan = (time.perf_counter() - t0) * 1000
        rolled_back = adapter.context_length() == n0
        heard = []
        s = plan.selection
        if s.clip is not None:
            import soundfile as sf
            clip = sf.read(catalog.clip_path(s.clip), dtype='int16')[0]
            heard.append(speed.stretch_pcm16(clip, config.VOICE['speech_speed']).astype(np.float32) / 32768)
        stretch = speed.Stretcher(config.VOICE['speech_speed'])
        outcome, said = turn.speak(adapter, plan, call, on_audio=lambda a, txt: heard.append(stretch.feed(a)), seed=seed + t)
        heard.append(stretch.finish())
        check = None
        if s.form != sel.NONE and resume.words_after(plan.read.get('text', ''), s.played):
            check = resume.starts_as_read(plan.read['text'], said)
        x = np.concatenate([h for h in heard if len(h)]) if any(len(h) for h in heard) else np.zeros(0, np.float32)
        import soundfile as sf
        (out_dir / f'turn{t:02d}.wav').parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_dir / f'turn{t:02d}.wav', x, 24000, subtype='PCM_16')
        rows.append(dict(turn=t, read=plan.read.get('text'), read_tokens=len(plan.read.get('ids', [])), ms_plan=round(ms_plan, 1),
                         form=s.form, played=s.played, reason=s.reason, forced=len(plan.forced_ids), outcome=outcome,
                         response=said, read_rolled_back=rolled_back, starts_as_read=check, seconds=round(len(x) / 24000, 2)))
        print(json.dumps(rows[-1]), flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out', type=pathlib.Path)
    ap.add_argument('--seed', type=int, default=900041100)
    ap.add_argument('--lines', type=pathlib.Path)
    ap.add_argument('--catalog', default=str(config.CATALOG))
    ap.add_argument('--clips', default=str(config.CLIPS))
    a = ap.parse_args(argv)
    from opp_minicpmo.adapter import MiniCPMo
    lines = a.lines.read_text().splitlines() if a.lines else CALLER
    catalog = cat.load(a.catalog, clips=a.clips, on_disk=True)
    print(f'catalog: {len(catalog.prefixes)} prefixes and {sum(map(len, catalog.first_words.values()))} first-word clips on disk')
    adapter = MiniCPMo()
    audio = caller_audio(adapter, [l for l in lines if l.strip()], a.seed)
    report = {}
    for name, cfg in (('opp', config.OPP), ('baseline', config.BASELINE)):
        report[name] = run_call(adapter, catalog, audio, cfg, a.seed, a.out / name)
    rows = report['opp']
    fails = [r['turn'] for r in rows if not r['read_rolled_back'] or r['starts_as_read'] is False]
    summary = dict(turns=len(rows), forms={f: sum(r['form'] == f for r in rows) for f in {r['form'] for r in rows}},
                   outcomes={o: sum(r['outcome'] == o for r in rows) for o in {r['outcome'] for r in rows}},
                   starts_as_read_checked=sum(r['starts_as_read'] is not None for r in rows), failed_turns=fails)
    json.dump(dict(summary=summary, **report), open(a.out / 'report.json', 'w'), indent=1)
    print(json.dumps(summary))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
