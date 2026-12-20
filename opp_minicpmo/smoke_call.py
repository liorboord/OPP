"""A short call through OPP on MiniCPM-o, to check the adapter on a GPU. No dataset needed.

    OPP_VOICE=/path/to/ref_en_dlc_1.wav python opp_minicpmo/smoke_call.py OUT_DIR [--seed 900041100] [--lines FILE]

The caller's lines (languages/en_US/domains/booking/caller_lines.txt, or one per line in FILE) are spoken by the model itself, before the call, then heard in
1 s chunks as the test run fed caller audio. Each turn runs steps 1 to 3 (opp.response) with the catalog's clips that are on
disk (render them first: opp_minicpmo/render_clips.py). The call runs twice from the same seed, OPP on and OPP off (the baseline).

Checked per turn, and counted in OUT_DIR/report.json:
  read_rolled_back   the context is as long after step 1 as before it
  is_response_consistent     when a clip played and step 1 read past it, the response heard starts with the text step 1 read
  outcome            'ok', 'prefix_only' or 'empty' (continuation.stream_live_audio); an exception fails the run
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
from opp import catalog as cat, continuation, clip_selection, speech_speed, response  # noqa: E402
from opp_minicpmo import config  # noqa: E402

CALLER = config.CALLER_LINES      # languages/en_US/domains/booking/caller_lines.txt


def caller_audio(adapter, lines, seed):
    """Each line said by the model (teacher-forced), at 16 kHz int16. Rendered before the call: rendering resets the session."""
    import librosa
    out = []
    for i, line in enumerate(lines):
        x = adapter.generate_audio_from_text(line, seed + i, max_new_tokens=120)
        out.append((np.clip(librosa.resample(x, orig_sr=24000, target_sr=16000), -1, 1) * 32767).astype(np.int16))
    return out


def run_call(adapter, catalog, audio, cfg, seed, out_dir):
    adapter.init_call('smoke')
    call_state, rotation, rows = response.CallState(), cat.ClipRotation(), []
    for t, pcm in enumerate(audio, 1):
        for k in range(0, len(pcm), 16000):
            chunk = pcm[k:k + 16000]
            adapter.add_audio_chunk(np.pad(chunk, (0, 16000 - len(chunk))), last=k + 16000 >= len(pcm))
        n0 = adapter.get_context_length()
        t0 = time.perf_counter()
        agent_turn = response.create_agent_turn_state(adapter, catalog, rotation, call_state, seed=seed + t, cfg=cfg)
        ms_plan = (time.perf_counter() - t0) * 1000
        rolled_back = adapter.get_context_length() == n0
        heard = []
        s, read = agent_turn.clip_selection, agent_turn.initial_decoding_result
        if s.clip is not None:
            import soundfile as sf
            clip = sf.read(catalog.get_clip_path(s.clip), dtype='int16')[0]
            heard.append(speech_speed.stretch_pcm16(clip, config.VOICE['speech_speed']).astype(np.float32) / 32768)
        stretch = speech_speed.SpeechStretcher(config.VOICE['speech_speed'])
        outcome, said = response.stream_response(adapter, agent_turn, call_state, on_audio=lambda a, txt: heard.append(stretch.process_audio_chunk(a)), seed=seed + t)
        heard.append(stretch.flush())
        check = None
        if s.selection_type != clip_selection.NONE and continuation.get_continuation_words(read.text, s.matched_text):
            check = continuation.is_response_consistent(read.text, said)
        x = np.concatenate([h for h in heard if len(h)]) if any(len(h) for h in heard) else np.zeros(0, np.float32)
        import soundfile as sf
        (out_dir / f'turn{t:02d}.wav').parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_dir / f'turn{t:02d}.wav', x, 24000, subtype='PCM_16')
        rows.append(dict(turn=t, read=read.text if read else None, read_tokens=len(read.token_ids) if read else 0, ms_plan=round(ms_plan, 1),
                         form=s.selection_type, played=s.matched_text, reason=s.selection_reason, forced=len(agent_turn.forced_token_ids), outcome=outcome,
                         response=said, read_rolled_back=rolled_back, is_response_consistent=check, seconds=round(len(x) / 24000, 2)))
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
    from opp_minicpmo.adapter import MiniCPMoAdapter
    lines = a.lines.read_text().splitlines() if a.lines else CALLER
    catalog = cat.load_catalog(a.catalog, clips=a.clips, on_disk=True)
    print(f'catalog: {len(catalog.prefixes)} prefixes and {sum(map(len, catalog.first_words.values()))} first-word clips on disk')
    adapter = MiniCPMoAdapter()
    audio = caller_audio(adapter, [l for l in lines if l.strip()], a.seed)
    report = {}
    for name, cfg in (('opp', config.OPP), ('baseline', config.BASELINE)):
        report[name] = run_call(adapter, catalog, audio, cfg, a.seed, a.out / name)
    rows = report['opp']
    fails = [r['turn'] for r in rows if not r['read_rolled_back'] or r['is_response_consistent'] is False]
    summary = dict(turns=len(rows), forms={f: sum(r['form'] == f for r in rows) for f in {r['form'] for r in rows}},
                   outcomes={o: sum(r['outcome'] == o for r in rows) for o in {r['outcome'] for r in rows}},
                   starts_as_read_checked=sum(r['is_response_consistent'] is not None for r in rows), failed_turns=fails)
    json.dump(dict(summary=summary, **report), open(a.out / 'report.json', 'w'), indent=1)
    print(json.dumps(summary))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
