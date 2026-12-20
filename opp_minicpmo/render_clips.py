"""Render the booking catalog's clips with your own copy of the model and the reference voice. The clips are not distributed.

    OPP_VOICE=/path/to/ref_en_dlc_1.wav python opp_minicpmo/render_clips.py [--only TEXT ...] [--force]

Each clip in clips.json (this implementation's recording of languages/en_US/domains/booking/catalog.json) is rendered as the test run
rendered it (opp/clip_rendering.py has the rules), with the seed and carrier clips.json records, checked by Whisper large-v3-turbo,
and written to opp_minicpmo/<clip path> (int16, 24 kHz, at the model's own pace: the speech speed is applied when a clip
plays). A clip already on disk is kept unless --force.

GPU inference is not bit-exact across GPUs and library versions, so a rendered clip is a new take of the same words with the
same settings, not the file the test run played; clips.json's sha256 names that file. The report says per clip which seed
passed, what Whisper heard, and whether the file is byte-identical to the test run's. A clip that fails every try is left out
and is never played (opp.catalog.load_catalog(path, on_disk=True) drops clips that are not on disk).

Needs a CUDA GPU and the model's requirements. On one A100-SXM4-80GB the full render took 34 minutes, and 153 of
161 clips passed (2026-12-02)."""
import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from opp import clip_rendering as takes  # noqa: E402
from opp_minicpmo import config  # noqa: E402

ASR_SAMPLE_RATE_HZ = 16000
WHISPER = 'openai/whisper-large-v3-turbo'
LANG = config.WHISPER_LANGUAGE
# Whisper's second pass on a first-word clip is prompted with text written in hesitations, so that it writes them out
# (opp/clip_rendering.py, render_first_word).
HESITATION_PROMPT = config.WHISPER_HESITATION_PROMPT


class Whisper:
    """The recognizer the test run checked clips with, called as its server called it."""

    def __init__(self):
        import torch
        from transformers import pipeline
        self.asr = pipeline('automatic-speech-recognition', model=WHISPER, torch_dtype=torch.float16, device='cuda')

    @staticmethod
    def to16k(x24):
        import librosa
        return librosa.resample(np.asarray(x24, np.float32), orig_sr=24000, target_sr=ASR_SAMPLE_RATE_HZ)

    def text(self, x24):
        return self.asr(self.to16k(x24), generate_kwargs={'language': LANG})['text'].strip()

    def text_via_pcm16(self, x24):
        """Whole clips were checked on 16-bit audio."""
        pcm = (self.to16k(x24) * 32767).astype(np.int16)
        return self.asr(pcm.astype(np.float32) / 32768, generate_kwargs={'language': LANG})['text'].strip()

    def text_prompted(self, x24):
        ids = self.asr.tokenizer.get_prompt_ids(HESITATION_PROMPT, return_tensors='pt').to(self.asr.device)
        t = self.asr(self.to16k(x24), generate_kwargs={'language': LANG, 'prompt_ids': ids})['text'].strip()
        return t[len(HESITATION_PROMPT):].strip() if t.startswith(HESITATION_PROMPT) else t

    def word_times(self, x24):
        out = self.asr(self.to16k(x24), return_timestamps='word', generate_kwargs={'language': LANG})
        return [(c['text'].strip(), (c.get('timestamp') or (None, None))[0], (c.get('timestamp') or (None, None))[1])
                for c in out.get('chunks') or []]


def jobs(catalog, clips):
    """(clip entry, kind, text, first word or None) for every clip: the kind from the domain's catalog, the file and how to
    render it from clips.json (prefixes by text, first-word clips by word and position)."""
    kinds = {p['text']: p['kind'] for p in catalog['prefixes']}
    for p in clips['prefixes']:
        yield p, kinds[p['text']], p['text'], None
    for word, cs in clips['first_words'].items():
        for c in cs:
            yield c, 'first_word', c['form'], word


def render_one(kind, text, word, r, say, w):
    if kind == 'whole':
        seeds = takes.WHOLE_SEEDS if r.get('seed') is None else (r['seed'],) + tuple(s for s in takes.WHOLE_SEEDS if s != r['seed'])
        return takes.render_whole(text, say, w.text_via_pcm16, seeds)
    if kind == 'cut' or (kind == 'phrase' and r.get('carrier')):
        carriers = [r['carrier']] + [c for c in r['carriers'] if c != r['carrier']]
        return takes.render_cut(text, carriers, say, w.word_times, w.text)
    if kind == 'phrase':
        return takes.render_plain(text, r['seed'], say, w.text)
    return takes.render_first_word(word, text, r['seed'], say, w.text, w.text_prompted)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--catalog', default=str(config.CATALOG))
    ap.add_argument('--clips', default=str(config.CLIPS))
    ap.add_argument('--only', nargs='*', help='render only these texts (prefix text or first-word form)')
    ap.add_argument('--force', action='store_true', help='render again even if the clip is on disk')
    ap.add_argument('--report', default=str(HERE / 'clips' / 'render_report.json'))
    a = ap.parse_args(argv)
    import soundfile as sf
    from opp_minicpmo.adapter import MiniCPMoAdapter
    catalog, clips = json.load(open(a.catalog)), json.load(open(a.clips))
    root = pathlib.Path(a.clips).resolve().parent
    model, w = MiniCPMoAdapter(), Whisper()
    report, n_ok, n_same = [], 0, 0
    for entry, kind, text, word in jobs(catalog, clips):
        if a.only and text not in a.only: continue
        out = root / entry['clip']
        if out.exists() and not a.force: continue
        pcm, info = render_one(kind, text, word, entry.get('render') or {}, model.generate_audio_from_text, w)
        row = dict(text=text, kind=kind, clip=entry['clip'], ok=pcm is not None, **info)
        if pcm is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out, pcm, 24000, subtype='PCM_16')
            row['identical'] = hashlib.sha256(out.read_bytes()).hexdigest() == entry.get('sha256')
            n_ok += 1; n_same += row['identical']
        report.append(row)
        print(f"{'ok  ' if pcm is not None else 'FAIL'} {kind:10s} {text!r}: {info.get('reason', '')} seed {info.get('seed')} "
              f"heard {info.get('heard')!r}" + (' (identical)' if row.get('identical') else ''), flush=True)
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(a.report, 'w'), indent=1)
    print(f'{n_ok} of {len(report)} rendered, {n_same} identical to the test run; report {a.report}')
    return 0 if n_ok == len(report) else 1


if __name__ == '__main__':
    sys.exit(main())
