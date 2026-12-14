"""Rendering an implementation's clips of a prefix catalog, for any model with Adapter.say: the loop each implementation's
render_clips.py runs (opp_minicpmo/, opp_stepaudio2/). The rules of a take are opp/clips.py's; this module walks the
implementation's clips file (e.g. opp_minicpmo/clips.json), renders each clip as the file says (seed, carrier), checks it with
the recognizer, writes it beside the clips file and reports per clip what happened.

    report = render_catalog(say, Whisper(language, hesitation_prompt), catalog_path, clips_path)

The model and the recognizer are passed in (say, and an object with text, text_via_pcm16, text_prompted and word_times), so the
loop is tested without a GPU. Whisper is the recognizer the paper's test run used; it needs transformers, torch and a CUDA GPU,
imported only when one is made."""
import hashlib
import json
import pathlib

import numpy as np

from opp import clips as takes

SR = 24000                                  # what say returns and the clips are written at
SR_ASR = 16000
WHISPER = 'openai/whisper-large-v3-turbo'


class Whisper:
    """The recognizer the test run checked clips with, called as its server called it. language: Whisper's language code;
    hesitation_prompt: text written in hesitations, for the second pass on a first-word clip (opp/clips.py,
    render_first_word). Both come from the implementation's language file."""

    def __init__(self, language, hesitation_prompt, model=WHISPER):
        import torch
        from transformers import pipeline
        self.language, self.hesitation_prompt = language, hesitation_prompt
        self.asr = pipeline('automatic-speech-recognition', model=model, torch_dtype=torch.float16, device='cuda')

    @staticmethod
    def to16k(x24):
        import librosa
        return librosa.resample(np.asarray(x24, np.float32), orig_sr=SR, target_sr=SR_ASR)

    def text(self, x24):
        return self.asr(self.to16k(x24), generate_kwargs={'language': self.language})['text'].strip()

    def text_via_pcm16(self, x24):
        """Whole clips were checked on 16-bit audio."""
        pcm = (self.to16k(x24) * 32767).astype(np.int16)
        return self.asr(pcm.astype(np.float32) / 32768, generate_kwargs={'language': self.language})['text'].strip()

    def text_prompted(self, x24):
        p = self.hesitation_prompt
        ids = self.asr.tokenizer.get_prompt_ids(p, return_tensors='pt').to(self.asr.device)
        t = self.asr(self.to16k(x24), generate_kwargs={'language': self.language, 'prompt_ids': ids})['text'].strip()
        return t[len(p):].strip() if t.startswith(p) else t

    def word_times(self, x24):
        out = self.asr(self.to16k(x24), return_timestamps='word', generate_kwargs={'language': self.language})
        return [(c['text'].strip(), (c.get('timestamp') or (None, None))[0], (c.get('timestamp') or (None, None))[1])
                for c in out.get('chunks') or []]


def jobs(catalog, clips):
    """(clip entry, kind, text, first word or None) for every clip: the kind from the domain's catalog, the file and how to
    render it from the clips file (prefixes by text, first-word clips by word and position)."""
    kinds = {p['text']: p['kind'] for p in catalog['prefixes']}
    for p in clips['prefixes']:
        yield p, kinds[p['text']], p['text'], None
    for word, cs in clips['first_words'].items():
        for c in cs:
            yield c, 'first_word', c['form'], word


def render_one(kind, text, word, r, say, w):
    """One clip by its kind's rule (opp/clips.py), with the seed and carriers r (the entry's `render`) records."""
    if kind == 'whole':
        seeds = takes.WHOLE_SEEDS if r.get('seed') is None else (r['seed'],) + tuple(s for s in takes.WHOLE_SEEDS if s != r['seed'])
        return takes.render_whole(text, say, w.text_via_pcm16, seeds)
    if kind == 'cut' or (kind == 'phrase' and r.get('carrier')):
        carriers = [r['carrier']] + [c for c in r['carriers'] if c != r['carrier']]
        return takes.render_cut(text, carriers, say, w.word_times, w.text)
    if kind == 'phrase':
        return takes.render_plain(text, r['seed'], say, w.text)
    return takes.render_first_word(word, text, r['seed'], say, w.text, w.text_prompted)


def write_pcm16(path, pcm):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, pcm, SR, subtype='PCM_16')


def render_catalog(say, w, catalog_path, clips_path, only=None, force=False, write=write_pcm16, log=print):
    """Render every clip of clips_path not yet on disk (all of them with force; only: these texts alone). Each is written to
    the clips file's directory + its `clip` path, int16 at 24 kHz. Returns the report: one row per clip tried, with
    `identical` when the file is byte for byte the one the clips file names by sha256."""
    catalog, clips = json.loads(pathlib.Path(catalog_path).read_text()), json.loads(pathlib.Path(clips_path).read_text())
    root = pathlib.Path(clips_path).resolve().parent
    report = []
    for entry, kind, text, word in jobs(catalog, clips):
        if only and text not in only: continue
        out = root / entry['clip']
        if out.exists() and not force: continue
        pcm, info = render_one(kind, text, word, entry.get('render') or {}, say, w)
        row = dict(text=text, kind=kind, clip=entry['clip'], ok=pcm is not None, **info)
        if pcm is not None:
            write(out, pcm)
            data = out.read_bytes() if out.exists() else b''
            row.update(sha256=hashlib.sha256(data).hexdigest(), seconds=round(len(pcm) / SR, 2),
                       identical=bool(entry.get('sha256')) and hashlib.sha256(data).hexdigest() == entry.get('sha256'))
        report.append(row)
        log(f"{'ok  ' if pcm is not None else 'FAIL'} {kind:10s} {text!r}: {info.get('reason', '')} seed {info.get('seed')} "
            f"heard {info.get('heard')!r}" + (' (identical)' if row.get('identical') else ''))
    return report


def record(clips_path, report):
    """Write what a render made into the clips file: each rendered clip's sha256 and length, and the seed (and carrier) that
    passed, so the file names the takes that play. Used for an implementation's first recording of a catalog."""
    p = pathlib.Path(clips_path)
    clips = json.loads(p.read_text())
    entries = {e['clip']: e for e in clips['prefixes'] + [c for cs in clips['first_words'].values() for c in cs]}
    for row in report:
        if not row['ok']: continue
        e = entries[row['clip']]
        e.update(sha256=row['sha256'], seconds=row['seconds'])
        r = e.setdefault('render', {})
        if row.get('seed') is not None: r['seed'] = row['seed']
        if row.get('carrier'): r['carrier'] = row['carrier']
    p.write_text(json.dumps(clips, indent=1, ensure_ascii=False) + '\n')


def main(argv, *, description, make_say, recognizer, catalog, clips, report):
    """The command line of an implementation's render_clips.py. make_say() loads the model and returns its say;
    recognizer() makes the recognizer (Whisper, with the implementation's language and hesitation prompt)."""
    import argparse
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('--catalog', default=str(catalog))
    ap.add_argument('--clips', default=str(clips))
    ap.add_argument('--only', nargs='*', help='render only these texts (prefix text or first-word form)')
    ap.add_argument('--force', action='store_true', help='render again even if the clip is on disk')
    ap.add_argument('--record', action='store_true', help="write each rendered clip's sha256, length and seed into the clips file")
    ap.add_argument('--report', default=str(report))
    a = ap.parse_args(argv)
    say, w = make_say(), recognizer()
    rows = render_catalog(say, w, a.catalog, a.clips, a.only, a.force, log=lambda s: print(s, flush=True))
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(a.report, 'w'), indent=1)
    if a.record: record(a.clips, rows)
    n_ok, n_same = sum(r['ok'] for r in rows), sum(bool(r.get('identical')) for r in rows)
    print(f'{n_ok} of {len(rows)} rendered, {n_same} identical to the recorded takes; report {a.report}')
    return 0 if n_ok == len(rows) else 1
