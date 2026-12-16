"""opp_stepaudio2: telling text from audio in Step-Audio 2's interleaved stream, reading text through it, interleaving a clip's
tokens, chunking the live voice, the sampler and its rollback, and the configuration. No model; torch only where marked."""
import pathlib

import pytest

from opp import reader
from opp_stepaudio2 import stream as S

A = S.AUDIO_0
WORDS = {10: 'Sure', 11: ',', 12: ' I', 13: ' can', 14: ' help'}


def test_kinds():
    assert S.kind(10) == S.TEXT and S.kind(A) == S.AUDIO and S.kind(A + S.N_AUDIO - 1) == S.AUDIO
    assert S.kind(S.EOT) == S.END and S.kind(S.TTS_PAD) == S.MARKER and S.kind(S.TTS_START) == S.MARKER


def test_text_audio_and_upto_text():
    seq = [10, 11, A + 5, A + 6, 12, A + 7, S.TTS_PAD, 13]
    assert S.text_ids(seq) == [10, 11, 12, 13] and S.audio_codes(seq) == [5, 6, 7]
    assert S.upto_text(seq, 2) == [10, 11] and S.upto_text(seq, 3) == [10, 11, A + 5, A + 6, 12]
    assert S.upto_text(seq, 0) == []
    with pytest.raises(ValueError): S.upto_text(seq, 5)


def test_runs():
    seq = [10, 11, A, A, A, 12, S.TTS_PAD, S.TTS_PAD, A, S.EOT]
    assert S.runs(seq) == [('text', 2), ('audio', 3), ('text', 1), ('tts_pad', 2), ('audio', 1), ('end', 1)]


def test_next_text_feeds_audio_and_stops_at_text_or_end():
    out = iter([A + 1, A + 2, S.TTS_PAD, 12, A + 3, S.EOT])
    fed = []
    i, skipped = S.next_text(lambda: next(out), fed.append)
    assert i == 12 and skipped == [A + 1, A + 2, S.TTS_PAD] and fed == skipped
    i, skipped = S.next_text(lambda: next(out), fed.append)
    assert i == S.EOT and skipped == [A + 3]
    assert S.next_text(lambda: A, fed.append, limit=3) == (S.EOT, [A, A, A])


def test_step_one_reads_only_the_text_through_the_stream():
    """opp.reader drives a step() that hides the audio tokens: it reads 'Sure, I' and stops, as for any model."""
    model = iter([10, 11, A + 1, A + 2, 12, A + 3, 13, A + 4, 14])
    context = []

    def step(ids):
        if ids is not None: context.extend(ids)
        i, skipped = S.next_text(lambda: next(model), context.append)
        return i

    r = reader.read_start(step, lambda ids: ''.join(WORDS[i] for i in ids), {S.EOT})
    assert r['text'] == 'Sure, I' and r['closed']
    assert context == [10, 11, A + 1, A + 2]            # the last text token read is returned, not yet fed


def test_clip_tokens_interleave_in_the_models_pattern():
    from opp_stepaudio2.clip_tokens import interleave, words
    seq, t, c = interleave([10, 11, 12], list(range(9)))
    assert seq == [10, A, A + 1, A + 2, A + 3, 11, A + 4, A + 5, A + 6, A + 7] and t == [12] and c == [8]
    assert words("You're welcome!") == ["you're", 'welcome']


def test_interleave_stops_when_either_runs_out():
    from opp_stepaudio2.session import interleave
    assert interleave([10, 11], list(range(20))) == ([10, A, A + 1, A + 2, A + 3, 11, A + 4, A + 5, A + 6, A + 7], [],
                                                     list(range(8, 20)))
    assert interleave([10, 11], [0, 1, 2]) == ([], [10, 11], [0, 1, 2])
    assert S.runs(interleave(list(range(10, 15)), list(range(20)))[0]) == [('text', 1), ('audio', 4)] * 5


def test_the_chunker_cuts_as_the_models_streaming_example():
    """25 new codes plus 3 of look-ahead per chunk; the next chunk starts with the look-ahead; the rest goes last."""
    c = S.Chunker(25, 3)
    out = [p for code in range(60) for p in c.feed(code)]
    assert out == [list(range(0, 28)), list(range(25, 53))]
    assert c.finish() == list(range(50, 60)) and c.finish() is None
    assert S.Chunker(25, 3).finish() is None


# -- the sampler and the rollback of session.Session (torch on a CPU, no model) --------------------------------------------------

class Cache:
    def __init__(self): self.n = 0
    def crop(self, n): self.n = min(self.n, n)
    def get_seq_length(self): return self.n


def session(logits, ids=()):
    torch = pytest.importorskip('torch')
    from opp_stepaudio2 import config
    from opp_stepaudio2.session import Session
    s = Session.__new__(Session)
    s.torch, s.sampling, s.cache = torch, config.SAMPLING, Cache()
    s.ids, s.logits = list(ids), torch.tensor(logits, dtype=torch.float32)
    s.cache.n = len(s.ids)
    return s, torch


def test_back_returns_to_the_mark_with_its_logits():
    s, torch = session([0.0, 1.0, 2.0], ids=[5, 6])
    m = s.mark()
    s.ids += [7, 8]; s.cache.n = 4; s.logits[:] = 9
    s.back(m)
    assert s.ids == [5, 6] and s.length() == 2 and s.logits.tolist() == [0.0, 1.0, 2.0]


def test_the_sampler_is_seeded_and_penalises_the_context():
    s, torch = session([0.0] * 60 + [10.0, 10.0], ids=[1])
    draws = lambda: [s.sample(torch.Generator().manual_seed(k)) for k in range(20)]
    assert draws() == draws() and set(draws()) == {60, 61}     # seeded; top-p 0.9 keeps only the two likeliest
    s.ids = [60]                                                # an id in the context is penalised (10 / 1.05)
    assert sum(t == 61 for t in draws()) > 10
    s.sampling = dict(s.sampling, repetition_penalty=100.0)
    assert set(draws()) == {61}


def test_the_configuration_samples_as_the_feasibility_runs_did():
    from opp_stepaudio2 import config, feasibility
    assert {k: config.SAMPLING[k] for k in feasibility.SAMPLING} == feasibility.SAMPLING
    assert feasibility.REVISION == config.MODEL['revision']
    sh = (pathlib.Path(__file__).resolve().parent.parent / 'opp_stepaudio2' / 'setup_gpu.sh').read_text()
    assert f"REVISION={config.MODEL['revision']}" in sh and f"CODE_COMMIT={config.CODE['commit']}" in sh


def test_the_adapter_imports_without_torch():
    import subprocess
    import sys
    root = pathlib.Path(__file__).resolve().parent.parent
    code = ('import sys, opp_stepaudio2.adapter, opp_stepaudio2.smoke_call, opp_stepaudio2.render_clips; '
            'print(sorted(m for m in sys.modules if m.split(".")[0] in ("torch", "transformers")))')
    out = subprocess.run([sys.executable, '-c', code], cwd=root, capture_output=True, text=True, check=True).stdout
    assert out.strip() == '[]'


def test_said_again_counts_as_feasibility_run_two():
    from opp_stepaudio2.smoke_call import said_again
    assert said_again('Sure,', 'Sure, I can help.') and said_again('Okay, so', 'So we have a room.')
    assert not said_again('Sure,', 'I can help with that.') and not said_again(None, 'Sure.') and not said_again('Sure,', '')
