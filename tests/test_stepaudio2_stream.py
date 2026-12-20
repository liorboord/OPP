"""opp_stepaudio2/stream.py: telling text from audio in Step-Audio 2's interleaved stream, and reading text through it."""
import pytest

from opp import token_generation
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
    """opp.token_generation drives a step() that hides the audio tokens: it reads 'Sure, I' and stops, as for any model."""
    model = iter([10, 11, A + 1, A + 2, 12, A + 3, 13, A + 4, 14])
    context = []

    def step(ids):
        if ids is not None: context.extend(ids)
        i, skipped = S.next_text(lambda: next(model), context.append)
        return i

    r = token_generation.generate_text_tokens(step, lambda ids: ''.join(WORDS[i] for i in ids), {S.EOT})
    assert r.text == 'Sure, I' and r.stop_reason is token_generation.DecodingStopReason.UNIT_COMPLETE
    assert context == [10, 11, A + 1, A + 2]            # the last text token read is returned, not yet fed


def test_clip_tokens_interleave_in_the_models_pattern():
    from opp_stepaudio2.clip_tokens import interleave, words
    seq, t, c = interleave([10, 11, 12], list(range(9)))
    assert seq == [10, A, A + 1, A + 2, A + 3, 11, A + 4, A + 5, A + 6, A + 7] and t == [12] and c == [8]
    assert words("You're welcome!") == ["you're", 'welcome']
