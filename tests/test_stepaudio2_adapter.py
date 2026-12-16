"""opp_stepaudio2/adapter.py on a CPU: the adapter's logic with a scripted model, decoder and context (no torch, no GPU).

The stand-ins replace Model, Voice and Session, which need the real model; those are tested only by a GPU run."""
import re

import numpy as np
import pytest

from opp import catalog as C, reader, resume, select as sel, turn
from opp_stepaudio2 import config, stream as S
from opp_stepaudio2.adapter import LEAD, StepAudio2, chat
from opp_stepaudio2.session import interleave

A = S.AUDIO_0
SPECIAL = {'<|BOT|>': S.BOT, '<|EOT|>': S.EOT, '<tts_start>': S.TTS_START}
RESPONSE = 'Sure, I can help with that.'
CLIP = '/clips/Sure.wav'


class Tok:
    """Words with their leading space, punctuation and newlines are text ids (from 10); the template's markers are the
    model's own ids."""

    def __init__(self):
        self.vocab = {}

    def encode(self, text):
        ids = []
        for p in re.findall(r"<\|[A-Z]+\|>|<tts_start>|\n| ?[\w']+|[^\w\s]", text):
            if p in SPECIAL: ids.append(SPECIAL[p]); continue
            ids.append(self.vocab.setdefault(p, 10 + len(self.vocab)))
        return ids

    def decode(self, ids):
        back = {i: p for p, i in self.vocab.items()}
        return ''.join(back[i] for i in ids)


def spoken(text_ids, first_code=100, trail=8):
    """A response as the model writes it: each text token, then 4 audio tokens; then the audio that trails the text."""
    seq, c = [], first_code
    for t in text_ids:
        seq += [t] + [A + c + k for k in range(4)]; c += 4
    return seq + [S.TTS_END] + [A + c + k for k in range(trail)]


class FakeSession:
    """The context as a list; the model's next token is the response's script at the position after the last lead-in."""

    def __init__(self, model):
        self.model, self.ids, self.embeds, self.draws = model, [], [], 0

    def feed(self, ids, embeds=None):
        self.ids += list(ids)
        if embeds is not None: self.embeds.append(embeds)

    def mark(self): return len(self.ids)

    def back(self, n): del self.ids[n:]

    def length(self): return len(self.ids)

    def sample(self, gen):
        self.draws += 1
        p = len(self.ids) - (len(self.ids) - self.ids[::-1].index(S.TTS_START))
        script = self.model.script
        return script[p] if p < len(script) else S.EOT


class FakeModel:
    def __init__(self, response=RESPONSE):
        self.tok = Tok()
        self.script = spoken(self.tok.encode(response))
        self.heard, self.said = [], []

    def encode(self, text): return self.tok.encode(text)

    def decode(self, ids): return self.tok.decode(ids)

    def session(self): return FakeSession(self)

    def generator(self, seed=None): return seed

    def caller_turn(self, pcm16):
        self.heard.append(len(pcm16))
        return self.encode('<|BOT|>human\n') + [-7] * 3 + [S.EOT], 'embeddings'

    def say_ids(self, sess, gen, text_ids, max_audio_after):
        self.said.append((list(sess.ids), gen))
        return spoken(text_ids, trail=2)


class FakeVoice:
    lookahead = 3

    def __init__(self, clips=None):
        self.clips, self.streamed, self.starts, self.rendered = clips or {}, [], 0, []

    def codes(self, path): return self.clips[path]

    def start(self): self.starts += 1

    def stream(self, codes, last):
        self.streamed.append((list(codes), last))
        return np.full(len(codes) * 960, 0.1, np.float32)

    def render(self, codes, voice=None):
        self.rendered.append((list(codes), voice))
        return np.zeros(len(codes) * 960, np.float32)


def adapter(response=RESPONSE, clip_codes=9, audio_chunk=25):
    m = FakeModel(response)
    a = StepAudio2(m, FakeVoice({CLIP: list(range(clip_codes))}), system='SYSTEM', audio_chunk=audio_chunk)
    a.new_call()
    a.hear(np.zeros(16000, np.int16), last=False)
    a.hear(np.zeros(8000, np.int16), last=True)
    return a, m


# -- a call --------------------------------------------------------------------------------------------------------------------

def test_a_call_starts_with_the_system_prompt_and_hears_a_whole_turn_at_its_last_chunk():
    a, m = adapter()
    tok = m.tok
    assert m.heard == [24000]                                   # the two chunks, as one turn
    assert a.sess.embeds == ['embeddings']                      # the caller's audio enters as the encoder's embeddings
    assert a.sess.ids == tok.encode(chat('system', 'SYSTEM')) + tok.encode('<|BOT|>human\n') + [-7] * 3 + [S.EOT] + tok.encode(LEAD)
    assert a.open and a.context_length() == len(a.sess.ids)


def test_the_paper_prompt_is_the_system_prompt():
    assert config.SYSTEM.startswith(config.PROMPT) and config.RESPONSE_RULE in config.SYSTEM
    assert config.SYSTEM.endswith(config.TEXT['voice_instruction'])


# -- step 1 --------------------------------------------------------------------------------------------------------------------

def test_step_one_reads_the_text_through_the_stream_and_leaves_the_context_as_it_was():
    a, m = adapter()
    n0, ids0 = a.context_length(), list(a.sess.ids)
    with a.read(seed=5) as step:
        r = reader.read_start(step, a.decode, a.stop_ids)
    assert r['text'] == 'Sure, I' and r['closed']
    assert a.sess.draws > len(r['ids'])                         # audio tokens were drawn on the way, and not read
    assert a.context_length() == n0 and a.sess.ids == ids0 and a.open


def test_step_one_opens_the_assistant_turn_if_no_caller_turn_did_and_takes_it_back():
    a = StepAudio2(FakeModel(), FakeVoice(), system='SYSTEM')
    a.new_call()
    n0 = a.context_length()
    with a.read() as step:
        assert a.decode([step(None)]) == 'Sure'
    assert a.context_length() == n0 and not a.open


# -- step 3 --------------------------------------------------------------------------------------------------------------------

def test_the_clip_enters_as_text_interleaved_1_to_4_with_its_speech_tokens():
    a, m = adapter(clip_codes=9)
    tok = m.tok
    sure, comma, i = tok.encode('Sure,') + tok.encode(' I')
    a.start_response(seed=5)
    n0 = a.context_length()
    out = list(a.respond('Sure,', [i], clip=CLIP))
    fed = a.sess.ids[n0:]
    # the prefill and the token read past it, each followed by 4 of the clip's 9 codes; ' I' and the 9th code are left
    seq, t_left, c_left = interleave([sure, comma, i], list(range(9)))
    assert seq == [sure, A, A + 1, A + 2, A + 3, comma, A + 4, A + 5, A + 6, A + 7] and t_left == [i] and c_left == [8]
    assert fed[:10] == seq
    assert fed[10] == i and fed[11] == A + 8                    # then forced at the next text and audio positions
    live = S.audio_codes(fed[12:])
    streamed = [c for piece, last in a.voice.streamed for c in (piece if last else piece[:25])]   # less each look-ahead
    assert live and streamed == live                            # only the free audio is the live voice
    assert fed[-1] == S.EOT and not a.open                     # the response closes its turn
    assert ''.join(t for _, t in out) == ' I can help with that.'
    assert resume.joined('Sure,', ''.join(t for _, t in out)) == RESPONSE


def test_the_live_voice_streams_in_chunks_of_the_decoder():
    a, m = adapter(response='Sure, I can help you with that booking today.', clip_codes=8, audio_chunk=5)
    a.start_response()
    list(a.respond('Sure,', [], clip=CLIP))
    pieces = a.voice.streamed
    assert len(pieces) > 2 and all(len(p) == 5 + 3 and not last for p, last in pieces[:-1]) and pieces[-1][1]
    assert all(pieces[k + 1][0][:3] == pieces[k][0][5:] for k in range(len(pieces) - 1))   # each starts with the look-ahead


def test_the_prefill_needs_the_clip():
    a, _ = adapter()
    a.start_response()
    with pytest.raises(ValueError, match='clip'):
        list(a.respond('Sure,', [], clip=None))


def test_a_clip_too_short_for_its_words_forces_the_rest_of_them_without_counting_them_as_live():
    a, m = adapter(clip_codes=4)
    sure, comma, i = m.tok.encode('Sure, I')
    a.start_response()
    out = list(a.respond('Sure,', [i], clip=CLIP))
    assert ''.join(t for _, t in out) == ' I can help with that.'


def test_without_a_clip_the_response_is_free():
    a, m = adapter()
    a.start_response(seed=5)
    n0 = a.context_length()
    out = list(a.respond())
    assert a.sess.ids[n0:] == m.script + [S.EOT]
    assert ''.join(t for _, t in out) == RESPONSE


def test_a_response_that_ends_before_any_live_audio_raises_and_rolls_back():
    a, m = adapter(response='Sure,', clip_codes=8)
    m.script = m.script[:10] + [S.EOT]                         # the model ends where the clip ends
    a.start_response()
    n0, ids0 = a.context_length(), list(a.sess.ids)
    with pytest.raises(resume.EmptyFirstChunk):
        list(a.respond('Sure,', [], clip=CLIP))
    assert a.sess.ids[-1] == S.EOT and not a.open              # the turn is closed: the clip alone was the response
    a.rollback()
    assert a.sess.ids == ids0 and a.context_length() == n0 and a.open


def test_rollback_after_a_response_returns_to_its_start():
    a, _ = adapter()
    a.start_response()
    n0 = a.context_length()
    list(a.respond('Sure,', [], clip=CLIP))
    assert a.context_length() > n0
    a.rollback()
    assert a.context_length() == n0 and a.open


def test_a_cancelled_response_closes_its_turn():
    a, _ = adapter(response='Sure, I can help you with that booking today, and with dinner too.', audio_chunk=2)
    a.start_response()
    g = a.respond()
    next(g); g.close()
    assert a.sess.ids[-1] == S.EOT and not a.open


# -- through opp.turn ----------------------------------------------------------------------------------------------------------

def test_a_turn_through_opp_plays_the_clip_and_the_response_says_what_step_one_read():
    a, m = adapter()
    cat = C.Catalog('t', [C.Prefix('Sure,', 'cut', 'Sure.wav')], {}, [], root='/clips')
    call = turn.Call()
    n0 = a.context_length()
    plan = turn.plan_turn(a, cat, C.Rotation(), call, seed=3)
    assert a.context_length() == n0
    assert plan.selection.form == sel.EXACT and plan.read['text'] == 'Sure, I' and plan.clip_path == CLIP
    assert a.decode(plan.forced_ids) == ' I'
    heard = []
    outcome, said = turn.speak(a, plan, call, on_audio=lambda audio, text: heard.append(audio), seed=3)
    assert outcome == 'ok' and said == RESPONSE and resume.starts_as_read(plan.read['text'], said)
    assert call.history == [RESPONSE] and sum(map(len, heard)) > 0
    # the next caller turn follows the closed response
    a.hear(np.zeros(16000, np.int16), last=True)
    human = m.encode('<|BOT|>human\n') + [-7] * 3 + [S.EOT]
    assert a.sess.ids[-len(a.lead) - len(human) - 1:] == [S.EOT] + human + a.lead


def test_the_baseline_plays_nothing_and_says_the_whole_response():
    a, _ = adapter()
    call = turn.Call()
    plan = turn.plan_turn(a, C.Catalog('t', [C.Prefix('Sure,', 'cut', 'Sure.wav')], root='/clips'), C.Rotation(), call,
                          cfg=dict(turn.OPP, enabled=False))
    assert plan.selection.form == sel.NONE and plan.clip_path is None
    outcome, said = turn.speak(a, plan, call, on_audio=lambda *x: None)
    assert outcome == 'ok' and said == RESPONSE


# -- clips ---------------------------------------------------------------------------------------------------------------------

def test_say_uses_a_context_of_its_own_and_leaves_the_call_alone():
    a, m = adapter()
    ids0 = list(a.sess.ids)
    x = a.say('Okay,', 7)
    y = a.say('Hmm...', 8, voice='/male.wav')
    assert a.sess.ids == ids0
    (ctx1, g1), (ctx2, g2) = m.said
    assert ctx1 == ctx2 == m.encode(chat('system', 'SYSTEM')) + a.lead and (g1, g2) == (7, 8)
    assert len(x) == (2 * 4 + 2) * 960                         # 'Okay' and ',', 4 audio tokens each, then 2 more
    assert a.voice.rendered[-1][1] == '/male.wav' and len(y) > 0
