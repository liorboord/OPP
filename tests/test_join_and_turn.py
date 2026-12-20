"""Joining the clip and the live voice, and one whole turn through a fake adapter."""
from contextlib import contextmanager

import numpy as np

from opp import catalog as C, audio_join, clip_selection as S, response
from opp.model import ModelAdapter

SAMPLE_RATE_HZ = audio_join.SAMPLE_RATE_HZ


def voice(silence_ms, voiced_ms):
    return np.concatenate([np.zeros(SAMPLE_RATE_HZ * silence_ms // 1000, np.float32), np.full(SAMPLE_RATE_HZ * voiced_ms // 1000, 0.1, np.float32)])


# -- join -------------------------------------------------------------------------------------------------------------------------

def test_gate_keeps_only_the_lead_in_before_the_voice():
    g = audio_join.SilenceGate(lead_in_ms=120)
    out = np.concatenate([g.process_audio_chunk(c) for c in np.array_split(voice(300, 200), 5)] + [g.flush()])
    assert len(out) == SAMPLE_RATE_HZ * (120 + 200) // 1000 and g.get_statistics()['leading_silence_dropped_ms'] == 180


def test_gate_after_a_clip_uses_the_shorter_lead_in():
    g = audio_join.SilenceGate(); g.set_lead_in_ms(audio_join.LEAD_IN_AFTER_CLIP_MS)
    out = g.process_audio_chunk(voice(300, 100))
    assert len(out) == SAMPLE_RATE_HZ * (30 + 100) // 1000


def test_gate_never_drops_more_than_the_cap():
    g = audio_join.SilenceGate(lead_in_ms=120, max_held_ms=600)
    x = voice(1000, 100)
    out = np.concatenate([g.process_audio_chunk(x), g.flush()])
    assert len(out) == len(x) and g.state == 'capped'


def test_gate_off_passes_everything():
    g = audio_join.SilenceGate(lead_in_ms=0)
    x = voice(300, 100)
    assert len(g.process_audio_chunk(x)) == len(x)


def test_heard_is_clip_then_live_voice():
    clip = (np.ones(100) * 1000).astype(np.int16)
    h = audio_join.create_heard_audio(clip, [np.ones(50, np.float32)])
    assert len(h) == 150 and abs(h[0] - 1000 / 32768) < 1e-6 and h[-1] == 1.0


# -- one turn ---------------------------------------------------------------------------------------------------------------------

class FakeAdapter(ModelAdapter):
    """The response is a fixed list of text pieces; one piece per token."""
    stop_ids = frozenset({-1})
    unforceable_ids = frozenset({-1})

    def __init__(self, pieces):
        self.pieces = pieces; self.calls = []

    def get_text_from_token_ids(self, ids): return ''.join(self.pieces[i] for i in ids)

    @contextmanager
    def init_decoding_session(self, seed=None, agent_response_texts=()):
        def generate_next_text_token(ids):
            nxt = 0 if ids is None else ids[-1] + 1
            return -1 if nxt >= len(self.pieces) else nxt
        yield generate_next_text_token

    def generate_response(self, prefill_text=None, forced_token_ids=(), agent_response_texts=()):
        self.calls.append((prefill_text, list(forced_token_ids)))
        rest = ''.join(self.pieces)[len((prefill_text or '').rstrip(',')) if prefill_text else 0:]
        yield np.zeros(2400, np.float32), rest


def test_one_turn_with_an_exact_match():
    a = FakeAdapter(['Right', '.', ' Your', ' table', ' is', ' booked', '.'])
    cat = C.ClipCatalog('t', [C.PrefixClip('Right.', 'whole')], {}, [])
    call_state = response.CallState()
    agent_turn = response.create_agent_turn_state(a, cat, C.ClipRotation(), call_state)
    s = agent_turn.clip_selection
    assert s.selection_type == S.EXACT and agent_turn.initial_decoding_result.text == 'Right. Your'
    assert agent_turn.prefill_text == 'Right,'                     # a final period is prefilled as a comma
    assert agent_turn.forced_token_ids == [2] and agent_turn.retry_on_empty_response
    assert call_state.clip_selections == [s] and call_state.clip_selections[0] is s      # the decision is recorded at once
    assert call_state.agent_response_texts == []                                         # the response's text is not, yet
    outcome, said = response.stream_response(a, agent_turn, call_state, on_audio=lambda *x: None)
    assert outcome == 'ok' and a.calls == [('Right,', [2])]
    assert s.catalog_text == 'Right.' and s.matched_text == 'Right.' and call_state.agent_response_texts == [said]


def test_baseline_reads_nothing_and_plays_nothing():
    a = FakeAdapter(['Right', '.', ' Your'])
    call_state = response.CallState()
    agent_turn = response.create_agent_turn_state(a, C.ClipCatalog('t', [C.PrefixClip('Right.', 'whole')]), C.ClipRotation(), call_state,
                                                  cfg=dict(response.OPP, enabled=False))
    assert agent_turn.clip_selection.selection_type == S.NONE and agent_turn.prefill_text is None
    assert agent_turn.initial_decoding_result is None and call_state.clip_selections == []   # OPP off: nothing is recorded
