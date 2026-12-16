"""Joining the clip and the live voice, and one whole turn through a fake adapter."""
from contextlib import contextmanager

import numpy as np

from opp import catalog as C, join, select as S, turn
from opp.model import Adapter

SR = join.SR


def voice(silence_ms, voiced_ms):
    return np.concatenate([np.zeros(SR * silence_ms // 1000, np.float32), np.full(SR * voiced_ms // 1000, 0.1, np.float32)])


# -- join -------------------------------------------------------------------------------------------------------------------------

def test_gate_keeps_only_the_lead_in_before_the_voice():
    g = join.SilenceGate(lead_in_ms=120)
    out = np.concatenate([g.feed(c) for c in np.array_split(voice(300, 200), 5)] + [g.finish()])
    assert len(out) == SR * (120 + 200) // 1000 and g.info()['leading_silence_dropped_ms'] == 180


def test_gate_after_a_clip_uses_the_shorter_lead_in():
    g = join.SilenceGate(); g.set_lead_in(join.LEAD_IN_AFTER_CLIP_MS)
    out = g.feed(voice(300, 100))
    assert len(out) == SR * (30 + 100) // 1000


def test_gate_never_drops_more_than_the_cap():
    g = join.SilenceGate(lead_in_ms=120, max_ms=600)
    x = voice(1000, 100)
    out = np.concatenate([g.feed(x), g.finish()])
    assert len(out) == len(x) and g.state == 'capped'


def test_gate_off_passes_everything():
    g = join.SilenceGate(lead_in_ms=0)
    x = voice(300, 100)
    assert len(g.feed(x)) == len(x)


def test_heard_is_clip_then_live_voice():
    clip = (np.ones(100) * 1000).astype(np.int16)
    h = join.heard(clip, [np.ones(50, np.float32)])
    assert len(h) == 150 and abs(h[0] - 1000 / 32768) < 1e-6 and h[-1] == 1.0


# -- one turn ---------------------------------------------------------------------------------------------------------------------

class FakeAdapter(Adapter):
    """The response is a fixed list of text pieces; one piece per token."""
    stop_ids = frozenset({-1})
    unforceable_ids = frozenset({-1})

    def __init__(self, pieces):
        self.pieces = pieces; self.calls = []

    def decode(self, ids): return ''.join(self.pieces[i] for i in ids)

    @contextmanager
    def read(self, seed=None, history=()):
        def step(ids):
            nxt = 0 if ids is None else ids[-1] + 1
            return -1 if nxt >= len(self.pieces) else nxt
        yield step

    def respond(self, prefill=None, forced_ids=(), history=(), clip=None):
        self.calls.append((prefill, list(forced_ids), clip))
        rest = ''.join(self.pieces)[len((prefill or '').rstrip(',')) if prefill else 0:]
        yield np.zeros(2400, np.float32), rest


def test_one_turn_with_an_exact_match():
    a = FakeAdapter(['Right', '.', ' Your', ' table', ' is', ' booked', '.'])
    cat = C.Catalog('t', [C.Prefix('Right.', 'whole', 'clips/Right.wav')], {}, [], root='/cat')
    call = turn.Call()
    plan = turn.plan_turn(a, cat, C.Rotation(), call)
    assert plan.selection.form == S.EXACT and plan.read['text'] == 'Right. Your'
    assert plan.prefill == 'Right,'                     # a final period is prefilled as a comma
    assert plan.forced_ids == [2] and plan.retry_if_empty
    outcome, said = turn.speak(a, plan, call, on_audio=lambda *x: None)
    assert outcome == 'ok' and a.calls == [('Right,', [2], '/cat/clips/Right.wav')]     # respond is told which clip played
    assert call.played == ['Right.'] and call.forms == ['exact'] and call.history == [said]


def test_baseline_reads_nothing_and_plays_nothing():
    a = FakeAdapter(['Right', '.', ' Your'])
    plan = turn.plan_turn(a, C.Catalog('t', [C.Prefix('Right.', 'whole')]), C.Rotation(), turn.Call(),
                          cfg=dict(turn.OPP, enabled=False))
    assert plan.selection.form == S.NONE and plan.prefill is None and plan.read == {} and plan.clip_path is None
