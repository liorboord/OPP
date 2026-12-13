"""demo/make_video.py: where the blocks go, from synthetic audio (skipped without the demo extra)."""
import importlib.util
import json
import pathlib

import numpy as np
import pytest

pytest.importorskip('PIL'); pytest.importorskip('scipy'); pytest.importorskip('soundfile')
ROOT = pathlib.Path(__file__).resolve().parent.parent
spec_ = importlib.util.spec_from_file_location('make_video', ROOT / 'demo' / 'make_video.py')
mv = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(mv)
SPEC = json.loads((ROOT / 'demo' / 'turn.json').read_text())


def tone(seconds, lead=0.0, tail=0.0):
    """A tone of `seconds`, with `lead` and `tail` seconds of silence around it."""
    t = np.arange(int(seconds * mv.SR)) / mv.SR
    return np.concatenate([np.zeros(int(lead * mv.SR)), 0.5 * np.sin(2 * np.pi * 220 * t), np.zeros(int(tail * mv.SR))]).astype(np.float32)


def test_audible_finds_the_sound_inside_silence():
    a, b = mv.audible(tone(1.0, lead=0.25, tail=0.4))
    assert a == pytest.approx(0.25, abs=0.011) and b == pytest.approx(1.25, abs=0.011)


def test_blocks_start_where_the_audio_is_heard():
    caller = tone(2.0, tail=0.3)                               # 0 is where the caller is last heard, not the file's end
    o = SPEC['opp']
    clip_s = o['clip_ms'] / 1000                               # the clip, then the live voice, as the call recorded them
    opp_heard = np.concatenate([tone(clip_s - 0.16, lead=0.03, tail=0.13), tone(1.5, lead=0.2)])
    turn = mv.Turn(SPEC, 'opp', caller, opp_heard)
    assert turn.caller_s == pytest.approx(2.0, abs=0.011)
    assert turn.clip[0] == pytest.approx(o['clip_start_ms'] / 1000 + 0.03, abs=0.011)
    assert turn.live[0] == pytest.approx(o['live_start_ms'] / 1000 + 0.2, abs=0.011)
    assert turn.first == turn.clip[0]
    base = mv.Turn(SPEC, 'baseline', caller, tone(2.0, lead=0.25))
    assert base.first == pytest.approx(SPEC['baseline']['live_start_ms'] / 1000 + 0.25, abs=0.011)
    assert (base.t0, base.t1) == (turn.t0, turn.t1)            # one axis for both videos


def test_a_frame_draws(tmp_path):
    turn = mv.Turn(SPEC, "opp", tone(2.0), np.concatenate([tone(SPEC["opp"]["clip_ms"] / 1000), tone(1.5)]))
    for t in (turn.t0, -1.0, 0.3, turn.read_end + 0.05, turn.clip[0] + 0.1, turn.live[0] + 0.5, turn.end):
        im = mv.draw(turn, t)
        assert im.size == (mv.W, mv.H)
