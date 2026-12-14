"""opp/render.py: the clip-rendering loop both implementations share, with a scripted model and recognizer (no GPU)."""
import json

import numpy as np

from opp import render

SR = 24000


def tone(seconds):
    t = np.arange(int(SR * seconds)) / SR
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class Heard:
    """A recognizer that hears what the model was asked to say."""

    def __init__(self): self.last = ''
    def text(self, x): return self.last
    text_via_pcm16 = text_prompted = text

    def word_times(self, x): return []


def files(tmp_path):
    catalog = dict(version='v', prefixes=[dict(text='Okay.', kind='whole'), dict(text='Sure.', kind='whole')],
                   first_words={'We': [dict(form='We, um...')]})
    clips = dict(catalog_version='v', prefixes=[dict(text='Okay.', clip='clips/Okay.wav', render=dict(seed=None)),
                                                dict(text='Sure.', clip='clips/Sure.wav', render=dict(seed=9))],
                 first_words={'We': [dict(form='We, um...', clip='clips/We_1.wav', render=dict(seed=7))]})
    (tmp_path / 'catalog.json').write_text(json.dumps(catalog))
    (tmp_path / 'clips.json').write_text(json.dumps(clips))
    return tmp_path / 'catalog.json', tmp_path / 'clips.json'


def test_every_clip_is_rendered_by_its_rule_written_beside_the_clips_file_and_recorded(tmp_path):
    cat, clips = files(tmp_path)
    w, asked, written = Heard(), [], {}

    def say(text, seed):
        asked.append((text, seed)); w.last = text
        return tone(0.5)

    def write(path, pcm):
        written[path] = pcm; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(pcm.tobytes())

    rows = render.render_catalog(say, w, cat, clips, write=write, log=lambda s: None)
    assert [r['text'] for r in rows] == ['Okay.', 'Sure.', 'We, um...'] and all(r['ok'] for r in rows)
    assert asked == [('Okay.', 7), ('Sure.', 9), ('We, um...', 7)]         # seeds as the clips file says, else the rule's first
    assert sorted(p.name for p in written) == ['Okay.wav', 'Sure.wav', 'We_1.wav']
    assert all(p.parent == tmp_path / 'clips' for p in written)
    assert not any(r['identical'] for r in rows)                           # the plan names no take yet
    render.record(clips, rows)
    c = json.loads(clips.read_text())
    assert c['prefixes'][0]['sha256'] == rows[0]['sha256'] and c['prefixes'][0]['render']['seed'] == 7
    assert c['first_words']['We'][0]['seconds'] == rows[2]['seconds']
    # on disk now: nothing is rendered again unless forced, and only the texts asked for
    assert render.render_catalog(say, w, cat, clips, write=write, log=lambda s: None) == []
    again = render.render_catalog(say, w, cat, clips, only=['Sure.'], force=True, write=write, log=lambda s: None)
    assert [r['text'] for r in again] == ['Sure.'] and again[0]['identical']


def test_a_clip_that_fails_every_try_is_left_out(tmp_path):
    cat, clips = files(tmp_path)
    w = Heard()
    rows = render.render_catalog(lambda text, seed: tone(0.5), w, cat, clips, only=['Okay.'], write=lambda p, x: None,
                                 log=lambda s: None)
    assert len(rows) == 1 and not rows[0]['ok'] and len(rows[0]['tries']) == 5


def test_both_implementations_render_through_the_shared_loop(monkeypatch):
    from opp_minicpmo import config as mc, render_clips as mr
    from opp_stepaudio2 import config as sc, render_clips as sr
    seen = []
    monkeypatch.setattr(render, 'main', lambda argv, **k: seen.append(k) or 0)
    assert mr.main([]) == 0 and sr.main([]) == 0
    assert (seen[0]['clips'], seen[1]['clips']) == (mc.CLIPS, sc.CLIPS) and seen[0]['catalog'] == seen[1]['catalog']
    jobs = lambda c: list(render.jobs(json.loads(mc.CATALOG.read_text()), json.loads(c.read_text())))
    a, b = jobs(mc.CLIPS), jobs(sc.CLIPS)                       # Step-Audio 2's plan: the same clips, files and seeds
    assert [(e['clip'], e['render'], k, t) for e, k, t, _ in a] == [(e['clip'], e['render'], k, t) for e, k, t, _ in b]
    assert len(a) == 165 and not any('sha256' in e for e, *_ in b)
