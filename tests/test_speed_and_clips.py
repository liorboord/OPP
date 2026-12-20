import json
import pathlib

import numpy as np
import pytest

from opp import clip_rendering as takes  # noqa: E402
from opp import catalog as cat  # noqa: E402
from opp import speech_speed  # noqa: E402

SAMPLE_RATE_HZ = 24000


def voice(seconds, f=150, seed=0):
    t = np.arange(int(seconds * SAMPLE_RATE_HZ)) / SAMPLE_RATE_HZ
    return (0.3 * np.sin(2 * np.pi * f * t) + np.random.default_rng(seed).normal(0, 0.01, len(t))).astype(np.float32)


# -- speech speed -----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('sp', [0.9, 0.8, 1.1])
def test_stretch_length(sp):
    x = voice(1.3)
    assert len(speech_speed.stretch(x, sp)) == round(len(x) / sp)


def test_stretch_streaming_equals_whole():
    x = voice(2.0)
    s = speech_speed.SpeechStretcher(0.9)
    parts = [s.process_audio_chunk(c) for c in np.array_split(x, 11)] + [s.flush()]
    assert np.array_equal(np.concatenate(parts), speech_speed.stretch(x, 0.9))


def test_stretch_keeps_pitch():
    x = voice(1.0, f=200)
    y = speech_speed.stretch(x, 0.9)
    peak = lambda a: np.argmax(np.abs(np.fft.rfft(a[2400:-2400]))) * SAMPLE_RATE_HZ / len(a[2400:-2400])
    assert abs(peak(y) - 200) < 5


def test_speed_one_is_identity():
    pcm = (voice(0.5) * 32767).astype(np.int16)
    assert speech_speed.stretch_pcm16(pcm, 1.0) is pcm


# -- takes ------------------------------------------------------------------------------------------------------------------------

def test_heard_as():
    assert takes.is_heard_as('hesitation', 'We', 'We, um...')
    assert takes.is_heard_as('hesitation', 'We', 'Weee...')
    assert not takes.is_heard_as('hesitation', 'We', 'We can')
    assert takes.has_hesitation('The... uh...') and not takes.has_hesitation('The...')
    assert takes.is_heard_as('plain', 'Good morning.', 'good morning')


def test_find_cut_at_the_pause():
    gap = np.zeros(int(0.3 * SAMPLE_RATE_HZ), np.float32)
    x = np.concatenate([np.zeros(2400, np.float32), voice(0.5), gap, voice(0.8, seed=1)])
    c = takes.find_cut(x)
    assert c['ok'] and c['start'] == 2400
    assert c['end'] == 2400 + int(0.5 * SAMPLE_RATE_HZ) + SAMPLE_RATE_HZ * takes.TAIL_MS // 1000
    assert 280 <= c['pause_ms'] <= 300


def test_find_cut_needs_a_pause():
    x = np.concatenate([voice(0.5), np.zeros(int(0.08 * SAMPLE_RATE_HZ), np.float32), voice(0.8, seed=1)])
    assert not takes.find_cut(x)['ok']


def test_render_cut_with_fakes():
    take = np.concatenate([voice(0.5), np.zeros(int(0.3 * SAMPLE_RATE_HZ), np.float32), voice(0.8, seed=1)])
    said = []
    def say(text, seed): said.append((text, seed)); return take
    words_at = lambda x: [('Okay,', 0.0, 0.5), ('let', 0.8, 0.9)]
    pcm, info = takes.render_cut('Okay,', ['let me check that.'], say, words_at, lambda x: 'Okay.')
    assert pcm is not None and pcm.dtype == np.int16 and info['seed'] == 7 and info['boundary'] == 'recognizer'
    assert said == [('Okay, let me check that.', 7)]


def test_render_cut_rejects_a_take_that_ends_after_the_prefix():
    take = np.concatenate([voice(0.5), np.zeros(int(0.3 * SAMPLE_RATE_HZ), np.float32)])
    pcm, info = takes.render_cut('Okay,', ['a', 'b'], lambda t, s: take, lambda x: [], lambda x: 'Okay.', tries=2)
    assert pcm is None and len(info['attempts']) == 2


def test_render_whole_tries_seeds_in_order():
    heard = iter(['Sure thing', 'Sure.', 'Sure.'])
    said = []
    def say(text, seed): said.append((text, seed)); return voice(0.4)
    pcm, info = takes.render_whole('Sure,', say, lambda x: next(heard), seeds=(7, 8, 9))
    assert pcm is not None and info['seed'] == 8 and info['tries'][0]['ok'] is False
    assert said == [('Sure.', 7), ('Sure.', 8)]                 # a final comma is said as a period


def test_render_whole_rejects_a_long_take():
    pcm, info = takes.render_whole('Sure.', lambda t, s: voice(1.5), lambda x: 'Sure.', seeds=(7,))
    assert pcm is None                                          # 1 word: at most 1.0 s


def test_render_first_word_prompted_pass_decides():
    pcm, info = takes.render_first_word('We', 'We, um...', 10, lambda t, s: voice(0.8), lambda x: 'We...',
                                        lambda x: 'We, um...', spare=False)
    assert pcm is not None and 'prompted' in info['heard']
    pcm, _ = takes.render_first_word('We', 'We, um...', 10, lambda t, s: voice(0.8), lambda x: 'We...', lambda x: 'We.',
                                     spare=False)
    assert pcm is None


# -- the catalog with clips on disk -----------------------------------------------------------------------------------------------

def test_load_on_disk(tmp_path):
    (tmp_path / 'clips').mkdir()
    (tmp_path / 'clips' / 'a.wav').write_bytes(b'x')
    (tmp_path / 'clips' / 'w1.wav').write_bytes(b'x')
    d = dict(version='t', prefixes=[dict(text='Okay.', kind='whole', clip='clips/a.wav'),
                                    dict(text='Sure.', kind='whole', clip='clips/b.wav')],
             first_words={'We': [dict(form='We, um...', clip='clips/w1.wav'), dict(form='We, uh...', clip='clips/w2.wav')],
                          'I': [dict(form='I, um...', clip='clips/i.wav')]})
    p = tmp_path / 'catalog.json'; p.write_text(json.dumps(d))
    full, kept = cat.load_catalog(p), cat.load_catalog(p, on_disk=True)
    assert len(full.prefixes) == 2 and [x.text for x in kept.prefixes] == ['Okay.']
    assert list(kept.first_words) == ['We'] and len(kept.first_words['We']) == 1


def test_load_joins_a_domain_and_an_implementations_clips(tmp_path):
    (tmp_path / 'domain').mkdir(); (tmp_path / 'impl' / 'clips').mkdir(parents=True)
    (tmp_path / 'impl' / 'clips' / 'a.wav').write_bytes(b'x')
    dom = dict(version='v1', prefixes=[dict(text='Okay.', kind='whole'), dict(text='Sure.', kind='whole')],
               first_words={'We': [dict(form='We, um...'), dict(form='We, um...')]})
    rec = dict(catalog_version='v1', prefixes=[dict(text='Sure.', clip='clips/b.wav'), dict(text='Okay.', clip='clips/a.wav')],
               first_words={'We': [dict(form='We, um...', clip='clips/w1.wav'), dict(form='We, um...', clip='clips/w2.wav')]})
    d, c = tmp_path / 'domain' / 'catalog.json', tmp_path / 'impl' / 'clips.json'
    d.write_text(json.dumps(dom)); c.write_text(json.dumps(rec))
    texts_only = cat.load_catalog(d)
    assert [p.clip for p in texts_only.prefixes] == ['', '']
    joined = cat.load_catalog(d, clips=c)
    assert [(p.text, p.clip) for p in joined.prefixes] == [('Okay.', 'clips/a.wav'), ('Sure.', 'clips/b.wav')]
    assert [w.clip for w in joined.first_words['We']] == ['clips/w1.wav', 'clips/w2.wav']   # same form, joined by position
    assert joined.get_clip_path(joined.prefixes[0]) == str(tmp_path / 'impl' / 'clips' / 'a.wav')
    assert [p.text for p in cat.load_catalog(d, clips=c, on_disk=True).prefixes] == ['Okay.']
    c.write_text(json.dumps(dict(rec, catalog_version='v0')))
    with pytest.raises(ValueError): cat.load_catalog(d, clips=c)


def test_minicpmo_records_a_clip_for_every_text_of_the_booking_domain():
    root = pathlib.Path(__file__).resolve().parent.parent
    dom = json.load(open(root / 'languages' / 'en_US' / 'domains' / 'booking' / 'catalog.json'))
    rec = json.load(open(root / 'opp_minicpmo' / 'clips.json'))
    assert rec['catalog_version'] == dom['version']
    assert [p['text'] for p in rec['prefixes']] == [p['text'] for p in dom['prefixes']]
    assert {w: [c['form'] for c in cs] for w, cs in rec['first_words'].items()} == \
        {w: [c['form'] for c in cs] for w, cs in dom['first_words'].items()}
    kinds = {p['text']: p['kind'] for p in dom['prefixes']}
    for p in rec['prefixes']:
        r = p['render']
        if kinds[p['text']] == 'cut': assert r['seed'] and r['carrier'] in r['carriers']
    assert all(c['render']['seed'] for cs in rec['first_words'].values() for c in cs)
    assert not any('clip' in p or 'render' in p for p in dom['prefixes'])      # the domain holds texts only
