"""Step 2: exact match, first-word clips and the no-repeat rule."""
import dataclasses
import os

import pytest

from opp import catalog as C
from opp import clip_selection as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cat(prefixes=(), first_words=None, guard=()):
    return C.ClipCatalog('test', [C.PrefixClip(t, k) for t, k in prefixes],
                     {w: [C.FirstWordClip(w, f) for f in forms] for w, forms in (first_words or {}).items()}, list(guard))


def text(p): return p.prefix.text if p else None


# -- the phrase-boundary rule ---------------------------------------------------------------------------------------------------

def test_prefix_needs_a_phrase_boundary_after_it():
    ps = [C.PrefixClip('I see.', 'whole')]
    assert text(S.find_matching_prefix('I see. When would you like to come?', ps)) == 'I see.'
    assert S.find_matching_prefix('I see a room for two.', ps) is None
    assert S.find_matching_prefix('I see', ps) is None


def test_boundaries_are_comma_period_exclamation_question_and_more():
    ps = [C.PrefixClip('Okay.', 'whole')]
    for t in ('Okay, so', 'Okay. So', 'Okay! So', 'Okay? So', 'Okay; so', 'Okay... so'):
        assert text(S.find_matching_prefix(t, ps)) == 'Okay.', t


def test_case_spacing_and_curly_apostrophes_are_ignored():
    ps = [C.PrefixClip("That's great.", 'whole')]
    assert text(S.find_matching_prefix('that’s   GREAT! We', ps)) == "That's great."


# -- longest match and punctuation -------------------------------------------------------------------------------------------------

def test_longest_prefix_wins():
    ps = [C.PrefixClip('Okay.', 'whole'), C.PrefixClip('Okay, got it.', 'whole')]
    assert text(S.find_matching_prefix('Okay, got it. Your table', ps)) == 'Okay, got it.'


def test_a_longer_prefix_without_a_boundary_does_not_block_a_shorter_one():
    ps = [C.PrefixClip('Oh,', 'whole'), C.PrefixClip('Oh, I see.', 'whole')]
    assert text(S.find_matching_prefix('Oh, I see what you mean.', ps)) == 'Oh,'


def test_whole_clip_plays_with_other_punctuation_but_prefers_the_same():
    ps = [C.PrefixClip('Right.', 'whole'), C.PrefixClip('Right,', 'whole')]
    m = S.find_matching_prefix('Right, so', ps)
    assert text(m) == 'Right,' and m.is_punctuation_same
    m = S.find_matching_prefix('Right! So', [C.PrefixClip('Right.', 'whole')])
    assert text(m) == 'Right.' and not m.is_punctuation_same and m.matched_text == 'Right!' and m.punctuation == '!'


def test_cut_and_phrase_clips_need_the_same_punctuation():
    ps = [C.PrefixClip('Okay,', 'cut'), C.PrefixClip('No problem,', 'phrase')]
    assert S.find_matching_prefix('Okay. So', ps) is None
    assert text(S.find_matching_prefix('Okay, so', ps)) == 'Okay,'
    assert S.find_matching_prefix('No problem. See', ps) is None


def test_on_a_tie_cut_beats_phrase_beats_whole():
    ps = [C.PrefixClip('Okay,', 'cut'), C.PrefixClip('Okay.', 'whole')]
    m = S.find_matching_prefix('Okay, let me', ps)
    assert m.prefix.kind == 'cut'


# -- first-word clips -----------------------------------------------------------------------------------------------------------

FW = {'We': ['We, um...', 'We, uh...'], 'The': ['The, um...'], 'I': ['I, um...']}


def test_first_word_clip_when_no_prefix_matches():
    c, rot = cat([('Okay.', 'whole')], FW), C.ClipRotation()
    s = S.find_matching_clip('We have a double room', c, rot)
    assert s.selection_type == S.FIRST_WORD and s.clip.spoken_text == 'We, um...' and s.matched_text == 'We'


def test_first_word_needs_a_space_after_it():
    assert S.find_matching_first_word("We'", ['We'])[0] is None
    assert S.find_matching_first_word('We', ['We'])[0] is None


def test_never_on_a_greeting():
    words = ['Good', 'Hi']
    assert S.find_matching_first_word('Hi there, welcome', words)[0] is None
    assert S.find_matching_first_word('Good morning, how', words)[0] is None
    assert S.find_matching_first_word('Good news, we have', words)[0] == 'Good'


def test_guard_phrases_never_get_their_first_word():
    assert S.find_matching_first_word("I'm sorry to hear", ["I'm"], guard=["I'm sorry,"])[0] is None
    assert S.find_matching_first_word("I'm going to check", ["I'm"], guard=["I'm sorry,"])[0] == "I'm"


def test_never_two_turns_in_a_row():
    assert S.find_matching_first_word('We have', ['We'], selection_types=['first_word'])[0] is None
    assert S.find_matching_first_word('We have', ['We'], selection_types=['first_word', 'exact', 'none'])[0] == 'We'


def test_at_most_one_turn_in_three():
    f = S.FIRST_WORD
    assert S.find_matching_first_word('We have', ['We'], selection_types=[])[0] == 'We'                       # 1 of 1
    assert S.find_matching_first_word('We have', ['We'], selection_types=[f, 'exact'])[0] is None             # 2 of 3
    assert S.find_matching_first_word('We have', ['We'], selection_types=[f, 'exact', 'none'])[0] == 'We'     # 2 of 4
    assert S.find_matching_first_word('We have', ['We'], selection_types=[f, 'exact', 'none', f, 'none'])[0] is None


def test_first_word_clips_rotate_across_calls():
    c, rot = cat([], FW), C.ClipRotation()
    a = S.find_matching_clip('We have', c, rot).clip.spoken_text
    b = S.find_matching_clip('We have', c, rot).clip.spoken_text
    assert (a, b) == ('We, um...', 'We, uh...')


def test_first_word_clips_can_be_off():
    assert S.find_matching_clip('We have', cat([], FW), C.ClipRotation(), first_word_clips=False).selection_type == S.NONE


# -- no repeat within two turns ---------------------------------------------------------------------------------------------------

def earlier(*catalog_texts):
    """The decisions of earlier turns, given the catalog text of the clip each one played (None: no clip)."""
    return [S.ClipSelection(S.EXACT if x else S.NONE, C.PrefixClip(x, 'whole') if x else None) for x in catalog_texts]


def test_no_repeat_within_two_turns():
    c = cat([('Sure.', 'whole')], FW)
    assert S.find_matching_clip('Sure, the', c, C.ClipRotation(), earlier('Sure.')).selection_type == S.NONE
    assert S.find_matching_clip('Sure, the', c, C.ClipRotation(), earlier('Sure.', None)).selection_type == S.NONE
    assert S.find_matching_clip('Sure, the', c, C.ClipRotation(), earlier('Sure.', None, None)).selection_type == S.EXACT


def test_repeat_compares_words_not_punctuation():
    c = cat([('Sure!', 'whole')])
    assert S.find_matching_clip('Sure! The', c, C.ClipRotation(), earlier('Sure.')).selection_type == S.NONE


def test_a_blocked_exact_match_may_get_a_first_word_clip():
    c = cat([('I see.', 'whole')], FW)
    s = S.find_matching_clip('I see. I can book that', c, C.ClipRotation(), earlier('I see.'))
    assert s.selection_type == S.FIRST_WORD and s.matched_text == 'I' and s.selection_details['repeat_skipped'] == 'I see.'


# -- the shipped catalog -----------------------------------------------------------------------------------------------------------

def test_the_shipped_catalog_loads():
    c = C.load_catalog(os.path.join(ROOT, 'languages', 'en_US', 'domains', 'booking', 'catalog.json'))
    assert c.version == '2026-11-24.1'
    assert len(c.first_words) == 14
    assert {p.kind for p in c.prefixes} == {'whole', 'cut', 'phrase'}
    s = S.find_matching_clip('Okay, no problem. Your table is booked.', c, C.ClipRotation())
    assert s.selection_type == S.EXACT and s.matched_text.strip() in ('Okay,', 'Okay, no problem.')


def test_a_selection_is_frozen_and_keeps_the_catalog_spelling():
    c = cat([('Sure,', 'cut'), ('Sure.', 'whole')], {})
    s = S.find_matching_clip('SURE! The room', c, C.ClipRotation())
    assert s.matched_text == 'SURE!' and s.catalog_text == 'Sure.'       # the model's spelling, and the catalog's
    with pytest.raises(dataclasses.FrozenInstanceError): s.selection_type = S.NONE
    # the cooldown compares catalog texts: the same clip is not selected again on the next turn
    assert S.find_matching_clip('Sure. We', c, C.ClipRotation(), [s]).selection_type == S.NONE


def test_a_turn_without_a_clip_counts_toward_the_cooldown_and_the_quota():
    c = cat([('Sure.', 'whole')], FW)
    none = S.ClipSelection(S.NONE)
    first = S.find_matching_clip('Sure. The', c, C.ClipRotation())
    assert S.find_matching_clip('Sure. The', c, C.ClipRotation(), [first, none]).selection_type == S.NONE
    assert S.find_matching_clip('Sure. The', c, C.ClipRotation(), [first, none, none]).selection_type == S.EXACT
    fw = S.ClipSelection(S.FIRST_WORD, C.FirstWordClip('We', 'We, um...'))
    assert S.find_matching_clip('We have', cat([], FW), C.ClipRotation(), [fw, none]).selection_type == S.NONE          # 2 of 3
    assert S.find_matching_clip('We have', cat([], FW), C.ClipRotation(), [fw, none, none]).selection_type == S.FIRST_WORD
