"""Step 2: exact match, first-word clips and the no-repeat rule."""
import os

from opp import catalog as C
from opp import select as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cat(prefixes=(), first_words=None, guard=()):
    return C.Catalog('test', [C.Prefix(t, k) for t, k in prefixes],
                     {w: [C.FirstWordClip(w, f) for f in forms] for w, forms in (first_words or {}).items()}, list(guard))


def text(p): return p['prefix'].text if p else None


# -- the phrase-boundary rule ---------------------------------------------------------------------------------------------------

def test_prefix_needs_a_phrase_boundary_after_it():
    ps = [C.Prefix('I see.', 'whole')]
    assert text(S.match_prefix('I see. When would you like to come?', ps)) == 'I see.'
    assert S.match_prefix('I see a room for two.', ps) is None
    assert S.match_prefix('I see', ps) is None


def test_boundaries_are_comma_period_exclamation_question_and_more():
    ps = [C.Prefix('Okay.', 'whole')]
    for t in ('Okay, so', 'Okay. So', 'Okay! So', 'Okay? So', 'Okay; so', 'Okay... so'):
        assert text(S.match_prefix(t, ps)) == 'Okay.', t


def test_case_spacing_and_curly_apostrophes_are_ignored():
    ps = [C.Prefix("That's great.", 'whole')]
    assert text(S.match_prefix('that’s   GREAT! We', ps)) == "That's great."


# -- longest match and punctuation -------------------------------------------------------------------------------------------------

def test_longest_prefix_wins():
    ps = [C.Prefix('Okay.', 'whole'), C.Prefix('Okay, got it.', 'whole')]
    assert text(S.match_prefix('Okay, got it. Your table', ps)) == 'Okay, got it.'


def test_a_longer_prefix_without_a_boundary_does_not_block_a_shorter_one():
    ps = [C.Prefix('Oh,', 'whole'), C.Prefix('Oh, I see.', 'whole')]
    assert text(S.match_prefix('Oh, I see what you mean.', ps)) == 'Oh,'


def test_whole_clip_plays_with_other_punctuation_but_prefers_the_same():
    ps = [C.Prefix('Right.', 'whole'), C.Prefix('Right,', 'whole')]
    m = S.match_prefix('Right, so', ps)
    assert text(m) == 'Right,' and m['punct_same']
    m = S.match_prefix('Right! So', [C.Prefix('Right.', 'whole')])
    assert text(m) == 'Right.' and not m['punct_same'] and m['said'] == 'Right!'


def test_cut_and_phrase_clips_need_the_same_punctuation():
    ps = [C.Prefix('Okay,', 'cut'), C.Prefix('No problem,', 'phrase')]
    assert S.match_prefix('Okay. So', ps) is None
    assert text(S.match_prefix('Okay, so', ps)) == 'Okay,'
    assert S.match_prefix('No problem. See', ps) is None


def test_on_a_tie_cut_beats_phrase_beats_whole():
    ps = [C.Prefix('Okay,', 'cut'), C.Prefix('Okay.', 'whole')]
    m = S.match_prefix('Okay, let me', ps)
    assert m['prefix'].kind == 'cut'


# -- first-word clips -----------------------------------------------------------------------------------------------------------

FW = {'We': ['We, um...', 'We, uh...'], 'The': ['The, um...'], 'I': ['I, um...']}


def test_first_word_clip_when_no_prefix_matches():
    c, rot = cat([('Okay.', 'whole')], FW), C.Rotation()
    s = S.select('We have a double room', c, rot)
    assert s.form == S.FIRST_WORD and s.clip.form == 'We, um...' and s.played == 'We'


def test_first_word_needs_a_space_after_it():
    assert S.first_word_choice("We'", ['We'])[0] is None
    assert S.first_word_choice('We', ['We'])[0] is None


def test_never_on_a_greeting():
    words = ['Good', 'Hi']
    assert S.first_word_choice('Hi there, welcome', words)[0] is None
    assert S.first_word_choice('Good morning, how', words)[0] is None
    assert S.first_word_choice('Good news, we have', words)[0] == 'Good'


def test_guard_phrases_never_get_their_first_word():
    assert S.first_word_choice("I'm sorry to hear", ["I'm"], guard=["I'm sorry,"])[0] is None
    assert S.first_word_choice("I'm going to check", ["I'm"], guard=["I'm sorry,"])[0] == "I'm"


def test_never_two_turns_in_a_row():
    assert S.first_word_choice('We have', ['We'], forms_per_turn=['first_word'])[0] is None
    assert S.first_word_choice('We have', ['We'], forms_per_turn=['first_word', 'exact', 'none'])[0] == 'We'


def test_at_most_one_turn_in_three():
    f = S.FIRST_WORD
    assert S.first_word_choice('We have', ['We'], forms_per_turn=[])[0] == 'We'                       # 1 of 1
    assert S.first_word_choice('We have', ['We'], forms_per_turn=[f, 'exact'])[0] is None             # 2 of 3
    assert S.first_word_choice('We have', ['We'], forms_per_turn=[f, 'exact', 'none'])[0] == 'We'     # 2 of 4
    assert S.first_word_choice('We have', ['We'], forms_per_turn=[f, 'exact', 'none', f, 'none'])[0] is None


def test_first_word_clips_rotate_across_calls():
    c, rot = cat([], FW), C.Rotation()
    a = S.select('We have', c, rot).clip.form
    b = S.select('We have', c, rot).clip.form
    assert (a, b) == ('We, um...', 'We, uh...')


def test_first_word_clips_can_be_off():
    assert S.select('We have', cat([], FW), C.Rotation(), first_word_clips=False).form == S.NONE


# -- no repeat within two turns ---------------------------------------------------------------------------------------------------

def test_no_repeat_within_two_turns():
    c = cat([('Sure.', 'whole')], FW)
    assert S.select('Sure, the', c, C.Rotation(), played_per_turn=['Sure.']).form == S.NONE
    assert S.select('Sure, the', c, C.Rotation(), played_per_turn=['Sure.', None]).form == S.NONE
    assert S.select('Sure, the', c, C.Rotation(), played_per_turn=['Sure.', None, None]).form == S.EXACT


def test_repeat_compares_words_not_punctuation():
    c = cat([('Sure!', 'whole')])
    assert S.select('Sure! The', c, C.Rotation(), played_per_turn=['Sure.']).form == S.NONE


def test_a_blocked_exact_match_may_get_a_first_word_clip():
    c = cat([('I see.', 'whole')], FW)
    s = S.select('I see. I can book that', c, C.Rotation(), played_per_turn=['I see.'])
    assert s.form == S.FIRST_WORD and s.played == 'I' and s.details['repeat_skipped'] == 'I see.'


# -- the shipped catalog -----------------------------------------------------------------------------------------------------------

def test_the_shipped_catalog_loads():
    c = C.load(os.path.join(ROOT, 'languages', 'en_US', 'domains', 'booking', 'catalog.json'))
    assert c.version == '2026-11-24.1'
    assert len(c.first_words) == 14
    assert {p.kind for p in c.prefixes} == {'whole', 'cut', 'phrase'}
    s = S.select('Okay, no problem. Your table is booked.', c, C.Rotation())
    assert s.form == S.EXACT and s.played.strip() in ('Okay,', 'Okay, no problem.')
