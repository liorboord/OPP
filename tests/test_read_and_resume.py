"""Step 1 (reading) and step 3 (prefill and continuation), with a word-level toy tokenizer."""
from opp import reader, resume


class Toy:
    """Token = one piece of text; ids are positions in a fixed response."""
    def __init__(self, pieces): self.pieces = pieces
    def decode(self, ids): return ''.join(self.pieces[i] for i in ids)


def stepper(n_pieces, end=None):
    """step(None) -> 0, step([i]) -> i + 1; `end` is returned at n_pieces."""
    def step(ids):
        nxt = 0 if ids is None else ids[-1] + 1
        return end if nxt >= n_pieces else nxt
    return step


# -- step 1 -----------------------------------------------------------------------------------------------------------------------

def test_unit_closed():
    assert reader.unit_closed('I see. When')
    assert not reader.unit_closed('I see.')
    assert not reader.unit_closed('I see a')
    assert not reader.unit_closed('Oh,')                     # an interjection merges with what follows
    assert reader.unit_closed('Okay, got it. Your')         # a receipt pair is one unit


def test_reading_stops_one_token_after_the_unit():
    t = Toy(['Okay', ',', ' no', ' problem', '.', ' Your', ' table', ' is'])
    r = reader.read_start(stepper(8), t.decode, stop_ids={-1})
    assert r['text'] == 'Okay, no problem. Your' and r['closed'] and not r['capped']


def test_reading_stops_at_an_end_token_and_at_the_cap():
    t = Toy(['Yes', '.'])
    r = reader.read_start(stepper(2, end=-1), t.decode, stop_ids={-1})
    assert r['text'] == 'Yes.' and r['stopped']
    t = Toy(['We'] + [' x'] * 20)
    r = reader.read_start(stepper(21), t.decode, stop_ids={-1}, cap=10)
    assert len(r['ids']) == 10 and r['capped']


# -- step 3 -----------------------------------------------------------------------------------------------------------------------

def test_model_text_turns_a_final_period_into_a_comma():
    assert resume.model_text('Right.') == 'Right,'
    assert resume.model_text('Yes!') == 'Yes,'
    for kept in ('Hmm...', 'Really?', 'Okay,', 'We'):
        assert resume.model_text(kept) == kept


def test_continuation_after_the_played_words():
    t = Toy(['Okay', ',', ' no', ' problem', '.', ' Your', ' table'])
    c = resume.continuation_after(list(range(7)), 'Okay, no problem.', t.decode)
    assert c['ids'] == [5, 6] and c['text'] == ' Your table' and c['split'] == 5


def test_continuation_stops_before_an_unforceable_token():
    t = Toy(['Sure', ',', ' the', ':', ' room'])
    c = resume.continuation_after(list(range(5)), 'Sure,', t.decode, bad={3})
    assert c['ids'] == [2]


def test_no_continuation_when_the_played_words_end_inside_a_token():
    t = Toy(['Sure', ', the', ' room'])
    assert resume.continuation_after([0, 1, 2], 'Sure,', t.decode)['ids'] == []


def test_words_after_and_starts_as_read():
    assert resume.words_after("So, what's on your mind", 'So,') == "what's on your mind"
    assert resume.words_after('So,', 'So,') == ''
    assert resume.starts_as_read('Okay, no problem. Your', 'okay,  no problem. Your table is booked.')


# -- the live voice ---------------------------------------------------------------------------------------------------------------

def run(attempts, own_words, retry):
    """attempts: per attempt, a list of chunk lengths, or 'empty' (EmptyFirstChunk)."""
    calls, undone = [], []
    def gen(with_history):
        a = attempts[len(calls)]; calls.append(with_history)
        if a == 'empty': raise resume.EmptyFirstChunk()
        for n in a: yield [0.0] * n, 'x'
    out = resume.live_voice(gen, lambda a, t: None, lambda: False, lambda: undone.append(1), own_words, retry)
    return out[0], calls


def test_live_voice_ok():
    assert run([[24000]], True, True) == ('ok', [True])


def test_empty_after_own_words_is_retried_once_without_history_when_reading_saw_more():
    assert run([[], [24000]], True, True) == ('ok', [True, False])
    assert run(['empty', 'empty'], True, True)[0] == 'prefix_only'


def test_empty_after_own_words_without_more_read_is_the_clip_alone():
    assert run(['empty'], True, False) == ('prefix_only', [True])


def test_empty_without_a_clip_is_retried_then_given_up():
    assert run(['empty', [24000]], False, False) == ('ok', [True, False])
    assert run(['empty', 'empty'], False, False)[0] == 'empty'


def test_joined_as_heard():
    from opp.resume import joined
    assert joined('Sure,', ' I can help.') == 'Sure, I can help.'
    assert joined('Cool, so', ', what now?') == 'Cool, so, what now?'
    assert joined(None, ' Hello there.') == 'Hello there.'
    assert joined('Okay,', '') == 'Okay,'
