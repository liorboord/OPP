"""Step 3: prefill the played words and resume generation from them.

The played words are given to the model as text at the start of the response, so it treats them as already spoken and voices
only what follows. Three details matter:

  get_prefill_text             a played prefix ending in "." or "!" is prefilled with a comma instead ("Right." plays, the
                               model reads "Right,"), so the response goes on rather than ending at the prefix.
  get_continuation_token_ids   the tokens step 1 read past the played words are forced as the response's first generated
                               tokens, so the live voice continues exactly what was read instead of drawing those tokens again
                               (find_continuation gives the same with its diagnostics).
  stream_live_audio            if the response comes back empty right after the model's own words although step 1 saw it go
                               on, it is generated once more; still empty, the clip alone is the response."""
from dataclasses import dataclass

from opp.segmentation import get_words


def get_prefill_text(matched_text):
    """The matched words as prefilled: a final "." or "!" becomes ","; an ellipsis, "?" and a comma are kept."""
    if not matched_text: return matched_text
    t = matched_text.rstrip()
    if t.endswith(('..', '…')) or not t.endswith(('.', '!')): return matched_text
    return t[:-1] + ','


@dataclass
class ContinuationResult:
    """The tokens step 1 read past the matched words, and how they were found."""
    token_ids: list             # the ids to force; empty when nothing can be forced
    text: str                   # their text
    split_index: int            # how many of the read ids make up the matched words; None when no token boundary fits
    reason: str


def find_continuation(token_ids, matched_text, decode, unforceable_ids=()):
    """The token ids step 1 read after the matched words, to force at the start of the live voice, as a ContinuationResult.
    The split is the first k whose token_ids[:k] decode to matched_text (trailing spaces aside); if the matched words end inside
    a token, nothing is forced. The rest is cut before the first id in unforceable_ids (tokens the model's sampler forbids, and
    end tokens: a forced end token would end the response). A last token that may be half a word is kept: free sampling
    completes it."""
    ids, s = list(token_ids or []), (matched_text or '').rstrip()
    if not s: return ContinuationResult([], '', None, 'nothing played')
    k = next((i for i in range(1, len(ids) + 1) if decode(ids[:i]).rstrip() == s), None)
    if k is None: return ContinuationResult([], '', None, f'no token boundary right after {s!r}')
    rest = ids[k:]
    bad = set(unforceable_ids)
    cut = next((i for i, t in enumerate(rest) if t in bad), None)
    if cut is not None: rest = rest[:cut]
    text = decode(rest) if rest else ''
    if not text.strip(): return ContinuationResult([], '', k, 'nothing after the played words')
    return ContinuationResult(rest, text, k, 'forced' + (' (cut before a forbidden or end token)' if cut is not None else ''))


def get_continuation_token_ids(token_ids, matched_text, decode, unforceable_ids=()):
    """The token ids to force at the start of the live voice: find_continuation's token_ids, without its diagnostics. Empty
    when nothing can be forced."""
    return find_continuation(token_ids, matched_text, decode, unforceable_ids).token_ids


def create_response_text(prefix, continuation):
    """The response's text as heard: the prefilled words, then the live voice's text. A space between them, except before
    punctuation (the continuation may go on with "," after "Cool, so"). Earlier responses enter the repetition penalty in
    this form."""
    o, c = (prefix or '').strip(), (continuation or '').strip()
    if not o or not c: return o or c
    return o + c if c[0] in ',.;:!?…)' else o + ' ' + c


def get_continuation_words(read_text, matched_text):
    """The words step 1 read after the matched words ("So, what's on your mind" after "So," -> "what's on your mind")."""
    d, o = get_words(read_text), get_words(matched_text)
    return ' '.join(d[len(o):]) if o and d[:len(o)] == o else ''


def is_response_consistent(read, heard):
    """The response as heard (clip words + live voice) starts with the text step 1 read, case and spacing aside."""
    norm = lambda x: ' '.join((x or '').lower().split())
    return bool(norm(read)) and norm(heard).startswith(norm(read))


class EmptyFirstChunk(Exception):
    """Raised by an adapter when the model ends the response on its first token after the prefill, leaving nothing to voice."""


def stream_live_audio(generate, on_audio, cancelled, undo, own_words, retry_on_empty_response, sample_rate_hz=24000):
    """Run the live voice: generate(with_history) yields (audio, text) chunks, passed to on_audio until cancelled().
    own_words: the response opens with the model's own words (an exact match or a first-word clip). retry_on_empty_response: step 1
    saw the response go on past them. Otherwise (no clip) an empty response is retried once without the cross-response
    repetition history. undo() rolls back what a failed attempt added to the context.
    Returns (outcome, seconds made): 'ok', 'prefix_only' (the clip alone is the response) or 'empty'."""
    made = 0.0
    for attempt, with_history in enumerate((True, False)):
        again = own_words and retry_on_empty_response and attempt == 0
        try:
            for audio, text in generate(with_history):
                if cancelled(): break
                made += len(audio) / sample_rate_hz
                on_audio(audio, text)
            if not again or made or cancelled(): break
        except EmptyFirstChunk:
            if made: return 'ok', made
            if own_words and not again: return 'prefix_only', made
            if not own_words and attempt: return 'empty', made
        undo()
    if own_words and not made and not cancelled(): return 'prefix_only', made
    return 'ok', made
