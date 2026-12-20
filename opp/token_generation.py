"""Step 1: read the first text tokens of the response, before any audio is made.

The model's language backbone decodes one text token at a time on the live context, drawing each token exactly as the live
response would (same sampling settings, same repetition penalty, same seed), so what is read is what the response would say.
Reading stops one token after the response's first speakable unit has closed (is_speakable_unit_complete), at an end token, or at the cap.
The context is always rolled back afterwards; the tokens read are kept and handed to step 3
(continuation.get_continuation_token_ids).

The model is reached only through `generate_next_text_token`, so this module needs no model and no GPU."""
import time
from dataclasses import dataclass
from enum import Enum

from opp.segmentation import get_first_speakable_unit

TOKEN_LIMIT = 10   # tokens


def is_speakable_unit_complete(text):
    """The response's first speakable unit has ended and at least one more token follows it, so the boundary is confirmed:
    "I see. When" yes; "I see." not yet (it may go on "I see..."); "I see a" not yet (no boundary has been read)."""
    return bool(text.strip()) and get_first_speakable_unit(text).end < len(text.rstrip())


class DecodingStopReason(Enum):
    """Why step 1 stopped reading."""
    UNIT_COMPLETE = 'unit_complete'    # the first speakable unit has closed, and one more token was read
    END_TOKEN = 'end_token'            # the response ended
    TOKEN_LIMIT = 'token_limit'        # the token limit was reached before either


@dataclass
class TextDecodingResult:
    """What step 1 read. The text may hold no playable prefix: matching happens afterwards (step 2)."""
    token_ids: list
    text: str
    token_generation_times_ms: list    # each token's own step, the end token's included although it is not in token_ids
    stop_reason: DecodingStopReason


def generate_text_tokens(generate_next_text_token, decode, stop_ids, token_limit=TOKEN_LIMIT, clock=None):
    """Read the start of the response.

    generate_next_text_token(ids) feeds ids into the model's context and returns the next token id; with None it feeds the
    assistant turn's lead-in. The adapter applies the response's own sampling and rolls the context back when reading is done
    (ModelAdapter.init_decoding_session). decode(ids) -> text. stop_ids: tokens that end a response.
    Returns a TextDecodingResult."""
    clock = clock or time.perf_counter
    ids, ms = [], []
    t = clock()
    nxt = generate_next_text_token(None)
    while True:
        now = clock(); ms.append(round((now - t) * 1000, 1)); t = now
        if nxt in stop_ids: reason = DecodingStopReason.END_TOKEN; break
        ids.append(nxt)
        if is_speakable_unit_complete(decode(ids)): reason = DecodingStopReason.UNIT_COMPLETE; break
        if len(ids) >= token_limit: reason = DecodingStopReason.TOKEN_LIMIT; break
        nxt = generate_next_text_token([nxt])
    return TextDecodingResult(ids, decode(ids), ms, reason)
