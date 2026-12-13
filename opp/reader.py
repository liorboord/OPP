"""Step 1: read the first text tokens of the response, before any audio is made.

The model's language backbone decodes one text token at a time on the live context, drawing each token exactly as the live
response would (same sampling settings, same repetition penalty, same seed), so what is read is what the response would say.
Reading stops one token after the response's first speakable unit has closed (unit_closed), at an end token, or at the cap.
The context is always rolled back afterwards; the tokens read are kept and handed to step 3 (resume.continuation_after).

The model is reached only through `step`, so this module needs no model and no GPU."""
import time

from opp.unit import first_unit

CAP = 10   # tokens


def unit_closed(text):
    """The response's first speakable unit has ended and at least one more token follows it, so the boundary is confirmed:
    "I see. When" yes; "I see." not yet (it may go on "I see..."); "I see a" not yet (no boundary has been read)."""
    return bool(text.strip()) and first_unit(text)['end'] < len(text.rstrip())


def read_start(step, decode, stop_ids, cap=CAP, clock=None):
    """Read the start of the response.

    step(ids) feeds ids into the model's context and returns the next token id; step(None) feeds the assistant turn's lead-in.
    The adapter applies the response's own sampling and rolls the context back when reading is done (adapters.base).
    decode(ids) -> text. stop_ids: tokens that end a response.
    Returns dict(ids, text, ms (each token's own step), closed, stopped, capped)."""
    clock = clock or time.perf_counter
    ids, ms, closed, stopped = [], [], False, False
    t = clock()
    nxt = step(None)
    while True:
        now = clock(); ms.append(round((now - t) * 1000, 1)); t = now
        if nxt in stop_ids: stopped = True; break
        ids.append(nxt)
        if unit_closed(decode(ids)): closed = True; break
        if len(ids) >= cap: break
        nxt = step([nxt])
    return dict(ids=ids, text=decode(ids), ms=ms, closed=closed, stopped=stopped,
                capped=not closed and not stopped and len(ids) >= cap)
