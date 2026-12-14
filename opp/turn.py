"""One turn of OPP, start to end: read, select, play, resume. The server and the notebook call this.

    plan = plan_turn(adapter, catalog, rotation, call)          # steps 1 and 2: which clip plays, at once
    play(plan.clip_audio)                                       # the caller hears the clip now
    speak(adapter, plan, call, on_audio=send)                   # step 3: the live voice, after the clip
"""
from dataclasses import dataclass, field

from opp import reader, resume, select as sel
from opp.settings import OPP


@dataclass
class Call:
    """What OPP remembers across the turns of one call."""
    played: list = field(default_factory=list)     # clip text per turn (prefix text or first word), None for none
    forms: list = field(default_factory=list)      # Selection.form per turn
    history: list = field(default_factory=list)    # earlier response texts (for the repetition penalty)


@dataclass
class Plan:
    selection: object
    read: dict
    prefill: str = None
    forced_ids: list = field(default_factory=list)
    clip_path: str = None           # the clip's audio file, handed to respond (catalog.clip_path)
    retry_if_empty: bool = False


def plan_turn(adapter, catalog, rotation, call, seed=None, cfg=OPP):
    """Steps 1 and 2 for one turn. Returns a Plan; plan.selection.clip is what to play (None: nothing)."""
    if not cfg['enabled']:
        return Plan(sel.Selection(sel.NONE, reason='OPP off'), read={})
    with adapter.read(seed=seed, history=call.history) as step:
        r = reader.read_start(step, adapter.decode, adapter.stop_ids, cap=cfg['read_cap_tokens'])
    s = sel.select(r['text'], catalog, rotation, call.played, call.forms, cfg['no_repeat_turns'], cfg['first_word_share'],
                   cfg['first_word_clips'])
    plan = Plan(s, r)
    if s.form != sel.NONE:
        plan.prefill = resume.model_text(s.played) if cfg['comma_in_prefill'] else s.played
        plan.clip_path = catalog.clip_path(s.clip) if s.clip is not None else None
        if cfg['continue_from_read']:
            plan.forced_ids = resume.continuation_after(r['ids'], s.played, adapter.decode, adapter.unforceable_ids)['ids']
        plan.retry_if_empty = cfg['retry_if_empty'] and bool(resume.words_after(r['text'], s.played))
    call.played.append(None if s.clip is None else getattr(s.clip, 'text', None) or s.clip.word)
    call.forms.append(s.form)
    return plan


def speak(adapter, plan, call, on_audio, seed=None, cancelled=lambda: False):
    """Step 3: generate the live voice, streaming each (audio, text) chunk to on_audio as it is made. Records the response's
    text in the call's history. Returns (outcome, text heard): outcome as resume.live_voice."""
    texts = []
    def chunk(audio, text):
        texts.append(text); on_audio(audio, text)
    def gen(with_history):
        texts.clear()
        return adapter.respond(plan.prefill, plan.forced_ids, history=call.history if with_history else (), clip=plan.clip_path)
    adapter.start_response(seed)
    outcome, _ = resume.live_voice(gen, chunk, cancelled, adapter.rollback, plan.selection.form != sel.NONE, plan.retry_if_empty)
    said = resume.joined(plan.prefill, ''.join(texts))
    call.history.append(said)
    return outcome, said
