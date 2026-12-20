"""One turn of OPP, start to end: read, select, play, resume. The server and the notebook call this.

    agent_turn = create_agent_turn_state(adapter, catalog, rotation, call_state)   # steps 1 and 2: which clip plays, at once
    play(agent_turn.clip_selection.clip)                                           # the caller hears the clip now
    stream_response(adapter, agent_turn, call_state, on_audio=send)                # step 3: the live voice, after the clip
"""
from dataclasses import dataclass, field

from opp import clip_selection, continuation, token_generation
from opp.clip_selection import ClipSelection
from opp.settings import OPP
from opp.token_generation import TextDecodingResult


@dataclass
class CallState:
    """What OPP remembers across the turns of one call: one instance per call, for both speakers."""
    clip_selections: list = field(default_factory=list)       # [ClipSelection], one per turn that was read
    agent_response_texts: list = field(default_factory=list)  # earlier response texts (for the repetition penalty)


@dataclass
class AgentTurnState:
    """One response of the agent: one instance per turn."""
    clip_selection: ClipSelection                             # the same object as in CallState.clip_selections
    initial_decoding_result: TextDecodingResult = None        # what step 1 read; None when it was skipped (OPP off)
    prefill_text: str = None                                  # the words the model treats as already spoken
    forced_token_ids: list = field(default_factory=list)      # the tokens step 1 read past the matched words
    retry_on_empty_response: bool = False                     # one retry when a continuation was expected


def create_agent_turn_state(adapter, catalog, rotation, call_state, seed=None, cfg=OPP):
    """Steps 1 and 2 for one turn. Returns an AgentTurnState; its clip_selection.clip is what to play (None: nothing)."""
    if not cfg['enabled']:
        return AgentTurnState(ClipSelection(clip_selection.NONE, selection_reason='OPP off'))
    with adapter.init_decoding_session(seed=seed, agent_response_texts=call_state.agent_response_texts) as generate_next_text_token:
        r = token_generation.generate_text_tokens(generate_next_text_token, adapter.get_text_from_token_ids, adapter.stop_ids,
                                                  token_limit=cfg['text_token_limit'])
    s = clip_selection.find_matching_clip(r.text, catalog, rotation, call_state.clip_selections, cfg['no_repeat_turns'],
                                          cfg['first_word_share'], cfg['first_word_clips'])
    agent_turn = AgentTurnState(s, r)
    if s.selection_type != clip_selection.NONE:
        agent_turn.prefill_text = continuation.get_prefill_text(s.matched_text) if cfg['comma_in_prefill'] else s.matched_text
        if cfg['continue_from_read']:
            agent_turn.forced_token_ids = continuation.get_continuation_token_ids(
                r.token_ids, s.matched_text, adapter.get_text_from_token_ids, adapter.unforceable_ids)
        agent_turn.retry_on_empty_response = (cfg['retry_on_empty_response']
                                              and bool(continuation.get_continuation_words(r.text, s.matched_text)))
    call_state.clip_selections.append(s)     # a 'none' decision is kept too: the turn counts toward the cooldown and the quota
    return agent_turn


def stream_response(adapter, agent_turn, call_state, on_audio, seed=None, cancelled=lambda: False):
    """Step 3: generate the live voice, streaming each (audio, text) chunk to on_audio as it is made. Records the response's
    text in the call's history. Returns (outcome, text heard): outcome as continuation.stream_live_audio."""
    texts = []
    def chunk(audio, text):
        texts.append(text); on_audio(audio, text)
    def gen(with_history):
        texts.clear()
        return adapter.generate_response(agent_turn.prefill_text, agent_turn.forced_token_ids,
                                         agent_response_texts=call_state.agent_response_texts if with_history else ())
    adapter.init_generation(seed)
    own_words = agent_turn.clip_selection.selection_type != clip_selection.NONE
    outcome, _ = continuation.stream_live_audio(gen, chunk, cancelled, adapter.restore_generation_context, own_words,
                                                agent_turn.retry_on_empty_response)
    said = continuation.create_response_text(agent_turn.prefill_text, ''.join(texts))
    call_state.agent_response_texts.append(said)
    return outcome, said
