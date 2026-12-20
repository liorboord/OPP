"""Organic Prefix Pre-play (OPP): play a recorded clip of a response's first words while the live voice is still starting.

    step 1  token_generation.generate_text_tokens   read the response's first text tokens, before any audio
    step 2  clip_selection.find_matching_clip       exact match, else first-word clip, else none
    step 3  continuation                            prefill the played words and resume generation
    join    audio_join.SilenceGate                  the clip, then the live voice

response.create_agent_turn_state and response.stream_response run one turn through an adapter
(opp.model.ModelAdapter)."""
__version__ = '0.1.0'
