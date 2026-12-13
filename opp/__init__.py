"""Organic Prefix Pre-play (OPP): play a recorded clip of a response's first words while the live voice is still starting.

    step 1  reader.read_start       read the response's first text tokens, before any audio
    step 2  select.select           exact match, else first-word clip, else none
    step 3  resume                  prefill the played words and resume generation
    join    join.SilenceGate        the clip, then the live voice

turn.plan_turn and turn.speak run one turn through an adapter (adapters.base)."""
__version__ = '0.1.0'
