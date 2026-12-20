"""OPP's own settings, independent of the model. The defaults are the paper's (condition `opp_noswap` of test run 66).

A model's own settings (sampling, prompts, voice) belong to its implementation, e.g. opp_minicpmo/config.py."""

# The language of the responses: its words are in opp/languages/<LANGUAGE>/ (opp/language.py), its domains in the repository's languages/<LANGUAGE>/domains/.
LANGUAGE = 'en_US'

OPP = dict(
    enabled=True,
    text_token_limit=10,             # step 1
    read_like_response=True,        # step 1 draws tokens with the response's own sampling and seed
    no_repeat_turns=2,              # step 2
    first_word_clips=True,
    first_word_share=1 / 3,
    comma_in_prefill=True,          # step 3: "Right." plays, "Right," is prefilled
    continue_from_read=True,        # step 3: tokens read past the prefix are kept
    retry_on_empty_response=True,            # step 3: one retry when the response stops right after its own prefix
    lead_in_ms=120,                 # join: leading silence kept before the live voice, no clip
    lead_in_after_clip_ms=30,       # join: the same after a clip
    max_held_ms=600,
)

# The baseline: the same system with OPP off.
BASELINE = dict(OPP, enabled=False)
