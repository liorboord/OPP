"""The paper's configuration on MiniCPM-o 4.5: condition `opp_noswap` of test run 66 (2026-12-01). A reader who changes
nothing runs this.

Only settings that change what is heard are listed: the model, its sampling, the speech decoder, the voice, turn taking and
the prompt. OPP's own settings are opp.settings.OPP; the baseline is the same configuration with OPP off (BASELINE)."""

import json
import pathlib

from opp.settings import LANGUAGE

# This implementation's own texts in the language (prompts to the model and the recognizer): languages/<LANGUAGE>.json.
TEXT = json.loads((pathlib.Path(__file__).resolve().parent / 'languages' / f'{LANGUAGE}.json').read_text(encoding='utf-8'))

MODEL = dict(repo='openbmb/MiniCPM-o-4_5', revision='d59117d19ddb8a28a62f1b5f4e3b34ac48d510a4')

# The domain the paper ran: a hotel and restaurant booking agent. Its prompt, catalog texts and test lines are in
# languages/en_US/domains/booking/; this implementation's clips of that catalog are clips.json, beside this file.
DOMAIN = pathlib.Path(__file__).resolve().parent.parent / 'languages' / LANGUAGE / 'domains' / 'booking'
CATALOG = DOMAIN / 'catalog.json'
CLIPS = pathlib.Path(__file__).resolve().parent / 'clips.json'
CATALOG_VERSION = '2026-11-24.1'

# The reference voice the live system and every clip use: MiniCPM-o's English demo voice. It is not redistributed here.
VOICE_REFERENCE = dict(
    repo='https://github.com/OpenBMB/MiniCPM-o-Demo', file='assets/ref_audio/ref_en_dlc_1.wav',
    how='clone https://github.com/OpenBMB/MiniCPM-o-Demo and use assets/ref_audio/ref_en_dlc_1.wav')

# OPP's own settings live in opp.settings and are imported here, so the paper's whole configuration is in one module.
from opp.settings import BASELINE, OPP  # noqa: E402,F401

SAMPLING = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=100, repetition_penalty=1.1, length_penalty=1.0,
                penalty_history_responses=2, max_new_tokens=80, wrap_up_after_tokens=24, wrap_up_length_penalty=0.5)

VOICE = dict(first_audio_chunk=25, text_step=10, later_audio_chunk=25, speech_speed=0.9)

# The speech decoder's own sampling (MiniCPM-o TTSSamplingParams).
TTS = dict(temperature=0.8, top_p=0.85, top_k=25, repetition_penalty=1.05)

TURN_TAKING = dict(vad_threshold=0.5, pause_ms=200, turn_complete_threshold=0.5, fallback_ms=1500,
                   interrupt=True, interrupt_min_ms=500, interrupt_vad_threshold=0.7)

# The system prompt, as frozen before testing: [PROMPT_BEFORE, the reference voice, PROMPT + "\n\n" + RESPONSE_RULE].
# PROMPT_BEFORE is MiniCPM-o's voice-cloning instruction; PROMPT and RESPONSE_RULE are the domain's, quoted verbatim there.
PROMPT_BEFORE = TEXT['voice_clone_instruction']
PROMPT = (DOMAIN / 'prompt.txt').read_text().strip()
RESPONSE_RULE = (DOMAIN / 'response_rule.txt').read_text().strip()
CALLER_LINES = (DOMAIN / 'caller_lines.txt').read_text().strip().splitlines()

# The clips were rendered on a session with this system prompt (the development server's default), with RESPONSE_RULE after it.
# Rendering is teacher-forced, so the prompt only conditions how the words sound.
CLIP_PROMPT = TEXT['clip_prompt']
CLIP_REQUEST = TEXT['clip_request']     # the user turn of a rendering session; the clip's words are teacher-forced after it

# Whisper checks every clip: in the language's code, with a second pass prompted in hesitations for first-word clips.
WHISPER_LANGUAGE = TEXT['whisper_language']
WHISPER_HESITATION_PROMPT = TEXT['whisper_hesitation_prompt']
