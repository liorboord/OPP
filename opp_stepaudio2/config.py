"""OPP on Step-Audio 2 mini: the configuration. Untested as a whole on a GPU (see the README); the sampling and the voice are
those of the two feasibility runs (feasibility.py, clip_tokens.py), which went well.

Only settings that change what is heard are listed: the model and its code, the sampling, the speech decoder, the voice and
the prompt. OPP's own settings are opp.settings.OPP, as for MiniCPM-o; the baseline is the same configuration with OPP off."""
import json
import os
import pathlib

from opp.settings import LANGUAGE

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent

# This implementation's own texts in the language: languages/<LANGUAGE>.json.
TEXT = json.loads((HERE / 'languages' / f'{LANGUAGE}.json').read_text(encoding='utf-8'))

# The model, and its code repository (token2wav, the audio front end, the bundled voices), as setup_gpu.sh pins them.
MODEL = dict(repo='stepfun-ai/Step-Audio-2-mini', revision='e36fdd5d71e0ea22f09dd94bbab9bfc544ca1e36')
CODE = dict(repo='https://github.com/stepfun-ai/Step-Audio2', commit='76e272b56c3917a8d7188f18bbb5a65dfc8a0845')
# Where setup_gpu.sh clones the code (override: OPP_STEPAUDIO2_CODE).
CODE_DIR = pathlib.Path(os.environ.get('OPP_STEPAUDIO2_CODE', ROOT / '.stepaudio2'))

# The domain the paper ran: its prompt, catalog texts and test lines. This implementation's clips of the catalog are
# clips.json, beside this file (rendered by render_clips.py; not distributed).
DOMAIN = ROOT / 'languages' / LANGUAGE / 'domains' / 'booking'
CATALOG = DOMAIN / 'catalog.json'
CLIPS = HERE / 'clips.json'
CATALOG_VERSION = '2026-11-24.1'

# The voice of the live system and of every clip: the decoder's prompt_wav. The model does not hear it; token2wav speaks its
# speech tokens in it. Step-Audio 2's bundled default female voice, in its Apache-2.0 code repository; not redistributed here.
VOICE_REFERENCE = dict(repo=CODE['repo'], file='assets/default_female.wav',
                       how='run opp_stepaudio2/setup_gpu.sh, which clones the code repository to .stepaudio2/, or set OPP_VOICE')
# The smoke call's caller lines are spoken in the other bundled voice, so the caller and the agent sound different.
CALLER_VOICE_FILE = 'assets/default_male.wav'

# OPP's own settings live in opp.settings and are imported here, so the whole configuration is in one module.
from opp.settings import BASELINE, OPP  # noqa: E402,F401

# The model's examples' sampling (temperature 0.7, top-p 0.9, repetition penalty 1.05; top-k: Hugging Face's default),
# exactly as the feasibility runs drew. max_new_tokens: the feasibility runs' limit on one response.
SAMPLING = dict(temperature=0.7, top_k=50, top_p=0.9, repetition_penalty=1.05, max_new_tokens=700)

# token2wav streams 25 speech tokens (1 s) per chunk, plus the flow's look-ahead (3 at this revision; read from the flow).
# The model has no speed control and none is applied: clips and live voice play at the model's own pace.
VOICE = dict(audio_chunk=25, lookahead=3, speech_speed=1.0)

# Clips: the model says a clip's text with the text forced and the audio free (session.say_ids), then at most this many
# audio tokens more (3 s) before the take is cut off; opp/clips.py then cuts its silence.
CLIP_MAX_AUDIO_AFTER = 75

# The system prompt: the domain's prompt and response rule, verbatim, then the line naming the voice.
PROMPT = (DOMAIN / 'prompt.txt').read_text().strip()
RESPONSE_RULE = (DOMAIN / 'response_rule.txt').read_text().strip()
VOICE_INSTRUCTION = TEXT['voice_instruction']
SYSTEM = '\n\n'.join(s for s in (PROMPT, RESPONSE_RULE, VOICE_INSTRUCTION) if s.strip())
CALLER_LINES = (DOMAIN / 'caller_lines.txt').read_text().strip().splitlines()

# Whisper checks every clip, as for MiniCPM-o (opp/render.py).
WHISPER_LANGUAGE = TEXT['whisper_language']
WHISPER_HESITATION_PROMPT = TEXT['whisper_hesitation_prompt']


def voice_path():
    """The decoder's voice: OPP_VOICE, else the default female voice in the code repository."""
    return os.environ.get('OPP_VOICE') or str(CODE_DIR / VOICE_REFERENCE['file'])
