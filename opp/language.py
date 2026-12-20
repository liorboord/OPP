"""A language's words: opp/languages/<code>/language.json.

The words OPP's rules need: the first speakable unit (opp/segmentation.py), the greeting check of step 2 (opp/clip_selection.py), and how a
recognizer's transcript of a clip is read (opp/clip_rendering.py). The method's code holds no words of any language. The language in
use is opp.settings.LANGUAGE (the paper's: en_US); the modules that need words read it once, when imported.

A domain (an agent's prompt and prefix catalog) is not part of the method: the paper's is in the repository's
languages/<code>/domains/<name>/, read by the implementations."""
import json
import pathlib

from opp.settings import LANGUAGE

ROOT = pathlib.Path(__file__).resolve().parent / 'languages'


def available():
    return sorted(p.parent.name for p in ROOT.glob('*/language.json'))


def path(code=LANGUAGE):
    p = ROOT / code
    if not (p / 'language.json').exists():
        raise FileNotFoundError(f'no language {code!r}: {p / "language.json"} does not exist (available: {available()})')
    return p


def load(code=LANGUAGE):
    """The language's words, as language.json holds them."""
    return json.loads((path(code) / 'language.json').read_text(encoding='utf-8'))
