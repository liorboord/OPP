"""The prefix catalog: response prefixes and first-word clips. A domain holds the texts (languages/<code>/domains/<name>/catalog.json); an
implementation holds its recorded clips of them (e.g. opp_minicpmo/clips.json).

Each prefix is a text with one recorded clip. Its `kind` says how the clip was made, and so how strictly it matches:

  whole    rendered as the whole text. Matches when the response opens with the same words followed by any phrase boundary
           (the clip of "Okay." can play for "Okay!").
  cut      cut after its comma from a longer rendering ("Okay," from "Okay, let me check that."), so it keeps a continuing
           melody. Matches only when the response has the same punctuation.
  phrase   a content phrase ("I'm sorry,", "You're welcome."). Matches only with the same punctuation.

First-word clips are a word followed by a hesitation sound ("We, um..."), several per word, played in rotation. The guard list
holds phrases whose first word must never get a first-word clip, because the phrase itself is an exact match or should be."""
import json
import os
from dataclasses import dataclass, field

KINDS = ('whole', 'cut', 'phrase')
# On a tie (same words, same punctuation) a cut clip wins over a phrase clip, and both win over a whole clip.
TIE_RANK = {'cut': 2, 'phrase': 1, 'whole': 0}
STRICT_PUNCTUATION = ('cut', 'phrase')


@dataclass(frozen=True)
class PrefixClip:
    text: str
    kind: str
    clip: str = ''          # path relative to the catalog directory
    sha256: str = ''


@dataclass(frozen=True)
class FirstWordClip:
    word: str
    spoken_text: str        # what the clip says, e.g. "We, um..." (the catalog file's "form")
    clip: str = ''
    sha256: str = ''


@dataclass
class ClipCatalog:
    version: str
    prefixes: list = field(default_factory=list)          # [PrefixClip]
    first_words: dict = field(default_factory=dict)       # word -> [FirstWordClip], in rotation order
    first_word_guard: list = field(default_factory=list)  # [str]
    root: str = ''

    def find_prefix(self, text):
        """The prefix with exactly this text, or None."""
        return next((p for p in self.prefixes if p.text == text), None)

    def get_clip_path(self, item):
        return os.path.join(self.root, item.clip) if item.clip else None


def load_catalog(path, clips=None, on_disk=False):
    """The prefix catalog of a domain (languages/<code>/domains/<name>/catalog.json): texts only, unless clips names an implementation's
    clips of it (e.g. opp_minicpmo/clips.json), joined on by prefix text and, for first words, by word and position. Clip
    paths are resolved against the clips file's directory. on_disk: keep only the clips whose file exists (a renderer leaves
    out a clip that fails its check; the paper's test run never played such a prefix)."""
    d = json.load(open(path))
    root = os.path.dirname(os.path.abspath(path))
    if clips:
        c = json.load(open(clips))
        if c.get('catalog_version', d['version']) != d['version']:
            raise ValueError(f"{clips} records catalog {c['catalog_version']}, not {d['version']}")
        root = os.path.dirname(os.path.abspath(clips))
        recorded = {p['text']: p for p in c.get('prefixes', [])}
        words = c.get('first_words', {})
        d = dict(d, prefixes=[dict(recorded.get(p['text'], {}), **p) for p in d['prefixes']],
                 first_words={w: [dict(words.get(w, [])[i] if i < len(words.get(w, [])) else {}, **f) for i, f in enumerate(fs)]
                              for w, fs in d.get('first_words', {}).items()})
    if on_disk:
        has = lambda c: bool(c.get('clip')) and os.path.exists(os.path.join(root, c['clip']))
        d = dict(d, prefixes=[p for p in d['prefixes'] if has(p)],
                 first_words={w: [c for c in cs if has(c)] for w, cs in d.get('first_words', {}).items()})
        d['first_words'] = {w: cs for w, cs in d['first_words'].items() if cs}
    prefixes = [PrefixClip(p['text'], p['kind'], p.get('clip', ''), p.get('sha256', '')) for p in d['prefixes']]
    bad = [p.text for p in prefixes if p.kind not in KINDS]
    if bad: raise ValueError(f'unknown prefix kind for {bad}')
    seen = set()
    for p in prefixes:
        if p.text in seen: raise ValueError(f'duplicate prefix {p.text!r}')
        seen.add(p.text)
    words = {w: [FirstWordClip(w, c['form'], c.get('clip', ''), c.get('sha256', '')) for c in clips]
             for w, clips in d.get('first_words', {}).items()}
    return ClipCatalog(d['version'], prefixes, words, list(d.get('first_word_guard', [])), root)


class ClipRotation:
    """Which clip of a first word plays next. The rotation counts across calls, as in the test run, so the um and uh clips
    alternate where both exist."""

    def __init__(self):
        self.next = {}

    def get_next_clip(self, catalog, word):
        """The next clip of this first word, or None when the word has none. Advances the rotation: each call returns the
        following clip."""
        clips = catalog.first_words.get(word) or []
        if not clips: return None
        i = self.next.get(word, 0)
        self.next[word] = i + 1
        return clips[i % len(clips)]
