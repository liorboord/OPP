"""Step 2: choose a clip for the text step 1 read.

Two forms, tried in order:
  exact match      the response opens with a catalog prefix followed by a phrase boundary; that prefix's clip plays and the
                   response's own words are prefilled. The longest prefix wins.
  first-word clip  otherwise, the response's first word plays as "word + hesitation" ("We, um..."); only the word is prefilled.
                   Never on a greeting, never on two turns in a row, and on at most about one turn in three of a call.
Otherwise nothing plays and the response proceeds unmodified.

A clip played in the last two turns is not played again: an exact match it would repeat gets no prefix clip (and may get a
first-word clip instead)."""
import re
from dataclasses import dataclass, field

from opp import language
from opp.catalog import STRICT_PUNCTUATION, TIE_RANK
from opp.segmentation import get_words

_W = language.load()['select']

PHRASE_BOUNDARY = '.,!?;:—…'
NO_REPEAT_TURNS = 2
FIRST_WORD_SHARE = 1 / 3
GREETING_WORDS = tuple(_W['greeting_words'])     # a response that starts with one of these, or GREETING_START, is a greeting
GREETING_START = _W['greeting_start']
EXACT, FIRST_WORD, NONE = 'exact', 'first_word', 'none'
FIRST_WORD_RE = r"\s*([A-Za-z][A-Za-z']*)(?=\s)"


@dataclass(frozen=True)
class ClipSelection:
    """One selection decision. It records what was decided, not that playback completed. The same object is held by the turn
    (AgentTurnState.clip_selection) and by the call's history (CallState.clip_selections), so it is frozen."""
    selection_type: str                # 'exact', 'first_word' or 'none'
    clip: object = None                # the PrefixClip or FirstWordClip that plays, None for none
    matched_text: str = None           # the response's own words the clip stands for, as read (prefilled in step 3)
    selection_reason: str = ''
    selection_details: dict = field(default_factory=dict)   # diagnostics, e.g. why no first-word clip was taken

    @property
    def catalog_text(self):
        """The clip's text as the catalog spells it (a prefix's text, or a first word); None when nothing plays. The cooldown
        compares these, not matched_text, whose punctuation and case are the model's."""
        return None if self.clip is None else getattr(self.clip, 'text', None) or self.clip.word


@dataclass(frozen=True)
class PrefixMatch:
    """A catalog prefix the response opens with."""
    prefix: object                  # the PrefixClip
    matched_text: str               # the response's own words and punctuation that the prefix covers
    punctuation: str                # the response's punctuation after those words
    is_punctuation_same: bool       # it starts with the prefix's own final mark


def _match_prefix(text, prefix_text):
    """(matched_text, punctuation, is_punctuation_same) when text opens with prefix_text's words followed by a phrase boundary,
    else None."""
    t = (text or '').replace('’', "'")
    w = get_words(prefix_text)
    if not w: return None
    m = re.match(r"^\W*" + r"\W+".join(re.escape(x) for x in w) + r"(?![a-z0-9'])", t, re.I)
    if not m: return None
    p = re.match(r"\s*([" + PHRASE_BOUNDARY + r"]+)", t[m.end():])
    if not p: return None
    punct = p.group(1)
    return (text or '')[:m.end() + p.end()], punct, punct[0] == prefix_text.strip()[-1]


def find_matching_prefix(text, prefixes):
    """The catalog prefix the response opens with, as a PrefixMatch, or None when there is none: more words first, then the
    response's own punctuation, then cut > phrase > whole. A cut or phrase prefix matches only with the response's punctuation.
    A longer prefix without a boundary does not block a shorter one that has one ("Oh, I see what" -> "Oh,")."""
    best = None
    for p in sorted(prefixes, key=lambda x: x.text):
        m = _match_prefix(text, p.text)
        if not m: continue
        matched_text, punctuation, same = m
        if p.kind in STRICT_PUNCTUATION and not same: continue
        key = (len(get_words(p.text)), same, TIE_RANK[p.kind])
        if best is None or key > best[0]:
            best = (key, PrefixMatch(p, matched_text, punctuation, same))
    return best[1] if best else None


def get_recently_played_clips(clip_selections, n=NO_REPEAT_TURNS):
    """The words of the clips selected in the last n turns. clip_selections: one ClipSelection per earlier turn, oldest
    first; a turn without a clip counts as a turn."""
    recent = list(clip_selections)[-n:] if n > 0 else []
    return {tuple(get_words(s.catalog_text)) for s in recent if s.catalog_text} - {()}


def find_matching_first_word(text, words, guard=(), selection_types=(), share=FIRST_WORD_SHARE):
    """(word, None) when the response may open with a first-word clip, else (None, why).
    words: the words with clips; guard: phrases whose words never get one; selection_types: the selection type of each earlier
    turn of this call, oldest first (None for a turn that was not read, e.g. a greeting)."""
    t = (text or '').replace('’', "'")
    if not t.strip(): return None, 'nothing read'
    fw = re.match(FIRST_WORD_RE, t)
    if not fw: return None, 'no first word followed by a space'
    w = fw.group(1)
    if w.lower() in GREETING_WORDS or re.match(r'\s*' + GREETING_START, t, re.I):
        return None, f'{t.strip()[:20]!r} is a greeting'
    ow = [x.lower() for x in re.findall(r"[A-Za-z']+", t)]
    for p in guard:
        pw = [x.lower() for x in re.findall(r"[A-Za-z']+", p)]
        if len(pw) > 1 and ow[:len(pw)] == pw: return None, f'{p!r} has its words here'
    key = next((x for x in words if x.lower() == w.lower()), None)
    if key is None: return None, f'{w!r} has no first-word clip'
    recent = list(selection_types or [])
    if recent and recent[-1] == FIRST_WORD: return None, f'{w!r}, but the last turn had a first-word clip'
    n, used = len(recent) + 1, sum(f == FIRST_WORD for f in recent)
    per = round(1 / share)
    if used + 1 > -(-n // per): return None, f'{w!r}, but {used} of {n - 1} earlier turns had one (at most 1 in {per})'
    return key, None


def find_matching_clip(text, catalog, rotation, clip_selections=(), no_repeat_turns=NO_REPEAT_TURNS,
                       first_word_share=FIRST_WORD_SHARE, first_word_clips=True):
    """The clip for this turn, from the text step 1 read. Always returns a ClipSelection: selection_type 'none' and clip None
    when nothing plays.
    clip_selections: the ClipSelection of each earlier turn of this call, oldest first. rotation: catalog.ClipRotation, shared
    across calls."""
    avoid = get_recently_played_clips(clip_selections, no_repeat_turns)
    m = find_matching_prefix(text, catalog.prefixes)
    if m and tuple(get_words(m.prefix.text)) in avoid:
        none = ClipSelection(NONE, selection_reason=f"exact {m.matched_text.strip()!r} played in the last {no_repeat_turns} turns",
                             selection_details=dict(repeat_skipped=m.prefix.text))
    elif m:
        return ClipSelection(EXACT, m.prefix, m.matched_text, f"exact: the response starts {m.matched_text.strip()!r}",
                             dict(punct_same=m.is_punctuation_same, kind=m.prefix.kind))
    else:
        none = ClipSelection(NONE, selection_reason='no prefix matched')
    if not first_word_clips: return none
    words = [w for w, clips in catalog.first_words.items() if clips]
    key, why = find_matching_first_word(text, words, catalog.first_word_guard, [s.selection_type for s in clip_selections],
                                        first_word_share)
    if key is None:
        none.selection_details['first_word'] = why
        return none
    clip = rotation.get_next_clip(catalog, key)
    said = re.match(FIRST_WORD_RE, (text or '').replace('’', "'")).group(0).strip()
    return ClipSelection(FIRST_WORD, clip, said, f'first word: the response starts {key!r}',
                         dict(none.selection_details, exact=none.selection_reason))
