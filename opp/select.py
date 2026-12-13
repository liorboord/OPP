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

_W = language.load()['select']

PHRASE_BOUNDARY = '.,!?;:—…'
NO_REPEAT_TURNS = 2
FIRST_WORD_SHARE = 1 / 3
GREETING_WORDS = tuple(_W['greeting_words'])     # a response that starts with one of these, or GREETING_START, is a greeting
GREETING_START = _W['greeting_start']
EXACT, FIRST_WORD, NONE = 'exact', 'first_word', 'none'
FIRST_WORD_RE = r"\s*([A-Za-z][A-Za-z']*)(?=\s)"


def words_of(s):
    return re.findall(r"[a-z0-9']+", (s or '').lower().replace('’', "'"))


@dataclass
class Selection:
    form: str                      # 'exact', 'first_word' or 'none'
    clip: object = None            # the Prefix or FirstWordClip that plays, None for none
    played: str = None             # the response's own words the clip stands for, as read (prefilled in step 3)
    reason: str = ''
    details: dict = field(default_factory=dict)


def _match_one(text, prefix_text):
    """(said, punct, punct_same) when text opens with prefix_text's words followed by a phrase boundary, else None."""
    t = (text or '').replace('’', "'")
    w = words_of(prefix_text)
    if not w: return None
    m = re.match(r"^\W*" + r"\W+".join(re.escape(x) for x in w) + r"(?![a-z0-9'])", t, re.I)
    if not m: return None
    p = re.match(r"\s*([" + PHRASE_BOUNDARY + r"]+)", t[m.end():])
    if not p: return None
    punct = p.group(1)
    return (text or '')[:m.end() + p.end()], punct, punct[0] == prefix_text.strip()[-1]


def match_prefix(text, prefixes):
    """The catalog prefix the response opens with, or None: more words first, then the response's own punctuation, then
    cut > phrase > whole. A cut or phrase prefix matches only with the response's punctuation. A longer prefix without a
    boundary does not block a shorter one that has one ("Oh, I see what" -> "Oh,").
    Returns dict(prefix, said, punct, punct_same)."""
    best = None
    for p in sorted(prefixes, key=lambda x: x.text):
        m = _match_one(text, p.text)
        if not m: continue
        said, punct, same = m
        if p.kind in STRICT_PUNCTUATION and not same: continue
        key = (len(words_of(p.text)), same, TIE_RANK[p.kind])
        if best is None or key > best[0]:
            best = (key, dict(prefix=p, said=said, punct=punct, punct_same=same))
    return best[1] if best else None


def played_recently(played_per_turn, n=NO_REPEAT_TURNS):
    """The words of the clips played in the last n turns (one entry per earlier turn, None for a turn without a clip)."""
    return {tuple(words_of(x)) for x in (list(played_per_turn)[-n:] if n > 0 else []) if x} - {()}


def first_word_choice(text, words, guard=(), forms_per_turn=(), share=FIRST_WORD_SHARE):
    """(word, None) when the response may open with a first-word clip, else (None, why).
    words: the words with clips; guard: phrases whose words never get one; forms_per_turn: the form of each earlier turn of this
    call, oldest first (None for a turn that was not read, e.g. a greeting)."""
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
    recent = list(forms_per_turn or [])
    if recent and recent[-1] == FIRST_WORD: return None, f'{w!r}, but the last turn had a first-word clip'
    n, used = len(recent) + 1, sum(f == FIRST_WORD for f in recent)
    per = round(1 / share)
    if used + 1 > -(-n // per): return None, f'{w!r}, but {used} of {n - 1} earlier turns had one (at most 1 in {per})'
    return key, None


def select(text, catalog, rotation, played_per_turn=(), forms_per_turn=(), no_repeat_turns=NO_REPEAT_TURNS,
           first_word_share=FIRST_WORD_SHARE, first_word_clips=True):
    """The clip for this turn, from the text step 1 read.
    played_per_turn: the clip text played on each earlier turn of this call (a prefix's text, or a first word), None for none.
    forms_per_turn: each earlier turn's Selection.form. rotation: catalog.Rotation, shared across calls."""
    avoid = played_recently(played_per_turn, no_repeat_turns)
    m = match_prefix(text, catalog.prefixes)
    if m and tuple(words_of(m['prefix'].text)) in avoid:
        sel = Selection(NONE, reason=f"exact {m['said'].strip()!r} played in the last {no_repeat_turns} turns",
                        details=dict(repeat_skipped=m['prefix'].text))
    elif m:
        return Selection(EXACT, m['prefix'], m['said'], f"exact: the response starts {m['said'].strip()!r}",
                         dict(punct_same=m['punct_same'], kind=m['prefix'].kind))
    else:
        sel = Selection(NONE, reason='no prefix matched')
    if not first_word_clips: return sel
    words = [w for w, clips in catalog.first_words.items() if clips]
    key, why = first_word_choice(text, words, catalog.first_word_guard, forms_per_turn, first_word_share)
    if key is None:
        sel.details['first_word'] = why
        return sel
    clip = rotation.take(catalog, key)
    said = re.match(FIRST_WORD_RE, (text or '').replace('’', "'")).group(0).strip()
    return Selection(FIRST_WORD, clip, said, f'first word: the response starts {key!r}', dict(sel.details, exact=sel.reason))
