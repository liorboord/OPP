"""The first speakable unit of a response: where step 1 stops reading.

Step 1 reads the response one text token at a time and stops one token after the response's first speakable unit has closed
(token_generation.is_speakable_unit_complete). A unit is the response's first chunk up to a phrase boundary, with a leading interjection merged into the
chunk after it ("Oh, I see."), a acknowledgment pair kept whole ("Okay, got it."), and a leading vocative or discourse marker skipped.

This is the rule the paper's test run used, ported unchanged from the development code. Only names were changed, and the
words it needs moved to opp/languages/<code>/language.json ("unit"). FAMILIES is needed only by the vocative check: a capitalised
single word followed by a comma is a vocative ("Maria,") unless it matches one of these lexical patterns."""
import re
from dataclasses import dataclass, field

from opp import language

_W = language.load()['unit']

# ------------------------------------------------------------------------------------------------ segmentation
INTERJECTIONS = set(_W['interjections'])
HESITATIONS = set(_W['hesitations'])
ACKNOWLEDGMENT_WORDS = set(_W['acknowledgment_words'])
CONTRACTIONS = [(f' {a} ', f' {b} ') for a, b in _W['contractions']]   # in order: the long form, then the short one
SHORT_ACKNOWLEDGMENTS = set(_W['short_acknowledgments'])
NEVER_VOCATIVE = tuple(_W['never_vocative'])
DISCOURSE_MARKERS = tuple(_W['discourse_markers'])
FAMILIES = [tuple(f) for f in _W['families']]   # (canonical family, regex on core): first match wins
CHUNK_PATTERN = re.compile(r'(?:[^,.!?;:—…]|[,.:](?=\d))+(?:[,.!?;:—…]+|$)')   # 1,250 / 10:30 / $1.00 stay whole

def get_words(s):
    """The words of a text, lower case, apostrophes straightened. None counts as no text."""
    return re.findall(r"[a-z0-9']+", (s or '').lower().replace('’', "'"))

def get_normalized_text(s):
    s = ' ' + ' '.join(get_words(s)) + ' '
    for a, b in CONTRACTIONS:
        s = s.replace(a, b)
    return s.strip()

def get_text_chunks(text):
    out = []
    for m in CHUNK_PATTERN.finditer(text):
        seg = m.group(0)
        if seg.strip(): out.append((m.start() + len(seg) - len(seg.lstrip()), m.end(), seg.strip()))
    return out

def is_short_acknowledgment(c):
    return c in SHORT_ACKNOWLEDGMENTS

@dataclass
class SpeakableUnit:
    """The first speakable unit of a response, as get_first_speakable_unit finds it."""
    start: int                  # character offsets of the unit in the text
    end: int
    unit: str                   # the unit's text
    marker: str                 # a leading interjection, as words ('' when there is none)
    core: str                   # the unit's normalized text after the marker
    flags: list = field(default_factory=list)
    next_head: str = ''         # the first words after a marker that stands alone


def get_first_speakable_unit(text):
    """The first independently speakable unit, as a SpeakableUnit."""
    t = text.strip()
    if not t: return SpeakableUnit(start=0, end=0, unit='', marker='', core='', flags=['empty'])
    if '<think>' in t or '</think>' in t: return SpeakableUnit(start=0, end=0, unit='', marker='', core='', flags=['invalid_think_leak'])
    ch = get_text_chunks(text)
    if not ch: return SpeakableUnit(start=0, end=len(text), unit=text.strip(), marker='', core=get_normalized_text(text), flags=['no_chunks'])
    flags = []
    # a leading vocative ("Mom,", "Trina,") or discourse marker ("By the way,") is skipped like an interjection
    lead = 0
    while lead < min(2, len(ch) - 1):
        c = ch[lead][2]; w = get_words(c)
        voc = (c.endswith(',') and len(w) == 1 and c[:1].isupper() and w[0] not in INTERJECTIONS and w[0] not in ACKNOWLEDGMENT_WORDS
               and not any(re.match(rx, get_normalized_text(c)) for _, rx in FAMILIES) and w[0] not in NEVER_VOCATIVE)
        disc = get_normalized_text(c) in DISCOURSE_MARKERS
        if voc or disc:
            flags.append('vocative_skipped' if voc else 'discourse_marker_skipped'); lead += 1
        else: break
    if lead:
        ch = ch[lead:]
    s0, e0, c0 = ch[0]; w0 = get_words(c0)
    first_is_interj = 1 <= len(w0) <= 2 and all(w in INTERJECTIONS for w in w0)
    if first_is_interj and len(ch) > 2:   # "Oh, Trina, that's wonderful!": interjection then vocative
        c1 = ch[1][2]; w1 = get_words(c1)
        if c1.endswith(',') and len(w1) == 1 and c1[:1].isupper() and w1[0] not in ACKNOWLEDGMENT_WORDS:
            flags.append('vocative_skipped'); ch = [ch[0]] + ch[2:]
    if w0 and w0[0] in HESITATIONS: flags.append('hesitation')
    if first_is_interj and len(ch) > 1:
        s1, e1, c1 = ch[1]; w1 = get_words(c1)
        ends_sentence = c1.rstrip()[-1:] in '.!?'
        if len(w1) <= 3 or (len(w1) <= 6 and ends_sentence):
            return SpeakableUnit(start=s0, end=e1, unit=text[s0:e1].strip(), marker=' '.join(w0), core=get_normalized_text(c1), flags=flags + ['marker_merged'])
        return SpeakableUnit(start=s0, end=e0, unit=text[s0:e0].strip(), marker=' '.join(w0), core='', flags=flags + ['marker_only'],
                    next_head=' '.join(w1[:6]))
    if first_is_interj:   # the whole response is an interjection
        return SpeakableUnit(start=s0, end=e0, unit=text[s0:e0].strip(), marker=' '.join(w0), core='', flags=flags + ['marker_only'])
    c0c = get_normalized_text(c0)
    if c0c in ACKNOWLEDGMENT_WORDS and len(ch) > 1 and is_short_acknowledgment(get_normalized_text(ch[1][2])):   # "OK, got it" / "Yes, of course"
        return SpeakableUnit(start=s0, end=ch[1][1], unit=text[s0:ch[1][1]].strip(), marker='', core=c0c + ' ' + get_normalized_text(ch[1][2]), flags=flags + ['acknowledgment_pair'])
    return SpeakableUnit(start=s0, end=e0, unit=text[s0:e0].strip(), marker='', core=c0c, flags=flags)

