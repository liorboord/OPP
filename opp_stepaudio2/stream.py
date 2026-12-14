"""Step-Audio 2 mini's output stream: one sequence of text tokens and audio tokens, interleaved. No torch: tested on CPU.

The ids, from the model's tokenizer (revision e36fdd5):
  text          below 151643 (Qwen2.5's vocabulary)
  <|EOT|>       151665, the end of a turn
  <tts_start>   151693, opens a spoken response; <tts_end> 151694 and <tts_pad> 151695 mark the text stream's end and padding
  <audio_k>     151696 + k, k = 0..6655: speech tokens, which token2wav turns into 24 kHz audio (25 tokens per second)

OPP reads only the text tokens (step 1). The audio tokens between them are generated and kept in the context, but never
turned into audio while reading."""
TEXT_END = 151643
EOT = 151665
BOT = 151666
TTS_START = 151693
TTS_END = 151694
TTS_PAD = 151695
AUDIO_0 = 151696
N_AUDIO = 6656

TEXT, AUDIO, END, MARKER = 'text', 'audio', 'end', 'marker'


def kind(i):
    if i < TEXT_END: return TEXT
    if i >= AUDIO_0: return AUDIO
    if i == EOT: return END
    return MARKER


def text_ids(seq):
    return [i for i in seq if kind(i) == TEXT]


def audio_codes(seq):
    """The speech codes token2wav takes: the audio tokens, less the offset."""
    return [i - AUDIO_0 for i in seq if kind(i) == AUDIO]


def upto_text(seq, n):
    """The stream up to and including its n-th text token (n = 0: nothing). Raises if it has fewer."""
    if n == 0: return []
    seen = 0
    for j, i in enumerate(seq):
        if kind(i) == TEXT:
            seen += 1
            if seen == n: return list(seq[:j + 1])
    raise ValueError(f'the stream has {seen} text tokens, not {n}')


def runs(seq):
    """[(kind, length)] of consecutive tokens of the same kind: the interleaving pattern."""
    out = []
    for i in seq:
        k = kind(i) if kind(i) != MARKER else {TTS_END: 'tts_end', TTS_PAD: 'tts_pad', TTS_START: 'tts_start'}.get(i, MARKER)
        if out and out[-1][0] == k: out[-1] = (k, out[-1][1] + 1)
        else: out.append((k, 1))
    return out


def next_text(sample, feed, limit=400):
    """Generate until the next text token or the end of the turn, feeding every other token on the way.

    sample() -> the next token id, drawn from the model; feed(i) puts i into the context. The text token (or <|EOT|>)
    returned is not fed: the caller feeds it, as step 1 does. Returns (id, skipped): skipped are the tokens fed on the way.
    Gives up after limit tokens without text, returning EOT."""
    skipped = []
    for _ in range(limit):
        i = sample()
        if kind(i) in (TEXT, END): return i, skipped
        feed(i); skipped.append(i)
    return EOT, skipped


class Chunker:
    """The live voice's speech codes, cut into the chunks token2wav streams: each chunk is `chunk` new codes plus the flow's
    `lookahead` codes after them (which the next chunk starts with), as the model's streaming example cuts them; what is
    left at the end goes as the last chunk.

        c = Chunker(25, 3)
        for code in codes:
            for piece in c.feed(code): decode(piece, last=False)
        tail = c.finish()
        if tail: decode(tail, last=True)"""

    def __init__(self, chunk=25, lookahead=3):
        self.chunk, self.lookahead, self.buf = chunk, lookahead, []

    def feed(self, code):
        self.buf.append(code)
        out = []
        while len(self.buf) >= self.chunk + self.lookahead:
            out.append(self.buf[:self.chunk + self.lookahead]); self.buf = self.buf[self.chunk:]
        return out

    def finish(self):
        tail, self.buf = self.buf, []
        return tail or None
