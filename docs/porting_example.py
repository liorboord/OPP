"""A minimal port of OPP: a scripted "model" with no neural network and no audio, run through opp.turn on a CPU.

It shows what an adapter must provide (opp.model.Adapter) and what OPP does with it, turn by turn:
  read      step 1 reads the response's first tokens (here: the next scripted response, word by word)
  select    step 2 picks the clip: an exact match from the catalog, else a first-word clip, else none
  respond   step 3 starts the response after the played words, forcing the tokens step 1 read past them

A real port replaces ScriptedModel with calls into the model: read = the language model's next-token loop on the live context,
rolled back afterwards; respond = the model's own generation with a text prefix and forced first tokens (and, for a model that
must hear the played words, the clip that played: respond's clip argument). See docs/porting.md.

    python docs/porting_example.py
"""
import pathlib
import re
import sys
from contextlib import contextmanager

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from opp import catalog as cat, resume, turn  # noqa: E402
from opp.settings import LANGUAGE  # noqa: E402
from opp.model import Adapter  # noqa: E402

RESPONSES = [
    "Sure, I can help with that. What dates do you have in mind?",
    "The room is available on Friday and Saturday.",
    "Breakfast is included, from seven to ten.",
    "Absolutely, I've added it to your booking.",
    "You're welcome, have a lovely stay!",
]
SR = 24000
END = 0


class ScriptedModel(Adapter):
    """Each response is fixed in advance; a token is a word with its leading space, or a punctuation mark."""
    stop_ids = frozenset({END})
    unforceable_ids = frozenset({END})

    def __init__(self, responses):
        self.vocab = ['<end>']
        self.responses = [self.encode(r) for r in responses]
        self.turn, self.context = 0, []

    def encode(self, text):
        ids = []
        for piece in re.findall(r" ?[\w']+|[^\w\s]", text):
            if piece not in self.vocab: self.vocab.append(piece)
            ids.append(self.vocab.index(piece))
        return ids

    def decode(self, ids):
        return ''.join(self.vocab[i] for i in ids if i != END)

    # step 1: the response's first tokens, one at a time; the context is left as it was
    @contextmanager
    def read(self, seed=None, history=()):
        script, n0 = self.responses[self.turn] + [END], len(self.context)
        pos = []

        def step(ids):
            if ids is not None: self.context.extend(ids)
            pos.append(None)
            return script[len(pos) - 1]

        try: yield step
        finally: del self.context[n0:]

    # step 3: the response after the played words, starting with the forced tokens. clip (the played clip's audio file) is
    # ignored: this model takes the played words as text, as MiniCPM-o does
    def respond(self, prefill=None, forced_ids=(), history=(), clip=None):
        script = self.responses[self.turn]
        k = 0
        if prefill:
            want = resume.words_of(prefill)
            while k < len(script) and resume.words_of(self.decode(script[:k])) != want: k += 1
            # the prefill's own final mark ("Right," for a played "Right.") stands in for the response's
            if prefill.rstrip()[-1:] in ',.!?' and k < len(script) and self.vocab[script[k]] in ',.!?': k += 1
        rest = script[k:]
        assert list(rest[:len(forced_ids)]) == list(forced_ids), 'the response must start with the forced tokens'
        self.context.extend(rest)
        self.turn += 1
        for i in range(0, len(rest), 4):                      # four tokens per chunk; a quarter second of audio per token
            chunk = rest[i:i + 4]
            yield np.zeros(len(chunk) * SR // 4, np.float32), self.decode(chunk)

    # optional: a call
    def new_call(self):
        self.turn, self.context = 0, []

    def hear(self, pcm16, last):
        self.context.append(-1)

    def context_length(self):
        return len(self.context)


def main():
    catalog = cat.load(ROOT / 'languages' / LANGUAGE / 'domains' / 'booking' / 'catalog.json')   # texts: no clip needs to exist
    model = ScriptedModel(RESPONSES)
    model.new_call()
    call, rotation = turn.Call(), cat.Rotation()
    for t in range(len(RESPONSES)):
        model.hear(np.zeros(16000, np.int16), last=True)
        n0 = model.context_length()
        plan = turn.plan_turn(model, catalog, rotation, call, seed=t)
        assert model.context_length() == n0, 'step 1 must leave the context as it was'
        s = plan.selection
        outcome, said = turn.speak(model, plan, call, on_audio=lambda audio, text: None, seed=t)
        print(f"turn {t + 1}: read {plan.read['text']!r:28} -> {s.form:10} clip {s.played!r:12} "
              f"forced {len(plan.forced_ids)}  heard: {said}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
