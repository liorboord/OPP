"""A minimal port of OPP: a scripted "model" with no neural network and no audio, run through opp.response on a CPU.

It shows what an adapter must provide (opp.model.ModelAdapter) and what OPP does with it, turn by turn:
  init_decoding_session   step 1 reads the response's first tokens (here: the next scripted response, word by word)
  find_matching_clip      step 2 picks the clip: an exact match from the catalog, else a first-word clip, else none
  generate_response       step 3 starts the response after the played words, forcing the tokens step 1 read past them

A real port replaces ScriptedModel with calls into the model: init_decoding_session = the language model's next-token loop on
the live context, restored afterwards; generate_response = the model's own generation with a text prefix and forced first
tokens. See docs/porting.md.

    python docs/porting_example.py
"""
import pathlib
import re
import sys
from contextlib import contextmanager

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from opp import catalog as cat, response  # noqa: E402
from opp.segmentation import get_words  # noqa: E402
from opp.settings import LANGUAGE  # noqa: E402
from opp.model import ModelAdapter  # noqa: E402

RESPONSES = [
    "Sure, I can help with that. What dates do you have in mind?",
    "The room is available on Friday and Saturday.",
    "Breakfast is included, from seven to ten.",
    "Absolutely, I've added it to your booking.",
    "You're welcome, have a lovely stay!",
]
SAMPLE_RATE_HZ = 24000
END = 0


class ScriptedModel(ModelAdapter):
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

    def get_text_from_token_ids(self, ids):
        return ''.join(self.vocab[i] for i in ids if i != END)

    # step 1: the response's first tokens, one at a time; the context is left as it was
    @contextmanager
    def init_decoding_session(self, seed=None, agent_response_texts=()):
        script, n0 = self.responses[self.turn] + [END], len(self.context)
        pos = []

        def generate_next_text_token(ids):
            if ids is not None: self.context.extend(ids)
            pos.append(None)
            return script[len(pos) - 1]

        try: yield generate_next_text_token
        finally: del self.context[n0:]

    # step 3: the response after the played words, starting with the forced tokens
    def generate_response(self, prefill_text=None, forced_token_ids=(), agent_response_texts=()):
        script = self.responses[self.turn]
        k = 0
        if prefill_text:
            want = get_words(prefill_text)
            while k < len(script) and get_words(self.get_text_from_token_ids(script[:k])) != want: k += 1
            # the prefill's own final mark ("Right," for a played "Right.") stands in for the response's
            if prefill_text.rstrip()[-1:] in ',.!?' and k < len(script) and self.vocab[script[k]] in ',.!?': k += 1
        rest = script[k:]
        assert list(rest[:len(forced_token_ids)]) == list(forced_token_ids), 'the response must start with the forced tokens'
        self.context.extend(rest)
        self.turn += 1
        for i in range(0, len(rest), 4):                      # four tokens per chunk; a quarter second of audio per token
            chunk = rest[i:i + 4]
            yield np.zeros(len(chunk) * SAMPLE_RATE_HZ // 4, np.float32), self.get_text_from_token_ids(chunk)

    # optional: a call
    def init_call(self):
        self.turn, self.context = 0, []

    def add_audio_chunk(self, pcm16, last):
        self.context.append(-1)

    def get_context_length(self):
        return len(self.context)


def main():
    catalog = cat.load_catalog(ROOT / 'languages' / LANGUAGE / 'domains' / 'booking' / 'catalog.json')   # texts: no clip needs to exist
    model = ScriptedModel(RESPONSES)
    model.init_call()
    call_state, rotation = response.CallState(), cat.ClipRotation()
    for t in range(len(RESPONSES)):
        model.add_audio_chunk(np.zeros(16000, np.int16), last=True)
        n0 = model.get_context_length()
        agent_turn = response.create_agent_turn_state(model, catalog, rotation, call_state, seed=t)
        assert model.get_context_length() == n0, 'step 1 must leave the context as it was'
        s = agent_turn.clip_selection
        outcome, said = response.stream_response(model, agent_turn, call_state, on_audio=lambda audio, text: None, seed=t)
        print(f"turn {t + 1}: read {agent_turn.initial_decoding_result.text!r:28} -> {s.selection_type:10} clip {s.matched_text!r:12} "
              f"forced {len(agent_turn.forced_token_ids)}  heard: {said}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
