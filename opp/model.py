"""What OPP needs of a model, and nothing more.

The paper states three capabilities. An adapter provides the first two, as `read` (step 1) and `respond` (step 3): the text
of a response can be read before its audio is produced, and generation can be conditioned on a given prefix. The third,
that a clip and the live voice after it are heard as one response, is a property of the model's voice and is checked by
listening. Besides these the adapter provides the
tokenizer's decode and the token ids that must never be forced. That is all opp.turn uses.

Two optional groups make a full system and are used by the reference implementation's tools:
  a call       new_call, hear, context_length: start a conversation, feed the caller's audio, and measure the context
               (a server, or a scripted call such as opp_minicpmo/smoke_call.py)
  clips        say: the model speaks a given text in the call's voice (rendering the catalog's clips, opp.clips)

opp_minicpmo.adapter.MiniCPMo implements all of it for MiniCPM-o 4.5, and opp_stepaudio2.adapter.StepAudio2 for Step-Audio 2
mini (not yet run on a GPU); docs/porting_example.py is a minimal port. A checklist for a new model is in docs/porting.md."""
from abc import ABC, abstractmethod
from contextlib import contextmanager


class Adapter(ABC):
    stop_ids: frozenset = frozenset()     # tokens that end a response
    unforceable_ids: frozenset = frozenset()  # tokens the sampler forbids, and end tokens

    # -- required: capabilities (i), (ii) --------------------------------------------------------------------------------------

    @abstractmethod
    def decode(self, ids):
        """Token ids -> text."""

    @abstractmethod
    @contextmanager
    def read(self, seed=None, history=()):
        """Step 1. Yields step(ids) -> next text token id: step(None) feeds the assistant turn's lead-in, step([t]) feeds t.
        Each token is drawn as the live response would draw it (its sampling settings and repetition penalty, history being
        the earlier responses of the call, seeded with seed). No audio is made. On exit the context is rolled back to where
        it was, whatever happened."""

    def start_response(self, seed=None):
        """Called once before the live voice of a turn (not again before a retry): remember where `rollback` returns to, and
        seed the response's sampling."""

    @abstractmethod
    def respond(self, prefill=None, forced_ids=(), history=(), clip=None):
        """Step 3. Generate the response with prefill (text) at its start, treated as already spoken: the first generated
        tokens are forced_ids, then sampling is free. Yields (audio float32 24 kHz, text) chunks of the live voice only.
        clip: the path of the clip's audio file that played (None when none did). A model that takes the played words as text
        may ignore it; one that must also hear them (Step-Audio 2) reads it.
        Raises resume.EmptyFirstChunk when the response ends on its first token, before any audio."""

    def rollback(self):
        """Undo what a failed `respond` added to the context, back to `start_response` (used before a retry)."""

    # -- optional: a call ----------------------------------------------------------------------------------------------------

    def new_call(self):
        """Start a conversation: a fresh context with the system prompt and the voice."""
        raise NotImplementedError

    def hear(self, pcm16, last):
        """Feed one chunk of the caller's audio (int16, 16 kHz); last: the caller's turn ends with it."""
        raise NotImplementedError

    def context_length(self):
        """The length of the model's context, in tokens (step 1 must leave it unchanged)."""
        raise NotImplementedError

    # -- optional: rendering clips --------------------------------------------------------------------------------------------

    def say(self, text, seed):
        """The model speaks `text` in the call's voice, as written: float audio at 24 kHz. May reset the conversation, so it
        is called before a call, never during one."""
        raise NotImplementedError
