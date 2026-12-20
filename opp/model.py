"""What OPP needs of a model, and nothing more.

The paper states three capabilities. An adapter provides the first two, as `init_decoding_session` (step 1) and
`generate_response` (step 3): the text of a response can be read before its audio is produced, and generation can be
conditioned on a given prefix. The third, that a clip and the live voice after it are heard as one response, is a property of
the model's voice and is checked by listening. Besides these the adapter provides the tokenizer's decoding
(get_text_from_token_ids) and the token ids that must never be forced. That is all opp.response uses.

Two optional groups make a full system and are used by the reference implementation's tools:
  a call       init_call, add_audio_chunk, get_context_length: start a conversation, feed the caller's audio, and measure
               the context (a server, or a scripted call such as opp_minicpmo/smoke_call.py)
  clips        generate_audio_from_text: the model speaks a given text in the call's voice (rendering the catalog's clips,
               opp.clip_rendering)

opp_minicpmo.adapter.MiniCPMoAdapter implements all of it for MiniCPM-o 4.5; docs/porting_example.py is a minimal port. A
checklist for a new model is in docs/porting.md."""
from abc import ABC, abstractmethod
from contextlib import contextmanager


class ModelAdapter(ABC):
    stop_ids: frozenset = frozenset()     # tokens that end a response
    unforceable_ids: frozenset = frozenset()  # tokens the sampler forbids, and end tokens

    # -- required: capabilities (i), (ii) --------------------------------------------------------------------------------------

    @abstractmethod
    def get_text_from_token_ids(self, ids):
        """Token ids -> text."""

    @abstractmethod
    @contextmanager
    def init_decoding_session(self, seed=None, agent_response_texts=()):
        """Step 1. A decoding session: entering it yields generate_next_text_token(ids) -> next text token id (with None it
        feeds the assistant turn's lead-in, with [t] it feeds t), and leaving it restores the context. Each call runs one forward
        pass. Each token is drawn as the live response would draw it (its sampling settings and repetition penalty, agent_response_texts
        being the earlier responses of the call, seeded with seed). No audio is made. On exit the context is rolled back to where
        it was, whatever happened."""

    def init_generation(self, seed=None):
        """Called once before the live voice of a turn (not again before a retry): remember where `restore_generation_context`
        returns to, and seed the response's sampling."""

    @abstractmethod
    def generate_response(self, prefill_text=None, forced_token_ids=(), agent_response_texts=()):
        """Step 3. Generate the response with prefill_text at its start, treated as already spoken: the first generated
        tokens are forced_token_ids, then sampling is free. Yields (audio float32 24 kHz, text) chunks of the live voice only.
        Raises continuation.EmptyFirstChunk when the response ends on its first token, before any audio."""

    def restore_generation_context(self):
        """Undo what a failed `generate_response` added to the context, back to `init_generation` (used before a retry)."""

    # -- optional: a call ----------------------------------------------------------------------------------------------------

    def init_call(self):
        """Start a conversation: a fresh context with the system prompt and the voice."""
        raise NotImplementedError

    def add_audio_chunk(self, pcm16, last):
        """Feed one chunk of the caller's audio (int16, 16 kHz); last: the caller's turn ends with it."""
        raise NotImplementedError

    def get_context_length(self):
        """The length of the model's context, in tokens (step 1 must leave it unchanged)."""
        raise NotImplementedError

    # -- optional: rendering clips --------------------------------------------------------------------------------------------

    def generate_audio_from_text(self, text, seed):
        """The model speaks `text` in the call's voice, as written: float audio at 24 kHz. May reset the conversation, so it
        is called before a call, never during one."""
        raise NotImplementedError
