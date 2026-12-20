# Running OPP on another model

OPP needs three capabilities of a spoken language model. An adapter provides the first two. The third is a property of the
model's voice, checked by listening:

1. **The text of a response can be read before its audio is made.** The model writes text tokens, and the speech is made
   from them (MiniCPM-o, and other "thinker-talker" models).
2. **Generation can be conditioned on a given prefix.** The model can be told that the response already starts with
   given words, and it continues from them in the same voice.
3. **A pre-recorded clip and the live voice that follows it are heard as one response.** This held for MiniCPM-o 4.5 with
   clips rendered in the live system's reference voice. A model whose delivery varies more between responses may need more,
   and for some models a clean join may not be achievable.

A port is one class: a subclass of `opp.model.ModelAdapter`. `opp/response.py` does the rest. `docs/porting_example.py` is a working
port with no neural network, and `opp_minicpmo/adapter.py` is the full one for MiniCPM-o 4.5.

## What the adapter provides

### Required

| Member | What it must do |
|---|---|
| `get_text_from_token_ids(ids)` | Token ids to text, as the model's tokenizer does it. |
| `stop_ids` | The tokens that end a response. |
| `unforceable_ids` | Tokens that must never be forced in step 3: end tokens, and any the model's sampler forbids. |
| `init_decoding_session(seed, agent_response_texts)` | Step 1. A context manager that yields `generate_next_text_token(ids)`: with `None` it feeds the assistant turn's lead-in and returns the first text token; with `[t]` it feeds `t` and returns the next one. On exit the context is exactly as it was. |
| `init_generation(seed)` | Called once per turn before the live voice: remember where `restore_generation_context` returns to, and seed the response's sampling. |
| `generate_response(prefill_text, forced_token_ids, agent_response_texts)` | Step 3. Generate the response as if `prefill_text` had already been spoken, with `forced_token_ids` as its first tokens, then sample freely. Yield `(audio, text)` chunks of the live voice only (float32, 24 kHz). |
| `restore_generation_context()` | Undo what a failed `generate_response` added to the context. |

### Optional

| Member | Used by |
|---|---|
| `init_call()`, `add_audio_chunk(pcm16, last)`, `get_context_length()` | A full system: a server, or a scripted call such as `opp_minicpmo/smoke_call.py`. |
| `generate_audio_from_text(text, seed)` | Rendering clips (`opp/clip_rendering.py`): the model speaks a given text in the call's voice. |

## Checklist

- [ ] **Step 1 draws as the response would.** Same sampling settings, the same repetition penalty with the same history, and
      the same seed as the live response. Otherwise the clip can play words the response then does not say.
- [ ] **Step 1 makes no audio** and leaves the context unchanged. Check `get_context_length()` before and after, as
      `smoke_call.py` does.
- [ ] **The prefill counts as spoken.** The live voice must not say the played words again. On MiniCPM-o the prefill is fed
      as input after the speech-start token, so no audio is made for it.
- [ ] **Forced tokens come first.** The first tokens of the response are exactly `forced_token_ids`, so the response says what
      step 1 read.
- [ ] **An empty first chunk raises `opp.continuation.EmptyFirstChunk`.** This is when the response ends right after the prefill,
      before any audio; `opp.response` then retries once.
- [ ] **The clips are in the call's voice.** Render the catalog with `generate_audio_from_text` and the same reference voice as the live system,
      and check each take with `opp/clip_rendering.py`, as `opp_minicpmo/render_clips.py` does with Whisper.
- [ ] **The speech speed matches.** If the model has no speed control, apply `opp/speech_speed.py` to the clips and the live voice
      alike.

## Limits

- **English only.** The stop rule of step 1 (`opp/segmentation.py`) and the first-word list are written for English.
- **The catalog belongs to a domain.** `languages/en_US/domains/booking/` holds the paper's booking agent: its prompt, catalog texts and
  test lines. A port records its own clips of those texts (as `opp_minicpmo/clips.json` does). Another domain needs its own
  catalog: the texts load with `opp.catalog.load_catalog` whatever the model.
