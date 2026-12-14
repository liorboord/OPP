# Running OPP on another model

OPP needs three capabilities of a spoken language model. An adapter provides the first two. The third is a property of the
model's voice, checked by listening:

1. **The text of a response can be read before its audio is made.** The model writes text tokens, and the speech is made
   from them (MiniCPM-o, and other "thinker-talker" models), or it writes text tokens ahead of the speech tokens in one
   stream (Step-Audio 2: 1 text token, then 4 speech tokens).
2. **Generation can be conditioned on a given prefix.** The model can be told that the response already starts with
   given words, and it continues from them in the same voice. How it is told depends on the model: MiniCPM-o takes the
   words as text; Step-Audio 2 says them again unless it also hears them, as the clip's own speech tokens interleaved with
   their text. So `respond` is given both the played words and the clip that played.
3. **A pre-recorded clip and the live voice that follows it are heard as one response.** This held for MiniCPM-o 4.5 with
   clips rendered in the live system's reference voice. A model whose delivery varies more between responses may need more,
   and for some models a clean join may not be achievable.

A port is one class: a subclass of `opp.model.Adapter`. `opp/turn.py` does the rest. `docs/porting_example.py` is a working
port with no neural network, and `opp_minicpmo/adapter.py` is the full one for MiniCPM-o 4.5. `opp_stepaudio2/adapter.py` is
a second full one, for Step-Audio 2 mini, written but not yet run on a GPU.

## What the adapter provides

### Required

| Member | What it must do |
|---|---|
| `decode(ids)` | Token ids to text, as the model's tokenizer does it. |
| `stop_ids` | The tokens that end a response. |
| `unforceable_ids` | Tokens that must never be forced in step 3: end tokens, and any the model's sampler forbids. |
| `read(seed, history)` | Step 1. A context manager that yields `step(ids)`: `step(None)` feeds the assistant turn's lead-in and returns the first text token; `step([t])` feeds `t` and returns the next one. On exit the context is exactly as it was. |
| `start_response(seed)` | Called once per turn before the live voice: remember where `rollback` returns to, and seed the response's sampling. |
| `respond(prefill, forced_ids, history, clip)` | Step 3. Generate the response as if `prefill` (text) had already been spoken, with `forced_ids` as its first tokens, then sample freely. Yield `(audio, text)` chunks of the live voice only (float32, 24 kHz). `clip` is the path of the clip's audio file that played (None when none did): a model that takes the played words as text may ignore it. |
| `rollback()` | Undo what a failed `respond` added to the context. |

### Optional

| Member | Used by |
|---|---|
| `new_call()`, `hear(pcm16, last)`, `context_length()` | A full system: a server, or a scripted call such as `opp_minicpmo/smoke_call.py`. |
| `say(text, seed)` | Rendering clips (`opp/clips.py`): the model speaks a given text in the call's voice. |

## Checklist

- [ ] **Step 1 draws as the response would.** Same sampling settings, the same repetition penalty with the same history, and
      the same seed as the live response. Otherwise the clip can play words the response then does not say.
- [ ] **Step 1 makes no audio** and leaves the context unchanged. Check `context_length()` before and after, as
      `smoke_call.py` does.
- [ ] **The prefill counts as spoken.** The live voice must not say the played words again. On MiniCPM-o the prefill is fed
      as input after the speech-start token, so no audio is made for it. On Step-Audio 2, text alone is not enough: the
      prefill's text tokens go in interleaved 1:4 with the clip's speech tokens (read from `clip`), as the model writes its
      own speech. Check it by ear or with a recognizer on the live voice alone, as `opp_stepaudio2/smoke_call.py` does.
- [ ] **Forced tokens come first.** The first tokens of the response are exactly `forced_ids`, so the response says what
      step 1 read.
- [ ] **An empty first chunk raises `opp.resume.EmptyFirstChunk`.** This is when the response ends right after the prefill,
      before any audio; `opp.turn` then retries once.
- [ ] **The clips are in the call's voice.** Render the catalog with `say` and the same reference voice as the live system,
      and check each take with `opp/clips.py`. `opp/render.py` runs the whole catalog through those rules with Whisper, for
      any `say`: `opp_minicpmo/render_clips.py` and `opp_stepaudio2/render_clips.py` are its two command lines.
- [ ] **The speech speed matches.** If the model has no speed control, apply `opp/speed.py` to the clips and the live voice
      alike.

## Limits

- **English only.** The stop rule of step 1 (`opp/unit.py`) and the first-word list are written for English.
- **The catalog belongs to a domain.** `languages/en_US/domains/booking/` holds the paper's booking agent: its prompt, catalog texts and
  test lines. A port records its own clips of those texts (as `opp_minicpmo/clips.json` does; `opp_stepaudio2/clips.json`
  is such a file before its first render). Another domain needs its own
  catalog: the texts load with `opp.catalog.load` whatever the model.
