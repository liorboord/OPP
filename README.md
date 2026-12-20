# Organic Prefix Pre-play (OPP)

Code for the paper:

> **Organic Prefix Pre-play: Masking Spoken Language Model Latency with the Response's Own First Words**<br>
> Lior Boord, Uri Malamud and Barak Or<br>
> *Paper: [doi.org/10.5281/zenodo.25448861](https://doi.org/10.5281/zenodo.25448861) (Zenodo preprint)* · *Citation: `CITATION.cff`*

## Overview

Voice assistants feel slow because of the pause before they speak. People respond about a fifth of a second after the other
person stops; a spoken dialogue system built on a language model usually takes a second or more. Published latency-masking
techniques fill this pause with speech from outside the response: pre-recorded phrases, prefixes drafted by an auxiliary
model, or cached full responses. Such non-organic speech adds extraneous words, may disagree with the response, or replaces it
altogether.

OPP masks the pause with organic speech: the response's own first words, with no auxiliary model and no additional training.
A spoken language model that writes text before speech has its first words as text well before it can say them. OPP reads
them, plays a pre-recorded clip of that response prefix in the model's own voice, and prefills the played words, so the model
continues from where the clip ends. On replayed booking calls, the median time to first audio fell from 1.53 s to 0.56 s.

This repository has the method (`opp/`), the paper's booking agent (`languages/en_US/domains/booking/`) and the reference
implementation on MiniCPM-o 4.5 (`opp_minicpmo/`). To run OPP on another model, see [`docs/porting.md`](docs/porting.md).

## Demo

**Without OPP**

https://github.com/user-attachments/assets/faa209ae-e4c6-4bfe-a249-b7e0400b0f37

**With OPP**

https://github.com/user-attachments/assets/ad3aed40-48f8-4a5d-a508-d330d375a8c1

*One caller turn from SpokenWOZ, answered by MiniCPM-o 4.5 on one A100, recorded twice: without OPP and with it. The response
is the same, word for word. Caller audio: [SpokenWOZ](https://spokenwoz.github.io/) (CC BY-NC 4.0), shown as recorded.
How the videos are made: [`demo/`](demo/).*

## How it works

<p align="center">
  <img src="docs/figures/fig2_architecture.png" width="460" alt="Flow diagram. Caller speech goes to the audio encoder and to turn detection, then to the LLM backbone. OPP step 1 reads the first text tokens, step 2 selects a clip (exact match, first word, or no match), and step 3 prefills the played words and resumes generation. The clip is played first; the live voice follows from the speech token decoder and the flow-matching decoder.">
</p>

*Figure 2 of the paper: the baseline system (gray) and OPP (blue).*

1. **Read** ([`opp/token_generation.py`](opp/token_generation.py)): read the response's first text tokens, before any audio exists.
2. **Select** ([`opp/clip_selection.py`](opp/clip_selection.py)): pick the clip of the same prefix, or of the first word with a hesitation, or no
   clip. A clip is played at once.
3. **Resume** ([`opp/continuation.py`](opp/continuation.py)): prefill the played words, so that only the continuation is synthesized. The clip
   masks the startup of the speech token decoder.

## Abstract

<!-- verbatim: the paper -->
In conversation, humans begin to respond about a fifth of a second after the other speaker stops. Spoken dialogue systems
built on language models typically take a second or more, because each response must be generated before its first sound can
be played. Most published latency-masking techniques fill this delay with speech that originates outside the response, such
as pre-recorded fillers, prefixes drafted by an auxiliary model, or cached full responses. Such non-organic speech adds
extraneous words, may disagree with the response, or replaces it altogether. We propose organic prefix pre-play (OPP), a
method that masks this delay using the response's own first words, without an auxiliary model or additional training. It
builds on prefix concentration, largely overlooked in latency masking: a small set of prefixes opens most responses, so clips
recorded in advance can cover most turns. In spoken language models that generate text before speech, text tokens are
available well before speech synthesis begins. OPP reads the model's first text tokens as they are generated and, when they
match a clip of the response prefix or of the first word, plays the clip immediately in the model's own voice. It then
prefills the played words, so that the speech token decoder synthesizes only the continuation. On SpokenWOZ booking calls
replayed in real time to MiniCPM-o 4.5, OPP played a clip on 75.6% of turns and reduced median time to first audio from 1.53
s to 0.56 s. Prefilling the played words instead of synthesizing them again cut the initial-to-main gap (the silence after
the clip) and the time to continuation by a median of 0.84 s. OPP met the LLM-judge quality criterion set before the run, and
in a blind listening test its responses were rated more natural and more responsive. We release the code, prefix catalog, and
per-turn results.
<!-- /verbatim -->

> **Scope.** This repository is a reference implementation and a demo of the method, with the paper's evaluation data. The
> evaluation data in `results/` are per-turn timings, seeds, judge ratings and the ids of the replayed SpokenWOZ calls:
> `python results/check_tables.py` recomputes the paper's timing and quality figures from them. The server, the replay
> runner and the scoring scripts used in the paper's test runs are not part of it.

## Layout

The repository has three parts: **`opp/`**, the method, for any spoken language model that has the paper's three
capabilities, with the words it needs in each language (`opp/languages/`); **`languages/`**, the domains in each language,
such as the paper's booking agent (`languages/en_US/domains/booking/`); and **`opp_minicpmo/`**, the reference
implementation on MiniCPM-o 4.5, which is the system the paper measured.

### `opp/`: the method (numpy only)

| Path | What |
|---|---|
| `opp/response.py` | **Start here.** One turn, end to end: read, select, play, resume. |
| `opp/model.py` | What OPP needs of a model: the capabilities an adapter provides, plus the optional parts of a full system. |
| `opp/token_generation.py` | Step 1: read the response's first text tokens before any audio. |
| `opp/segmentation.py` | The stop rule of step 1: the response's first speakable unit. |
| `opp/clip_selection.py` | Step 2: exact match, else first-word clip, else none; the no-repeat and first-word limits. |
| `opp/continuation.py` | Step 3: prefill the played words and resume generation from them. |
| `opp/audio_join.py` | The clip, then the live voice, with the leading silence of the live voice removed. |
| `opp/settings.py` | OPP's own settings, with the paper's values as defaults, and the language (`en_US`). |
| `opp/language.py` | Loading a language's words from `opp/languages/`. |
| `opp/catalog.py` | Loading a prefix catalog and rotating first-word clips. |
| `opp/clip_rendering.py` | How a clip is made and checked: said whole, cut at the pause after its comma, or a first word with a hesitation. |
| `opp/speech_speed.py` | Speech speed for a model without its own (0.9 in the paper), applied to clips and the live voice alike. |

### `opp/languages/` and `languages/`: words and domains

The method's code holds no words of any language: they ship with it in `opp/languages/`. A domain is not part of the method,
so it lives at the repository root, under its language. See [`opp/languages/README.md`](opp/languages/README.md) to add a
language.

| Path | What |
|---|---|
| `opp/languages/en_US/language.json` | The US English words OPP's rules use: interjections, acknowledgments, contractions and response families (step 1's unit), greetings (step 2), and how a recognizer's transcript of a clip is read. |
| `languages/en_US/domains/booking/catalog.json` | The paper's domain. The frozen prefix catalog (version `2026-11-24.1`): the prefix texts, the first-word list and its hesitation forms, the guard list. Texts only. |
| `languages/en_US/domains/booking/prompt.txt`, `response_rule.txt` | The agent's system prompt, verbatim. |
| `languages/en_US/domains/booking/caller_lines.txt` | The caller's lines of the smoke call. |

### `opp_minicpmo/`: the reference implementation (CUDA GPU)

| Path | What |
|---|---|
| `opp_minicpmo/adapter.py` | `opp/model.py` for MiniCPM-o 4.5 (revision `d59117d`). |
| `opp_minicpmo/config.py` | The paper's configuration in one place: change nothing to reproduce the paper's setup. |
| `opp_minicpmo/languages/en_US.json` | Its own texts in US English, as frozen for the paper's run: the voice-clone instruction, the clip-rendering prompt and request, and Whisper's language and hesitation prompt. Read by `config.py`. |
| `opp_minicpmo/clips.json` | MiniCPM-o's clips of the booking catalog: each clip's file, sha256 and length, and the seed and carrier it was rendered with. |
| `opp_minicpmo/render_clips.py` | Renders those clips with your copy of the model and the reference voice. The clips are not distributed. |
| `opp_minicpmo/smoke_call.py` | A short call through OPP and the baseline, with per-turn checks and audio to listen to. |
| `opp_minicpmo/check_run_records.py` | Checks that `opp/` makes the same decisions as the server that produced the paper's numbers. |
| `opp_minicpmo/setup_gpu.sh` | Sets up a GPU machine. |

### `opp_stepaudio2/`: a second implementation, in progress (CUDA GPU)

| Path | What |
|---|---|
| `opp_stepaudio2/stream.py` | Step-Audio 2 mini's interleaved stream of text and audio tokens. No torch: tested on a CPU. |
| `opp_stepaudio2/feasibility.py` | Whether OPP can run on Step-Audio 2 mini: one scripted call, answering the four questions of the feasibility check. |
| `opp_stepaudio2/clip_tokens.py` | The second feasibility run: the played words enter the context as the clip's own speech tokens. |
| `opp_stepaudio2/languages/en_US.json` | The feasibility check's system prompt in US English. |
| `opp_stepaudio2/setup_gpu.sh` | Sets up a GPU machine. |

### Other

| Path | What |
|---|---|
| `demo/` | Two short videos of one turn, with and without OPP, drawn like the paper's Figure 1 (`make_video.py`, `turn.json`). |
| `results/` | The evaluation data: the frozen test set by id, per-turn timings and judge ratings of the paper's two runs, and `check_tables.py`, which recomputes the paper's figures from them. No audio or text. |
| `docs/figures/` | The paper's Figure 2, shown above. |
| `docs/porting.md` | Running OPP on another model: what an adapter must provide. |
| `docs/porting_example.py` | A minimal port: a scripted model with no audio, run through `opp.response` on a CPU. |
| `docs/reproduce.md` | Setting up a GPU machine, rendering the clips, and running the smoke call. |
| `tests/` | Unit tests for reading, matching, selection, prefilling, joining, the speech speed, the clip rules, the sampler and the example. |

## Quick check (no GPU)

```bash
pip install -e '.[test]'
python -m pytest -q tests
python docs/porting_example.py
```

## Related repositories

What this repository uses. None of it is redistributed here: each is downloaded from its source at the revision given.

| Repository | What it is | Used by |
|---|---|---|
| [`openbmb/MiniCPM-o-4_5`](https://huggingface.co/openbmb/MiniCPM-o-4_5) (Hugging Face), revision `d59117d` | MiniCPM-o 4.5, the model the paper measured | `opp_minicpmo/` |
| [`OpenBMB/MiniCPM-V`](https://github.com/OpenBMB/MiniCPM-V) | MiniCPM-o's code and documentation | `opp_minicpmo/` |
| [`OpenBMB/MiniCPM-o-Demo`](https://github.com/OpenBMB/MiniCPM-o-Demo) | MiniCPM-o's demo; its `assets/ref_audio/ref_en_dlc_1.wav` is the reference voice of the system and of every clip | `opp_minicpmo/` |
| [`stepfun-ai/Step-Audio-2-mini`](https://huggingface.co/stepfun-ai/Step-Audio-2-mini) (Hugging Face), revision `e36fdd5` | Step-Audio 2 mini, the second implementation's model | `opp_stepaudio2/` |
| [`stepfun-ai/Step-Audio2`](https://github.com/stepfun-ai/Step-Audio2) | Step-Audio 2's code | `opp_stepaudio2/` |
| [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) (Hugging Face) | The recognizer that checks every clip | `opp_minicpmo/render_clips.py`, `opp_stepaudio2/` |
| [`SYSTRAN/faster-whisper`](https://github.com/SYSTRAN/faster-whisper), model [`small.en`](https://huggingface.co/Systran/faster-whisper-small.en) | Word timing for the time to continuation (TTC) in run 66 | `results/` |
| [SpokenWOZ](https://spokenwoz.github.io/); test audio [`ssz1111/SpokenWOZ-Test-Audio-Fixed`](https://huggingface.co/datasets/ssz1111/SpokenWOZ-Test-Audio-Fixed) (Hugging Face), revision `937f06db` | The booking calls of the test set (CC BY-NC 4.0) | `results/` |

## Licence

Code: Apache-2.0 (`LICENSE`). Third-party components and their licences: `NOTICE`.

## Citation

See `CITATION.cff`.
