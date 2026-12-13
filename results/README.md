# Results: the evaluation data behind the paper

Per-turn measurements and identifiers from the two runs the paper reports, so that the same calls can be replayed and
every figure in its evaluation can be recomputed. Measurements and identifiers only:

- **Not here:** SpokenWOZ audio or transcripts (CC BY-NC 4.0), recordings of the replayed calls (they contain the
  callers' voices), the text of the model's responses (it can repeat what a caller said, such as a name), and the judges'
  free-text notes (they can quote callers).
- **Listener ratings** from the listening test are not released for now.

```bash
python results/check_tables.py      # recomputes the paper's figures from these files and compares them
```

## The runs

| Run | Date | Conditions | Turns | In the paper |
|---|---|---|---|---|
| 66 | 2026-12-01 | `baseline`, `opp` | 653 each, 541 scored | Table I, Table II, Section IV |
| 72 | 2026-12-08 | `blind_prefix` | 653, 541 scored | Section IV, "What reading adds" |

Both runs replay the same 84 calls of the frozen SpokenWOZ test set (`test_set.csv`) to MiniCPM-o 4.5 on one A100, each
caller turn in real time and in order. In each run, every condition receives byte-identical caller audio
(`caller_pcm_sha256`). Only scored turns enter the figures. The other 112 turns are played so that the conversation
continues, and are excluded from every figure except the paragraph on excluded turns.

## Files

### `test_set.csv`: the frozen test set (653 rows, one per caller turn)

The calls and turns, and where each turn is cut from the SpokenWOZ test audio
(`ssz1111/SpokenWOZ-Test-Audio-Fixed`, revision `937f06db`, `audio_5700_test/<call>.wav`).

Selection rule, fixed before any run:
- the test split, keeping calls whose goal is a single domain, hotel or restaurant;
- each call needs at least four clean caller turns: 0.8 to 8 s of speech, no gap between words over 1.2 s, at least two
  words;
- a call is played up to its 8th caller turn, or up to its 4th clean turn when that comes later;
- clean turns are the scored ones.

| Column | Meaning |
|---|---|
| `call` | SpokenWOZ dialogue id |
| `turn` | Caller turn within the call, as played: `t01`, `t02`, ... |
| `call_index` | Position of the call in the run's playing order |
| `domain` | `hotel` or `restaurant` |
| `source_sha256` | SHA-256 of the call's SpokenWOZ audio file, before cutting |
| `gain_db` | Gain applied to the whole call, dB |
| `log_index` | Index of the turn in the SpokenWOZ dialogue log |
| `customer_turn` | Caller turn number in the full call |
| `cut_start_ms`, `cut_end_ms` | Where the turn is cut from the source audio, ms from its start |
| `scored` | 1 if the turn is scored |
| `caller_wav_sha256` | SHA-256 of the turn's WAV file (16 kHz, mono, 16-bit) |
| `caller_pcm_sha256` | SHA-256 of the same file's 16-bit samples, as logged by the runs |

Cutting: the caller's channel (channel 0) of the 8 kHz source, cut at `cut_start_ms` to `cut_end_ms`, with the call's
gain applied, and resampled to 16 kHz. The two checksums let a re-cut turn be checked against the one played.

### `run66_turns.csv`, `run72_turns.csv`: timing per turn (one row per turn and condition)

All times are in ms from the end of the caller's speech in the turn, as heard on the caller's side of the call. An
empty cell means the turn was not measured, for example a false start.

| Column | Meaning |
|---|---|
| `call`, `turn` | As in `test_set.csv` |
| `condition` | `baseline`; `opp`; or `blind_prefix`, a prefix played without reading the response (run 72) |
| `scored` | 1 if the turn is scored |
| `failed` | 1 if the system gave no response, or the turn failed (3 turns per condition, none of them scored) |
| `path` | What step 2 chose: `exact` (exact match), `first_word` (first-word clip) or `none` (no clip). Always `none` for the baseline; `blind` for a blind prefix |
| `false_start` | 1 if the system began to respond before the caller had finished: no first sound is timed |
| `response_seed` | The sampling seed of the model's response on this turn |
| `caller_pcm_sha256` | Checksum of the caller audio sent, as in `test_set.csv` |
| `ttfa_ms` | Time to first audio: the first audible system sound |
| `live_onset_ms` | Start of the live voice. With a clip, after it. Without a clip, the same as `ttfa_ms` |
| `gap_after_clip_ms` | Silence from the last sound of the clip, or the blind prefix, to the first sound of the live voice |
| `turn_detection_ms` | From the end of caller speech to the detected end of the turn |
| `continuation_ms` | Run 66 only: the paper's time to continuation (TTC), the start of the first word after the prefix or the clip |
| `continuation_measured_at` | Run 66 only: how `continuation_ms` was found (next table) |

`continuation_measured_at`:

| Value | Meaning |
|---|---|
| `live_onset` | The live voice after the clip: OPP with an exact match, or with a first-word clip |
| `recognizer` | The first word after a prefix said live, from word timestamps of faster-whisper `small.en` on the recorded system audio |
| `first_sound` | The response does not begin with a catalog prefix, or is only the prefix: its first sound |
| empty | Not measured: a false start, or the recognizer did not find the prefix words |

### `run66_judgments.csv`, `run72_judgments.csv`: judge ratings (one row per response and judge)

Two LLM judges each rated every scored response, blind to the condition. Each judge saw the call's history and the
response, with any prefix marked.

| Column | Meaning |
|---|---|
| `call`, `turn`, `condition` | The response rated |
| `response_run` | The run the response comes from. Run 72's session also rated 120 of run 66's responses again, 60 per condition, unmarked among its own; those rows have `66` |
| `judge` | `1` or `2` |
| `quality` | `good`, `acceptable` or `poor` |
| `prefix_marked` | 1 if the judge was shown a marked prefix in this response |
| `prefix_fit` | How the prefix fits the response and the caller's turn: `natural`, `awkward`, `wrong`, or `none` |
| `truncated` | The judge's flag: the response is cut off |
| `role_break` | The judge's flag: the response leaves the agent's role |
| `follow_up_question` | The judge's flag for a follow-up question in the response |

The paper's prefix-wrong shares count `prefix_fit = wrong` among responses with `prefix_marked = 1`.

## What the files reproduce

`check_tables.py` recomputes, from these files alone:
- every cell of Table I (TTFA by turn group) and the turn counts beneath it;
- Table II, and the judges' agreement and repeat ratings;
- the medians, counts and differences of Section IV: time to first audio, after the clip, excluded turns, response
  quality, and what reading adds.

It checks point estimates and counts. The paper's 95% intervals come from resampling calls, which it does not repeat.

Every figure it checks matches the paper as of 2026-12-10.

Not reproducible from these files, because each needs the text of the call:
- the 57 turns on which the blind prefix contradicted the caller;
- the count of baseline responses that began with a catalog prefix.

## Provenance and licence

The files were exported on 2026-12-10 from the run archive: each run's `report.json`, the word-timing analysis of run 66,
the judges' rating files, and the test-set manifest. The exporter builds each column from an explicit list, and
`tests/test_results.py` fails if a file has a column not listed there or a value that is not an id, a number or one of a
fixed set of words.

The licence for these data files is not decided yet. The code in this repository is Apache-2.0.
