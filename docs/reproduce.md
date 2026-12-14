# Running OPP on MiniCPM-o 4.5

The method (`opp/`) and its tests run anywhere with Python 3.10+ and numpy. Running the model needs a CUDA GPU. The paper's
test run used one NVIDIA A100-SXM4-80GB.

## 1. Set up the machine

```bash
git clone https://github.com/liorboord/OPP && cd OPP
bash opp_minicpmo/setup_gpu.sh
export OPP_VOICE=$PWD/.demo/assets/ref_audio/ref_en_dlc_1.wav
```

`opp_minicpmo/setup_gpu.sh` installs the model's requirements from MiniCPM-o's demo repository and downloads the pinned model
revision (`openbmb/MiniCPM-o-4_5` at `d59117d`). It writes the installed versions to `.venv/freeze.txt`.

The reference voice is the English voice from that demo repository. It is not redistributed here.

## 2. Render the clips

```bash
python opp_minicpmo/render_clips.py
```

This renders every clip in `opp_minicpmo/clips.json` (MiniCPM-o's recording of `languages/en_US/domains/booking/catalog.json`) into
`opp_minicpmo/clips/`. Each clip uses the seed and carrier `clips.json` records, and Whisper large-v3-turbo checks it. A clip that fails every try is left out, and OPP never plays it.

GPU inference is not bit-exact across GPUs and library versions. A rendered clip is therefore a new take of the same words,
with the same settings, and may not be the file the test run played. The report (`opp_minicpmo/clips/render_report.json`) shows
which clips came out identical.

## 3. Run a short call

```bash
python opp_minicpmo/smoke_call.py runs/smoke
```

The model speaks seven caller lines, then answers them twice from the same seed: once with OPP and once without (the
baseline). For each turn the script checks three things:

- step 1 leaves the model's context as it found it;
- when a clip played and step 1 read past it, the response starts with the text step 1 read;
- every turn ends in a known outcome.

`runs/smoke/report.json` holds the turns. `runs/smoke/<condition>/turnNN.wav` holds each turn as the caller hears it.

## The model's settings

`opp_minicpmo/config.py` holds every setting that changes what is heard: sampling, the speech decoder's sampling, the speech
speed, the system prompt (the agent's, from `languages/en_US/domains/booking/`; MiniCPM-o's own voice-clone instruction and
clip-rendering prompt, from `opp_minicpmo/languages/en_US.json`), and OPP's own settings (from `opp/settings.py`), including
the language (`en_US`). A reader who changes nothing runs the paper's configuration.

## Step-Audio 2 mini (not yet run)

The second implementation follows the same three steps. None of them has run on a GPU yet; the two feasibility runs
(`opp_stepaudio2/feasibility.py`, `clip_tokens.py`) have, on one A100-SXM4-80GB.

```bash
bash opp_stepaudio2/setup_gpu.sh                  # the pinned model (e36fdd5) and code (76e272b), in .stepaudio2/
python opp_stepaudio2/render_clips.py --record    # the catalog's clips in the default female voice
python opp_stepaudio2/smoke_call.py runs/stepaudio2-smoke
```

The voice is the decoder's `prompt_wav`, `assets/default_female.wav` from the model's code repository (set `OPP_VOICE` to use
another). `--record` writes each rendered clip's sha256, length and seed into `opp_stepaudio2/clips.json`. The smoke call
checks what MiniCPM-o's checks, and one more: Whisper must not hear the live voice alone say the played words again
(`said_again` in its report).
