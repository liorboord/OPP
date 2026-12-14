"""OPP on Step-Audio 2 mini (stepfun-ai/Step-Audio-2-mini): a second implementation, written but not yet run on a GPU.

Unlike MiniCPM-o, one model writes the text and the audio tokens of a response in a single interleaved stream (stream.py),
and the played words must enter its context as speech: their text interleaved 1:4 with the clip's own speech tokens.

  adapter.py           StepAudio2: opp.model.Adapter for Step-Audio 2 mini (revision e36fdd5); load() needs a CUDA GPU
  session.py           the model's context with its own KV cache, its sampler, interleaving a clip's tokens, saying a text
  stream.py            the interleaved stream of text and speech tokens; the live voice's chunks for the decoder
  config.py            the configuration: model and code, sampling, voice, the paper's prompt and response rule
  languages/en_US.json its own texts in US English
  clips.json           its clips of the booking catalog: a recording plan until render_clips.py --record fills it in
  render_clips.py      render the catalog's clips in the default female voice (opp/render.py)
  smoke_call.py        the seven-line call through OPP and the baseline, with per-turn checks
  feasibility.py       the first feasibility run (the prefix as text)
  clip_tokens.py       the second feasibility run (the clip's own speech tokens in the context)
  setup_gpu.sh         set up a GPU machine

The generic method is the `opp` package."""
