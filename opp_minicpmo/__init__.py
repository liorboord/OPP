"""OPP on MiniCPM-o 4.5: the reference implementation, and the system the paper measured.

  adapter.py           MiniCPMoAdapter: opp.model.ModelAdapter for MiniCPM-o 4.5 (revision d59117d); needs a CUDA GPU
  config.py            the paper's configuration: model, sampling, speech decoder, voice, turn taking, prompt
  languages/en_US.json its own texts in US English: voice-clone instruction, clip-rendering prompt, Whisper's prompt
  clips.json           its clips of the booking catalog (languages/en_US/domains/booking/), as played in the paper's test run
  render_clips.py      render the catalog's clips with your copy of the model and the reference voice
  smoke_call.py        a short scripted call through OPP and the baseline, with per-turn checks
  check_run_records.py check that opp/ makes the test run's decisions, from the run's server records
  setup_gpu.sh         set up a GPU machine

Install with `pip install -e .[minicpmo]`. The generic method is the `opp` package."""
