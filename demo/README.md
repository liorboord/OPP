# Demo: one turn, with and without OPP

Two short videos of the same turn, drawn in the paper's Figure 1 style and colours:

- **Without OPP.** The caller speaks, then there is silence until the live voice starts.
- **With OPP.** Step 1 reads the response's first tokens, and step 2 finds "Of course." in the prefix catalog. Its clip leaves the catalog, drops into the timeline and plays at once; the live voice follows it.

Both videos show one SpokenWOZ caller turn replayed in real time to MiniCPM-o 4.5 on one A100, in two calls:
- **The caller audio** is the same file in both calls: the caller's own recording from SpokenWOZ (CC BY-NC 4.0), a
  request to find a restaurant. It is telephone audio, so it sounds narrower than the agent.
- **The response** came out word for word the same: "Of course, I'd be happy to help you find a great restaurant. What
  kind of cuisine are you in the mood for?"
- **Time to first audio:** 0.62 s with OPP, 1.99 s without.

The audio is what the caller heard. Each block on the timeline starts where its audio becomes audible, measured from the
recording.

## Making the videos

`turn.json` holds the turn: its text, the catalog shown, and the times the call logged. The audio is not in the repository
(the voice's terms are not settled), so pass your own recordings:

```bash
pip install -e '.[demo]'      # and ffmpeg
python demo/make_video.py demo/turn.json opp      --caller caller.wav --heard opp_heard.wav      -o opp.mp4
python demo/make_video.py demo/turn.json baseline --caller caller.wav --heard baseline_heard.wav -o baseline.mp4
python demo/make_video.py demo/turn.json opp ... -o frame.png --still 0.45     # one frame, for checking
```

- `caller.wav`: the caller's turn.
- `*_heard.wav`: the agent's audio, from first audio on. With OPP, the clip comes first and then the live voice; `clip_ms` in
  `turn.json` says where they split.
- Both videos use one time axis, so they line up when shown one above the other.
