"""OPP on Step-Audio 2 mini (stepfun-ai/Step-Audio-2-mini): a second implementation, in progress (epic #11).

Unlike MiniCPM-o, one model writes the text and the audio tokens of a response in a single interleaved stream
(stream.py). Its own texts in a language (the feasibility check's system prompt) are in languages/<code>.json. The generic
method is the `opp` package."""
