"""The model's context and its sampler, shared by the adapter and the feasibility scripts.

The model's Hugging Face forward() keeps no KV cache (past_key_values=None): it re-runs the whole sequence for every token.
Session runs the model's Qwen2 body with its own DynamicCache instead, which also gives step 1 its rollback: mark() a point,
back() to it. Sampling is the model's examples' (temperature, top-k, top-p, and a repetition penalty on every id in the
context, as Hugging Face's generate applies it to the whole input).

interleave and say_ids are the two ways the played words enter the context as speech (feasibility run 2, clip_tokens.py):
the prefix's text tokens interleaved 1:4 with the clip's speech tokens, as the model itself writes them; and the model saying
a given text (text forced, audio free), which renders a clip.

Session and say_ids need torch and the model (GPU); interleave is pure."""
import time

from opp_stepaudio2 import stream as S

N_CODES = 6561          # the speech tokenizer's codebook (S3 tokenizer v2): the audio ids the model writes
TEXT_PER_AUDIO = 4      # the model's own pattern: 1 text token, then 4 audio tokens


class Session:
    """The model's context as a token list and a KV cache; sampling as in the model's examples. GPU."""

    def __init__(self, lm, torch, sampling):
        self.lm, self.torch, self.sampling = lm, torch, sampling
        from transformers import DynamicCache
        self.cache, self.ids, self.logits = DynamicCache(), [], None

    def feed(self, ids, embeds=None):
        """Put ids into the context. embeds: their input embeddings, when they are not the ids' own (the caller's audio)."""
        t = self.torch
        with t.no_grad():
            if embeds is None: embeds = self.lm.model.embed_tokens(t.tensor([list(ids)], device=self.lm.device))
            h = self.lm.model(inputs_embeds=embeds, past_key_values=self.cache, use_cache=True)[0]
            self.logits = self.lm.lm_head(h[:, -1]).float()[0]
        self.ids += list(ids)

    def mark(self):
        """A point to return to: the context's length and its next-token logits, kept as they were (re-feeding a token
        instead could shift bf16 logits and change what is sampled)."""
        return len(self.ids), self.logits.clone()

    def back(self, mark):
        n, logits = mark
        self.cache.crop(n); self.ids = self.ids[:n]; self.logits = logits.clone()

    def length(self):
        """The context's length in the KV cache (it must equal len(ids))."""
        return self.cache.get_seq_length()

    def sample(self, gen):
        t, s = self.torch, self.sampling
        x = self.logits.clone()
        seen = t.tensor(sorted(set(self.ids)), dtype=t.long, device=x.device)
        v = x[seen]; x[seen] = t.where(v < 0, v * s['repetition_penalty'], v / s['repetition_penalty'])
        x = x / s['temperature']
        kth = t.topk(x, s['top_k']).values[-1]; x[x < kth] = -float('inf')
        p, order = t.sort(t.softmax(x, -1), descending=True)
        drop = t.cumsum(p, -1) - p > s['top_p']; p[drop] = 0
        return int(order[t.multinomial(p / p.sum(), 1, generator=gen)])

    def sync_ms(self, t0):
        self.torch.cuda.synchronize(); return round((time.perf_counter() - t0) * 1000, 1)


def interleave(text_ids, codes, per=TEXT_PER_AUDIO):
    """The model's own pattern: each text token followed by `per` speech tokens, while both last. codes are speech codes
    (0..6560), returned as audio ids. Returns (seq, text_left, codes_left): what is left is forced as generation goes on."""
    seq, t, c = [], list(text_ids), list(codes)
    while t and len(c) >= per:
        seq.append(t.pop(0)); seq += [S.AUDIO_0 + x for x in c[:per]]; c = c[per:]
    return seq, t, c


def say_ids(sess, gen, text_ids, torch, max_audio_after=75):
    """The model says exactly text_ids: at each step it may write an audio token or the next text token; once the text is
    out, only audio, <tts_pad>, <tts_end> or the end, and at most max_audio_after audio tokens more. Returns the token stream
    (without the end). GPU."""
    q, out, after = list(text_ids), [], 0
    for _ in range(600):
        allowed = torch.zeros_like(sess.logits, dtype=torch.bool)
        allowed[S.AUDIO_0:S.AUDIO_0 + N_CODES] = True
        if q: allowed[q[0]] = True
        else: allowed[[S.TTS_PAD, S.TTS_END, S.EOT]] = True
        keep = sess.logits.clone(); sess.logits[~allowed] = -float('inf')
        i = sess.sample(gen); sess.logits = keep
        if i == S.EOT: break
        if q and i == q[0]: q.pop(0)
        if not q and S.kind(i) == S.AUDIO:
            after += 1
            if after > max_audio_after: break
        out.append(i); sess.feed([i])
    return out
