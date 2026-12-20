"""Can OPP run on Step-Audio 2 mini? One scripted call on a GPU, answering the four questions of epic #11.

    python opp_stepaudio2/feasibility.py --model MODEL_DIR --code STEP_AUDIO2_REPO OUT_DIR

For each caller line (text, not audio: the question is about the response) the script, from the same context and seed:
  read       runs step 1 (opp.token_generation) through the interleaved stream: the text it reads, how long it takes, and the context
             afterwards (it must be as before)
  baseline   generates the whole response: its interleaving pattern (question 1), and when the first audio chunk is ready
             (25 speech tokens plus the decoder's look-ahead), against step 1's time (question 2)
  A          the response's first unit fed as text only, then free generation (question 3, option A)
  B          the stream step 1 generated up to the unit's last text token (text and audio tokens), then free (option B)
  B+read     the whole stream step 1 generated, then free: what OPP would do, continuing from the tokens read (question 4)
Each continuation's audio is rendered with the default female voice and transcribed by Whisper, so the report shows whether
the played words are said again. Writes report.json and the audio to OUT_DIR.

The model's own forward() keeps no cache (it re-runs the whole sequence each token), so this script runs its Qwen2 body
with a DynamicCache, which also gives step 1 its rollback."""
import argparse
import io
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from opp import segmentation, token_generation  # noqa: E402
from opp.settings import LANGUAGE  # noqa: E402
from opp_stepaudio2 import stream as S  # noqa: E402

REVISION = 'e36fdd5d71e0ea22f09dd94bbab9bfc544ca1e36'
CALLER = (ROOT / 'languages' / LANGUAGE / 'domains' / 'booking' / 'caller_lines.txt').read_text().strip().splitlines()   # the smoke call's seven lines
TEXT = json.loads((ROOT / 'opp_stepaudio2' / 'languages' / f'{LANGUAGE}.json').read_text(encoding='utf-8'))
SYSTEM = TEXT['system_prompt']      # this check's own prompt, as it ran (languages/<LANGUAGE>.json)
SAMPLING = dict(temperature=0.7, top_k=50, top_p=0.9, repetition_penalty=1.05)   # the model's own examples; top_k: HF default
CHUNK, LOOKAHEAD = 25, 3


class Session:
    """The model's context as a token list and a KV cache; sampling as in the model's examples."""

    def __init__(self, lm, torch):
        self.lm, self.torch = lm, torch
        from transformers import DynamicCache
        self.cache, self.ids, self.logits = DynamicCache(), [], None

    def feed(self, ids):
        t = self.torch
        x = t.tensor([ids], device=self.lm.device)
        with t.no_grad():
            h = self.lm.model(inputs_embeds=self.lm.model.embed_tokens(x), past_key_values=self.cache, use_cache=True)[0]
            self.logits = self.lm.lm_head(h[:, -1]).float()[0]
        self.ids += list(ids)

    def mark(self):
        """A point to return to: the context's length and its next-token logits, kept as they were (re-feeding a token
        instead could shift bf16 logits and change what is sampled)."""
        return len(self.ids), self.logits.clone()

    def back(self, mark):
        n, logits = mark
        self.cache.crop(n); self.ids = self.ids[:n]; self.logits = logits.clone()

    def sample(self, gen):
        t, s = self.torch, SAMPLING
        x = self.logits.clone()
        seen = t.tensor(sorted(set(self.ids)), device=x.device)
        v = x[seen]; x[seen] = t.where(v < 0, v * s['repetition_penalty'], v / s['repetition_penalty'])
        x = x / s['temperature']
        kth = t.topk(x, s['top_k']).values[-1]; x[x < kth] = -float('inf')
        p, order = t.sort(t.softmax(x, -1), descending=True)
        drop = t.cumsum(p, -1) - p > s['top_p']; p[drop] = 0
        return int(order[t.multinomial(p / p.sum(), 1, generator=gen)])

    def sync_ms(self, t0):
        self.torch.cuda.synchronize(); return round((time.perf_counter() - t0) * 1000, 1)


def generate(sess, gen, limit=700):
    """Free generation to <|EOT|>: (ids, ms at which each token was ready)."""
    out, ms, t0 = [], [], time.perf_counter()
    for _ in range(limit):
        i = sess.sample(gen); ms.append(sess.sync_ms(t0))
        if i == S.EOT: break
        out.append(i); sess.feed([i])
    return out, ms


def read_step1(sess, gen, tok):
    """Step 1 through the stream: (opp.token_generation's result, every token step 1 generated)."""
    gen_ids = []

    def sample():
        i = sess.sample(gen); gen_ids.append(i); return i

    def feed(i): sess.feed([i])

    def step(ids):
        if ids is not None: sess.feed(ids)
        i, _ = S.next_text(sample, feed)
        return i

    r = token_generation.generate_text_tokens(step, lambda ids: tok.decode(ids), {S.EOT})
    return r, gen_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--model', required=True); ap.add_argument('--code', required=True)
    ap.add_argument('--seed', type=int, default=900041100); ap.add_argument('--voice', default=None)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, a.code)
    import soundfile as sf
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    from token2wav import Token2wav

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    lm = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()
    t2w = Token2wav(str(pathlib.Path(a.model) / 'token2wav'))
    voice = a.voice or str(pathlib.Path(a.code) / 'assets' / 'default_female.wav')
    asr = pipeline('automatic-speech-recognition', model='openai/whisper-large-v3-turbo', torch_dtype=torch.float16, device='cuda')

    def render(ids, name):
        codes = S.audio_codes(ids)
        if not codes: return '', 0.0
        x, sr = sf.read(io.BytesIO(t2w(codes, prompt_wav=voice)), dtype='float32')
        sf.write(out / f'{name}.wav', x, sr)
        heard = asr({'raw': x, 'sampling_rate': sr}, generate_kwargs={'language': 'en'})['text'].strip()
        return heard, round(len(x) / sr, 2)

    def enc(text): return tok.encode(text, add_special_tokens=False)

    sess = Session(lm, torch)
    sess.feed(enc(f'<|BOT|>system\n{SYSTEM}<|EOT|>'))
    lead = enc('<|BOT|>assistant\n<tts_start>')
    assert S.TTS_START in lead and S.BOT in lead, f'special tokens not parsed: {lead}'
    turns = []
    for k, line in enumerate(CALLER):
        seed = a.seed + k
        sess.feed(enc(f'<|BOT|>human\n{line}<|EOT|>'))
        sess.feed(lead); at = sess.mark(); before = list(sess.ids)

        def g(): return torch.Generator(device='cuda').manual_seed(seed)

        # step 1
        t0 = time.perf_counter()
        r, step_ids = read_step1(sess, g(), tok)
        read_ms = sess.sync_ms(t0)
        sess.back(at)
        rolled_back = sess.ids == before and sess.cache.get_seq_length() == len(before)

        # baseline: the whole response from the same seed
        base, base_ms = generate(sess, g())
        audio_at = [j for j, i in enumerate(base) if S.kind(i) == S.AUDIO]
        need = CHUNK + getattr(t2w.flow, 'pre_lookahead_len', LOOKAHEAD)
        first_chunk_ms = base_ms[audio_at[need - 1]] if len(audio_at) >= need else None
        base_text = tok.decode(S.text_ids(base))
        heard_base, dur = render(base, f'turn{k + 1:02d}_baseline')
        sess.back(at)

        # the prefix: the response's first unit, as step 1 read it
        unit_complete = r.stop_reason is token_generation.DecodingStopReason.UNIT_COMPLETE
        prefix = segmentation.get_first_speakable_unit(r.text)['unit'].strip() if unit_complete else None
        row = dict(turn=k + 1, caller=line, seed=seed, read=r.text, read_tokens=len(r.token_ids), read_closed=unit_complete,
                   read_ms=read_ms, read_generated=len(step_ids), read_audio_tokens=sum(S.kind(i) == S.AUDIO for i in step_ids),
                   rolled_back=rolled_back, baseline_text=base_text, baseline_heard=heard_base, baseline_s=dur,
                   baseline_runs=S.runs(base)[:24], first_audio_chunk_ms=first_chunk_ms,
                   starts_as_read=base_text.startswith(r.text.rstrip()), prefix=prefix)
        if prefix:
            n_text = next((n for n in range(1, len(r.token_ids) + 1) if tok.decode(r.token_ids[:n]).strip() == prefix), None)
            played = prefix[:-1] + ',' if prefix[-1] in '.!' else prefix
            for name, ctx in (('A', enc(played)),
                              ('B', S.upto_text(step_ids, n_text) if n_text else None),
                              ('B_read', step_ids)):
                if ctx is None: row[name] = None; continue
                sess.feed(ctx)
                cont, _ = generate(sess, g())
                heard, dur = render(cont, f'turn{k + 1:02d}_{name}')
                row[name] = dict(text=tok.decode(S.text_ids(cont)), heard=heard, seconds=dur,
                                 audio_in_context=sum(S.kind(i) == S.AUDIO for i in ctx), runs=S.runs(cont)[:12])
                sess.back(at)
        turns.append(row)
        print(json.dumps({key: row[key] for key in ('turn', 'read', 'read_ms', 'first_audio_chunk_ms', 'prefix')}), flush=True)

        # the baseline response becomes the call's history
        sess.back(at); sess.feed(base + [S.EOT])
    report = dict(model='stepfun-ai/Step-Audio-2-mini', revision=REVISION, sampling=SAMPLING, voice=pathlib.Path(voice).name,
                  gpu=torch.cuda.get_device_name(), turns=turns)
    (out / 'report.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print('FEASIBILITY_DONE')


if __name__ == '__main__':
    sys.exit(main())
