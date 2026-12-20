"""Feasibility, second run (epic #11): condition Step-Audio 2 on the clip's own speech tokens instead of its text alone.

    python opp_stepaudio2/clip_tokens.py --model MODEL_DIR --code STEP_AUDIO2_REPO OUT_DIR

The first run showed that the audio trails the text (1 text token, then 4 audio tokens), so after a text-only prefill the
model says the played words again. Here the played words enter the context as speech: the prefix's text tokens interleaved
1:4 with the clip's speech tokens, as the model itself writes them. The tokens step 1 read past the prefix are forced at
the next text positions; the model then continues freely. Per caller turn, from the same context and seed as run 1:

  clip   the model says only the prefix in a fresh context (text forced, audio free), rendered with the default female
         voice with its leading and trailing silence cut: the clip that plays
  C1     the clip's speech tokens as the model generated them
  C2     the clip as played, re-encoded by the decoder's speech tokenizer (25 Hz): the path a recorded catalog clip takes
For C1 and C2 the live voice (only the audio tokens after the clip's) is rendered and transcribed, to see whether the
played words are said again, and timed: when its first chunk is ready, against the moment the clip ends."""
import argparse
import io
import json
import pathlib
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from opp import segmentation  # noqa: E402
from opp.token_generation import DecodingStopReason  # noqa: E402
from opp_stepaudio2 import stream as S  # noqa: E402
from opp_stepaudio2.feasibility import CALLER, CHUNK, LOOKAHEAD, REVISION, SAMPLING, SYSTEM, Session, generate, read_step1  # noqa: E402,E501


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower().replace('’', "'"))


def interleave(text_ids, codes):
    """The model's own pattern: each text token followed by 4 speech tokens, while both last. Returns (seq, text_left,
    codes_left)."""
    seq, t, c = [], list(text_ids), list(codes)
    while t and len(c) >= 4:
        seq.append(t.pop(0)); seq += [S.AUDIO_0 + x for x in c[:4]]; c = c[4:]
    return seq, t, c


def generate_forced(sess, gen, text_q, audio_q, limit=700):
    """Generate with the next text positions forced to text_q and the next audio positions to audio_q (which kind comes
    next is the model's choice). Returns (ids, ms each token was ready, index in ids of the first free audio token)."""
    text_q, audio_q, out, ms, first_free = list(text_q), list(audio_q), [], [], None
    t0 = time.perf_counter()
    for _ in range(limit):
        i = sess.sample(gen)
        k = S.kind(i)
        if k == S.AUDIO and audio_q: i = S.AUDIO_0 + audio_q.pop(0)
        elif k != S.AUDIO and text_q: i = text_q.pop(0)
        elif k == S.AUDIO and first_free is None: first_free = len(out)
        ms.append(sess.sync_ms(t0))
        if i == S.EOT: break
        out.append(i); sess.feed([i])
    return out, ms, first_free


def say(sess, gen, text_ids, torch, max_audio_after=75):
    """The model says exactly text_ids: at each step it may write an audio token or the next text token; once the text is
    out, only audio, <tts_pad>, <tts_end> or the end. Returns the token stream (without the end)."""
    q, out, after = list(text_ids), [], 0
    for _ in range(600):
        allowed = torch.zeros_like(sess.logits, dtype=torch.bool)
        allowed[S.AUDIO_0:S.AUDIO_0 + 6561] = True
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


def voiced_span(x, sr, floor_db=-45, keep_ms=30):
    """(start, end) in samples without the leading and trailing silence, keeping keep_ms at each end (10 ms frames, RMS
    against the loudest frame)."""
    import numpy as np
    f = sr // 100
    n = len(x) // f
    if n == 0: return 0, len(x)
    rms = np.sqrt((x[:n * f].reshape(n, f) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms / rms.max())
    on = np.nonzero(db > floor_db)[0]
    if len(on) == 0: return 0, len(x)
    k = keep_ms // 10
    return max(0, on[0] - k) * f, min(n, on[-1] + 1 + k) * f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--model', required=True); ap.add_argument('--code', required=True)
    ap.add_argument('--seed', type=int, default=900041100); ap.add_argument('--clip-seed', type=int, default=7)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, a.code)
    import numpy as np
    import s3tokenizer
    import soundfile as sf
    import torch
    import torchaudio
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    from token2wav import Token2wav

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    lm = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()
    t2w = Token2wav(str(pathlib.Path(a.model) / 'token2wav'))
    voice = str(pathlib.Path(a.code) / 'assets' / 'default_female.wav')
    asr = pipeline('automatic-speech-recognition', model='openai/whisper-large-v3-turbo', torch_dtype=torch.float16, device='cuda')
    need = CHUNK + getattr(t2w.flow, 'pre_lookahead_len', LOOKAHEAD)

    def wav(codes):
        x, sr = sf.read(io.BytesIO(t2w(codes, prompt_wav=voice)), dtype='float32')
        return x, sr

    def hear(x, sr): return asr({'raw': x, 'sampling_rate': sr}, generate_kwargs={'language': 'en'})['text'].strip()

    def encode(x, sr):
        """The decoder's speech tokenizer on a waveform: 25 Hz codes, the codebook the model's audio tokens use."""
        y = torchaudio.functional.resample(torch.from_numpy(x).float(), sr, 16000)
        mels, lens = s3tokenizer.padding([s3tokenizer.log_mel_spectrogram(y)])
        codes, n = t2w.audio_tokenizer.quantize(mels.cuda(), lens.cuda())
        return codes[0, :int(n[0])].tolist()

    def enc(text): return tok.encode(text, add_special_tokens=False)

    lead = enc('<|BOT|>assistant\n<tts_start>')
    sess = Session(lm, torch); sess.feed(enc(f'<|BOT|>system\n{SYSTEM}<|EOT|>'))
    clips = Session(lm, torch); clips.feed(enc(f'<|BOT|>system\n{SYSTEM}<|EOT|>')); clip_base = clips.mark()
    turns = []
    for k, line in enumerate(CALLER):
        seed = a.seed + k

        def g(s=seed): return torch.Generator(device='cuda').manual_seed(s)

        sess.feed(enc(f'<|BOT|>human\n{line}<|EOT|>')); sess.feed(lead); at = sess.mark()
        r, step_ids = read_step1(sess, g(), tok); sess.back(at)
        base, base_ms = generate(sess, g()); sess.back(at)
        audio_at = [j for j, i in enumerate(base) if S.kind(i) == S.AUDIO]
        row = dict(turn=k + 1, caller=line, seed=seed, read=r.text, baseline_text=tok.decode(S.text_ids(base)),
                   baseline_first_chunk_ms=base_ms[audio_at[need - 1]] if len(audio_at) >= need else None)
        unit_complete = r.stop_reason is DecodingStopReason.UNIT_COMPLETE
        prefix = segmentation.get_first_speakable_unit(r.text)['unit'].strip() if unit_complete else None
        n_text = next((n for n in range(1, len(r.token_ids) + 1) if tok.decode(r.token_ids[:n]).strip() == prefix), None) if prefix else None
        row['prefix'] = prefix
        if n_text:
            prefix_ids, past_ids = r.token_ids[:n_text], r.token_ids[n_text:]
            # the clip: the model says only the prefix
            clips.back(clip_base); clips.feed(lead)
            said = say(clips, torch.Generator(device='cuda').manual_seed(a.clip_seed), prefix_ids, torch)
            own = S.audio_codes(said)
            x, sr = wav(own); a0, a1 = voiced_span(x, sr); xt = x[a0:a1]
            per = sr // 25                                          # samples per speech token
            own = own[a0 // per:-(-a1 // per)]                       # the tokens of the span that plays
            sf.write(out / f'turn{k + 1:02d}_clip.wav', xt, sr)
            row['clip'] = dict(heard=hear(xt, sr), seconds=round(len(xt) / sr, 2), own_codes=len(own),
                               runs=S.runs(said)[:8])
            for name, codes in (('C1', own), ('C2', encode(xt, sr))):
                seq, t_left, c_left = interleave(prefix_ids + past_ids, codes)
                t0 = time.perf_counter(); sess.feed(seq); prefill_ms = sess.sync_ms(t0)
                cont, ms, first_free = generate_forced(sess, g(), t_left, c_left)
                live = cont[first_free:] if first_free is not None else []
                live_at = [j for j, i in enumerate(cont) if S.kind(i) == S.AUDIO and first_free is not None and j >= first_free]
                ready = prefill_ms + ms[live_at[need - 1]] if len(live_at) >= need else None
                heard, secs = '', 0.0
                if S.audio_codes(live):
                    y, sr2 = wav(S.audio_codes(live)); heard = hear(y, sr2); secs = round(len(y) / sr2, 2)
                    sf.write(out / f'turn{k + 1:02d}_{name}_live.wav', y, sr2)
                    sf.write(out / f'turn{k + 1:02d}_{name}_heard.wav', np.concatenate([xt, y]), sr)
                pw, hw = words(prefix), words(heard)
                row[name] = dict(codes=len(codes), prefilled=len(seq), text_forced_after=len(t_left), codes_forced_after=len(c_left),
                                 text=tok.decode(S.text_ids(cont)), live_heard=heard, live_seconds=secs,
                                 repeats_prefix=hw[:len(pw)] == pw or (len(hw) > 0 and hw[0] == pw[-1]),
                                 starts_as_read=tok.decode(S.text_ids(seq + cont)).startswith(r.text.rstrip()),
                                 prefill_ms=prefill_ms, live_ready_ms=ready,
                                 live_ready_minus_clip_ms=round(ready - 1000 * row['clip']['seconds'], 1) if ready else None,
                                 runs=S.runs(cont)[:10])
                sess.back(at)
        turns.append(row)
        print(json.dumps({key: row.get(key) for key in ('turn', 'prefix', 'clip')} |
                         {n: {kk: row[n][kk] for kk in ('live_heard', 'repeats_prefix', 'live_ready_minus_clip_ms')}
                          for n in ('C1', 'C2') if row.get(n)}, ensure_ascii=False), flush=True)
        sess.back(at); sess.feed(base + [S.EOT])
    report = dict(model='stepfun-ai/Step-Audio-2-mini', revision=REVISION, sampling=SAMPLING, clip_seed=a.clip_seed,
                  gpu=torch.cuda.get_device_name(), turns=turns)
    (out / 'report.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print('CLIP_TOKENS_DONE')


if __name__ == '__main__':
    sys.exit(main())
