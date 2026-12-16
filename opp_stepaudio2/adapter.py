"""Step-Audio 2 mini (revision e36fdd5) through OPP: opp.model.Adapter, built on the two feasibility runs.

One model writes a response's text and audio tokens in a single stream, 1 text token then 4 audio tokens (stream.py); the
decoder (token2wav) speaks the audio tokens in the voice of a prompt_wav. The context is a Session (session.py): the model's
Qwen2 body with its own KV cache, so a point can be marked and returned to.

  read      step 1. The response is generated as it would be, from the same context, sampler and seed; the audio tokens on
            the way are fed but never decoded, and the text tokens are handed to opp.reader one by one. The context is
            returned to its mark afterwards, logits included, so the response draws exactly what was read.
  respond   step 3. The played words enter the context as speech: the prefill's text tokens, then the tokens step 1 read
            past it (forced_ids), interleaved 1:4 with the clip's speech tokens (the played clip re-encoded by the decoder's
            speech tokenizer: condition C2 of feasibility run 2). Text or speech tokens left over are forced at the next
            positions of their kind (the model chooses which kind comes next); then sampling is free. Only the speech
            tokens sampled freely are the live voice: they stream through token2wav in chunks of 25 plus the look-ahead.
            Prefilling the played words as text alone fails on this model (feasibility run 1): it says them again.

The repetition penalty acts on every id in the context, as Hugging Face's generate applies it; earlier responses are in the
context, so the `history` argument is not needed and is ignored. The caller's audio enters the context directly, through
the model's audio encoder (there is no recognizer in front); hear() takes a whole caller turn at its last chunk.

The assistant turn's lead-in (<|BOT|>assistant\\n<tts_start>) is fed when the caller's turn ends, so step 1 and the response
start from one and the same context; a response closes its turn with <|EOT|>.

StepAudio2.load() needs a CUDA GPU, the model, and its code repository (setup_gpu.sh). The adapter's own logic reaches the
model only through Model, Voice and Session, so tests run it on a CPU with scripted stand-ins (tests/test_stepaudio2_adapter.py);
Model, Voice and Session themselves are GPU-only and untested until a GPU run."""
import importlib.util
import io
import os
import pathlib
import sys
from contextlib import contextmanager

import numpy as np

from opp.model import Adapter
from opp.resume import EmptyFirstChunk
from opp_stepaudio2 import config, session as SS, stream as S

SR_IN = 16000                         # the model hears 16 kHz
SR_OUT = 24000                        # token2wav speaks 24 kHz
LEAD = '<|BOT|>assistant\n<tts_start>'
SEGMENT_S = 25                        # the audio encoder takes the caller's audio in pieces of at most 25 s


def chat(role, text=''):
    """A turn of the model's chat template, closed: <|BOT|>role\\ntext<|EOT|>."""
    return f'<|BOT|>{role}\n{text}<|EOT|>'


class StepAudio2(Adapter):
    """Step-Audio 2 mini through OPP. model: a Model (or a stand-in); voice: a Voice (or a stand-in). StepAudio2.load()
    makes both from the pinned model and code."""
    stop_ids = frozenset({S.EOT})
    # never forced: the end of a turn and the stream's markers (step 1 reads only text tokens, so forced_ids hold none)
    unforceable_ids = frozenset({S.EOT, S.BOT, S.TTS_START, S.TTS_END, S.TTS_PAD})

    def __init__(self, model, voice, system=config.SYSTEM, sampling=config.SAMPLING, audio_chunk=config.VOICE['audio_chunk'],
                 clip_max_audio_after=config.CLIP_MAX_AUDIO_AFTER):
        self.model, self.voice, self.system, self.sampling = model, voice, system, dict(sampling)
        self.audio_chunk, self.clip_max_audio_after = audio_chunk, clip_max_audio_after
        self.lead = model.encode(LEAD)
        self.sess, self.open = None, False         # open: the assistant turn's lead-in is in the context
        self._heard, self._start, self._gen = [], None, None
        self._clip_sess, self._clip_base = None, None

    @classmethod
    def load(cls, model_dir=None, code_dir=None, voice=None, **kw):
        """The pinned model (from model_dir, else the Hugging Face cache at config.MODEL's revision) and its code repository
        (code_dir, else config.CODE_DIR). voice: the decoder's prompt_wav (else config.voice_path()). GPU."""
        model_dir = pathlib.Path(model_dir or _snapshot())
        code_dir = pathlib.Path(code_dir or config.CODE_DIR)
        sampling = kw.get('sampling', config.SAMPLING)
        return cls(Model.load(model_dir, code_dir, sampling), Voice.load(model_dir, code_dir, voice or config.voice_path()), **kw)

    # -- a call ------------------------------------------------------------------------------------------------------------------

    def new_call(self, sid='call'):
        """A fresh context with the system prompt. The voice is the decoder's: the model does not hear it."""
        self.sess = self.model.session()
        self.sess.feed(self.model.encode(chat('system', self.system)))
        self.open, self._heard, self._start, self._gen = False, [], None, None

    def hear(self, pcm16, last):
        """One chunk of the caller's audio (int16, 16 kHz). The turn enters the context at its last chunk, whole, and the
        assistant turn opens."""
        self._heard.append(np.asarray(pcm16, np.int16).reshape(-1))
        if not last: return
        ids, embeds = self.model.caller_turn(np.concatenate(self._heard))
        self._heard = []
        self.sess.feed(ids, embeds)
        self._open_turn()

    def hear_text(self, text):
        """The caller's turn as text instead of audio (as the feasibility runs fed it)."""
        self.sess.feed(self.model.encode(chat('human', text)))
        self._open_turn()

    def context_length(self):
        return self.sess.length()

    def decode(self, ids):
        return self.model.decode([i for i in ids if S.kind(i) == S.TEXT])

    def _open_turn(self):
        if not self.open:
            self.sess.feed(self.lead); self.open = True

    def _close_turn(self):
        self.sess.feed([S.EOT]); self.open = False

    # -- step 1 --------------------------------------------------------------------------------------------------------------------

    @contextmanager
    def read(self, seed=None, history=()):
        sess, gen = self.sess, self.model.generator(seed)
        at, was_open = sess.mark(), self.open

        def step(ids):
            if ids is None: self._open_turn()
            else: sess.feed(list(ids))
            i, _ = S.next_text(lambda: sess.sample(gen), lambda t: sess.feed([t]))
            return i

        try: yield step
        finally:
            sess.back(at); self.open = was_open

    # -- step 3 --------------------------------------------------------------------------------------------------------------------

    def start_response(self, seed=None):
        """Before the live voice: the point `rollback` returns to, and the response's generator, seeded as step 1's was."""
        self._start = (self.sess.mark(), self.open)
        self._gen = self.model.generator(seed)

    def rollback(self):
        if self._start is None: return
        mark, was_open = self._start
        self.sess.back(mark); self.open = was_open

    def respond(self, prefill=None, forced_ids=(), history=(), clip=None):
        """See the module docstring. clip: the played clip's audio file, needed whenever prefill is given."""
        sess = self.sess
        if self._gen is None: self._gen = self.model.generator(None)
        self._open_turn()
        prefill_ids = self.model.encode(prefill) if prefill else []
        text_q, audio_q, live_text = prefill_ids + list(forced_ids), [], []
        prefill_left = 0                       # prefill tokens still to force: the clip was too short to carry them all
        if prefill:
            if clip is None:
                raise ValueError('Step-Audio 2 must hear the played words: respond needs the clip that played (clip=path)')
            seq, text_q, audio_q = SS.interleave(text_q, self.voice.codes(clip))
            if seq: sess.feed(seq)
            placed = S.text_ids(seq)
            prefill_left = max(0, len(prefill_ids) - len(placed))
            live_text = placed[len(prefill_ids):]
        chunks = S.Chunker(self.audio_chunk, self.voice.lookahead)
        self.voice.start()
        made, sent, closed = 0, '', False

        def text_since():
            nonlocal sent
            t = self.model.decode(live_text)
            new, sent = (t[len(sent):] if t.startswith(sent) else t), t
            return new

        try:
            for _ in range(self.sampling['max_new_tokens']):
                i = sess.sample(self._gen)
                k, free, is_prefill = S.kind(i), False, False
                if k == S.AUDIO and audio_q: i = S.AUDIO_0 + audio_q.pop(0)
                elif k != S.AUDIO and text_q:
                    i = text_q.pop(0)
                    if prefill_left: prefill_left -= 1; is_prefill = True
                elif k == S.AUDIO: free = True
                if i == S.EOT: break
                sess.feed([i])
                if S.kind(i) == S.TEXT and not is_prefill: live_text.append(i)
                if free:
                    for piece in chunks.feed(i - S.AUDIO_0):
                        audio = self.voice.stream(piece, last=False)
                        made += len(audio)
                        yield audio, text_since()
            tail = chunks.finish()
            self._close_turn(); closed = True
            if tail is None and made == 0: raise EmptyFirstChunk()
            audio = self.voice.stream(tail, last=True) if tail else np.zeros(0, np.float32)
            yield audio, text_since()
        finally:
            if not closed: self._close_turn()

    # -- rendering clips (render_clips.py) and the smoke call's caller ---------------------------------------------------------------

    def say(self, text, seed, voice=None):
        """The model says `text` in the call's voice (or the prompt_wav `voice`): its text tokens forced, its audio free
        (session.say_ids), on a context of its own with the system prompt, so a call in progress is left as it is. Float
        audio at 24 kHz, its silence not cut."""
        if self._clip_sess is None:
            self._clip_sess = self.model.session()
            self._clip_sess.feed(self.model.encode(chat('system', self.system)) + self.lead)
            self._clip_base = self._clip_sess.mark()
        self._clip_sess.back(self._clip_base)
        ids = self.model.say_ids(self._clip_sess, self.model.generator(seed), self.model.encode(text), self.clip_max_audio_after)
        return self.voice.render(S.audio_codes(ids), voice)


# -- the model and the decoder (GPU) -----------------------------------------------------------------------------------------------

class Model:
    """The language model, its tokenizer and its audio front end. GPU; untested until a GPU run."""

    def __init__(self, lm, tok, torch, frontend, sampling):
        self.lm, self.tok, self.torch, self.frontend, self.sampling = lm, tok, torch, frontend, sampling
        self.audio_start, self.audio_patch, self.audio_end = (tok.convert_tokens_to_ids(t) for t in
                                                              ('<audio_start>', '<audio_patch>', '<audio_end>'))

    @classmethod
    def load(cls, model_dir, code_dir, sampling):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        lm = AutoModelForCausalLM.from_pretrained(str(model_dir), trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()
        m = cls(lm, tok, torch, _module('stepaudio2_utils', pathlib.Path(code_dir) / 'utils.py'), sampling)
        lead = m.encode(LEAD)
        assert S.TTS_START in lead and S.BOT in lead, f'special tokens not parsed: {lead}'
        assert m.audio_start == 151688, 'the model inserts the audio features after id 151688 (modeling_step_audio_2.py)'
        return m

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode(list(ids))

    def session(self):
        return SS.Session(self.lm, self.torch, self.sampling)

    def generator(self, seed=None):
        seed = int.from_bytes(os.urandom(4), 'little') >> 1 if seed is None else int(seed)
        return self.torch.Generator(device=self.lm.device).manual_seed(seed)

    def say_ids(self, sess, gen, text_ids, max_audio_after):
        return SS.say_ids(sess, gen, text_ids, self.torch, max_audio_after)

    def caller_turn(self, pcm16):
        """The caller's turn as the model's chat template has it, <|BOT|>human\\n<audio_start><audio_patch>...<audio_end><|EOT|>,
        one audio span per 25 s: (ids, input embeddings), the patches' embeddings being the audio encoder's output, placed
        as the model's forward() places them."""
        torch, fe, lm = self.torch, self.frontend, self.lm
        x = torch.from_numpy(np.asarray(pcm16, np.float32) / 32768)
        ids, mels = self.encode('<|BOT|>human\n'), []
        for k in range(0, max(1, len(x)), SR_IN * SEGMENT_S):
            mel = fe.log_mel_spectrogram(x[k:k + SR_IN * SEGMENT_S], n_mels=128, padding=479)
            mels.append(mel)
            ids += [self.audio_start] + [self.audio_patch] * fe.compute_token_num(mel.shape[1]) + [self.audio_end]
        ids += self.encode('<|EOT|>')
        with torch.no_grad():
            emb = lm.model.embed_tokens(torch.tensor([ids], device=lm.device)).clone()
            wavs, lens = fe.padding_mels(mels)
            out, feat = lm.encoder(wavs.to(lm.device, torch.bfloat16), lens.to(lm.device))
            out, feat = lm.adapter(out), (feat - 1) // 2 + 1
            starts = [j for j, i in enumerate(ids) if i == self.audio_start]
            for n, s in enumerate(starts):
                f = min(int(feat[n]), ids[s + 1:].index(self.audio_end))
                emb[0, s + 1:s + 1 + f] = out[n, :f]
        return ids, emb


class Voice:
    """token2wav with one prompt_wav: the live voice streamed, a whole take rendered, a clip encoded into speech tokens by
    the decoder's own speech tokenizer (speech_tokenizer_v2_25hz.onnx). GPU; untested until a GPU run."""

    def __init__(self, t2w, prompt_wav, torch):
        self.t2w, self.prompt_wav, self.torch = t2w, str(prompt_wav), torch
        self.lookahead = getattr(t2w.flow, 'pre_lookahead_len', config.VOICE['lookahead'])
        self._codes = {}

    @classmethod
    def load(cls, model_dir, code_dir, prompt_wav):
        import torch
        if not pathlib.Path(prompt_wav).exists():
            raise FileNotFoundError(f'no voice at {prompt_wav}: ' + config.VOICE_REFERENCE['how'])
        if str(code_dir) not in sys.path: sys.path.insert(0, str(code_dir))
        from token2wav import Token2wav
        return cls(Token2wav(str(pathlib.Path(model_dir) / 'token2wav')), prompt_wav, torch)

    def codes(self, path):
        """The clip's speech tokens (25 Hz), as the decoder's tokenizer hears the file: feasibility run 2's C2. Cached."""
        path = str(path)
        if path not in self._codes:
            import s3tokenizer
            import soundfile as sf
            import torchaudio
            x, sr = sf.read(path, dtype='float32', always_2d=True)
            y = torchaudio.functional.resample(self.torch.from_numpy(x.mean(1)).float(), sr, SR_IN)
            mels, lens = s3tokenizer.padding([s3tokenizer.log_mel_spectrogram(y)])
            c, n = self.t2w.audio_tokenizer.quantize(mels.cuda(), lens.cuda())
            self._codes[path] = c[0, :int(n[0])].tolist()
        return self._codes[path]

    def start(self):
        """Before a response: the decoder's streaming state, back to the voice prompt alone."""
        self.t2w.set_stream_cache(self.prompt_wav)

    def stream(self, codes, last):
        pcm = self.t2w.stream(list(codes), prompt_wav=self.prompt_wav, last_chunk=last)
        return np.frombuffer(pcm, '<i2').astype(np.float32) / 32768

    def render(self, codes, prompt_wav=None):
        import soundfile as sf
        if not codes: return np.zeros(0, np.float32)
        x, sr = sf.read(io.BytesIO(self.t2w(list(codes), prompt_wav=str(prompt_wav or self.prompt_wav))), dtype='float32')
        assert sr == SR_OUT, sr
        return x.reshape(-1) if x.ndim == 1 else x.mean(1)


def _module(name, path):
    """A module of the model's code repository by its path (its utils.py would clash with any other `utils`)."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _snapshot():
    from huggingface_hub import snapshot_download
    return snapshot_download(config.MODEL['repo'], revision=config.MODEL['revision'])
