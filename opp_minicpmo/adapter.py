"""Everything specific to MiniCPM-o 4.5 (revision d59117d): the two capabilities an adapter provides, plus a call's set-up.

  read     step 1. The language backbone alone decodes on the live context, after the assistant turn's lead-in. Each token is
           drawn exactly as the live response draws it: the same forbidden tokens, repetition penalty (including the words of
           the last two responses), length penalty, temperature, top-k and top-p, from a generator seeded per turn. The
           context is cropped back afterwards.
  respond  step 3. streaming_generate with the played words after the lead-in (bos_input), so the model treats them as
           spoken; its first sampled tokens are forced to the ones step 1 read past them; then sampling is free.

MiniCPM samples inside ChunkPrefillChunkGenerate.chunk_generate (utils.py at this revision), from the language model's last
logits, with no logits-processor hook. So this module wraps chunk_generate once per process: it prepends the earlier responses'
token ids to the repetition-penalty window, lowers the length penalty on the end tokens once the response has 24 tokens (it
then ends at its next natural end), and while forced tokens remain, makes the last logits -inf except the next forced id. A
forced token is fed back, kept in the context and voiced like any generated token.

Needs a CUDA GPU, torch, transformers and the model's own requirements (see docs/reproduce.md)."""
import os
from contextlib import contextmanager

import numpy as np

from opp.model import ModelAdapter
from opp_minicpmo import config
from opp.continuation import EmptyFirstChunk

INPUT_SAMPLE_RATE_HZ = 16000                         # the model hears 16 kHz
OUTPUT_SAMPLE_RATE_HZ = 24000                        # and speaks 24 kHz
PENALTY_WINDOW = 128                  # utils.py ChunkPrefillChunkGenerate PENALTY_WINDOW_SIZE at this revision
END_TOKENS = ('<|tts_eos|>', '<|im_end|>', '<|endoftext|>')

# Per-response state read by the chunk_generate wrapper (one model per process, one response at a time).
_STATE = dict(force=[], pos=0, history=None, wrap_after=0, wrap_penalty=1.0)
_PATCHED = {}


# -- the response's own sampler, step by step -------------------------------------------------------------------------------------

def get_penalized_token_ids(history_token_ids, read):
    """The ids the repetition penalty acts on at the response's first tokens: the last PENALTY_WINDOW of the earlier responses'
    ids, plus what has been read so far. Each id once."""
    return list(dict.fromkeys(list(history_token_ids)[-PENALTY_WINDOW:] + list(read)))


def get_processed_logits(logits, read, *, do_sample, temperature, top_p, top_k, repetition_penalty, length_penalty=1.0,
                    history_token_ids=(), forbidden_ids=(), terminator_ids=()):
    """The logits the live response draws its next token from, in chunk_generate's order: forbidden ids to -inf; repetition
    penalty (a positive logit divided, a negative one multiplied); the length penalty on the end tokens; temperature; then,
    when sampling, top-k and top-p. Returns a [1, vocab] float tensor."""
    import torch
    lg = logits.reshape(1, -1).to(dtype=torch.float32, copy=True)
    if forbidden_ids: lg[:, list(forbidden_ids)] = float('-inf')
    if repetition_penalty != 1.0:
        ids = get_penalized_token_ids(history_token_ids, read)
        if ids:
            i = torch.tensor(ids, dtype=torch.long, device=lg.device); v = lg[0, i]
            lg[0, i] = torch.where(v > 0, v / repetition_penalty, v * repetition_penalty)
    if length_penalty != 1.0:
        for i in terminator_ids:
            lg[0, i] = lg[0, i] / length_penalty if lg[0, i] > 0 else lg[0, i] * length_penalty
    if temperature != 1.0: lg = lg / temperature
    if not do_sample: return lg
    if top_k > 0:
        v, ix = torch.topk(lg, min(top_k, lg.size(-1)))
        lg = torch.full_like(lg, float('-inf')).scatter_(1, ix, v)
    if top_p < 1.0:
        sv, si = torch.sort(lg, descending=True)
        drop = torch.cumsum(torch.softmax(sv, dim=-1), dim=-1) > top_p
        drop[..., 1:] = drop[..., :-1].clone(); drop[..., 0] = False
        lg[drop.scatter(1, si, drop)] = float('-inf')
    return lg


def sample_text_token(logits, read, *, do_sample, generator=None, **rules):
    import torch
    lg = get_processed_logits(logits, read, do_sample=do_sample, **rules)
    if not do_sample: return int(lg.argmax(dim=-1))
    return int(torch.multinomial(torch.softmax(lg, dim=-1), 1, generator=generator))


# -- the chunk_generate wrapper -------------------------------------------------------------------------------------------------

def _patch_generation(utils):
    """Wrap utils.ChunkPrefillChunkGenerate.chunk_generate once (see the module docstring)."""
    import torch
    cls = utils.ChunkPrefillChunkGenerate
    if _PATCHED.get(cls): return
    original = cls.chunk_generate

    def forced_forward(lm, *a, **k):
        out = lm(*a, **k)
        if _STATE['pos'] < len(_STATE['force']):
            lg = out.logits
            lg[:, -1, :] = float('-inf'); lg[:, -1, _STATE['force'][_STATE['pos']]] = 0.0
            _STATE['pos'] += 1
        return out

    def chunk_generate(self, *a, all_input_ids=None, **k):
        done = all_input_ids.shape[1] if all_input_ids is not None else 0
        if _STATE['wrap_after'] > 0 and done >= _STATE['wrap_after']:
            k['length_penalty'] = min(k.get('length_penalty', 1.0), _STATE['wrap_penalty'])
        h = _STATE['history']
        if h is not None and h.numel():
            all_input_ids = h if all_input_ids is None else torch.cat([h, all_input_ids.to(h.device)], dim=1)
        if _STATE['pos'] < len(_STATE['force']):
            lm = self.model
            self.model = lambda *fa, **fk: forced_forward(lm, *fa, **fk)
            try: return original(self, *a, all_input_ids=all_input_ids, **k)
            finally: self.model = lm
        return original(self, *a, all_input_ids=all_input_ids, **k)

    cls.chunk_generate = chunk_generate
    _PATCHED[cls] = True


class MiniCPMoAdapter(ModelAdapter):
    """MiniCPM-o 4.5 through OPP. model: an already loaded model (else it is loaded from path or the Hugging Face cache)."""

    def __init__(self, path=None, voice=None, prompt=config.PROMPT, model=None, sampling=config.SAMPLING, tts=config.TTS):
        import importlib
        import torch
        self.torch = torch
        if model is None:
            from transformers import AutoModel
            path = path or _snapshot()
            model = AutoModel.from_pretrained(path, trust_remote_code=True, attn_implementation='sdpa', torch_dtype=torch.bfloat16,
                                              init_vision=False, init_audio=True, init_tts=True).eval().cuda()
            model.init_tts()
        self.model, self.sampling, self.tts_params = model, dict(sampling), dict(tts)
        self.utils = importlib.import_module(type(model).__module__.rsplit('.', 1)[0] + '.utils')
        _patch_generation(self.utils)
        model.prepare_processor(processor=None, tokenizer=None)    # what reset_session would do first; kept if it exists
        self.tok = model.processor.tokenizer
        self.lead = '<|im_end|>\n<|im_start|>assistant\n' + model.think_str.replace('\\n', '\n') + '<|tts_bos|>'
        self.lead_ids = self.tok.encode(self.lead, add_special_tokens=False)
        ids = (self.tok.convert_tokens_to_ids(t) for t in END_TOKENS)
        self.stop_ids = frozenset(i for i in ids if i is not None and i != getattr(self.tok, 'unk_token_id', None))
        g = self.utils.ChunkPrefillChunkGenerate(model=model.llm, tokenizer=self.tok, terminators=['<|tts_eos|>', '<|im_end|>', '</s>'])
        self.forbidden = [i for i in getattr(g, 'forbidden_token_ids', []) if i is not None]
        self.terminators = [i for i in g.terminators_ids if i is not None]
        self.unforceable_ids = frozenset(self.forbidden) | frozenset(self.terminators) | self.stop_ids
        self.voice_path, self.prompt = voice or _voice(), prompt
        self.sid, self._n_before = None, None

    # -- a call ------------------------------------------------------------------------------------------------------------------

    def init_call(self, sid='call', prompt=None):
        """A fresh session: the system prompt [instruction, reference voice, prompt + the short-response rule]."""
        import librosa
        ref = librosa.load(self.voice_path, sr=INPUT_SAMPLE_RATE_HZ, mono=True)[0]
        self.model.reset_session(reset_token2wav_cache=True)
        self.model.init_token2wav_cache(prompt_speech_16k=ref)
        after = '\n\n'.join(s.strip() for s in (prompt or self.prompt, config.RESPONSE_RULE) if s.strip())
        content = [c for c in (config.PROMPT_BEFORE, ref, after) if not (isinstance(c, str) and not c.strip())]
        self.model.streaming_prefill(session_id=sid, msgs=[{'role': 'system', 'content': content}], omni_mode=False, is_last_chunk=True)
        self.sid = sid

    def add_audio_chunk(self, pcm16, last):
        """Prefill one chunk of the caller's audio (int16, 16 kHz; the test run used 1 s chunks, the last zero-padded)."""
        a = np.asarray(pcm16).astype(np.float32) / 32768
        self.model.streaming_prefill(session_id=self.sid, msgs=[{'role': 'user', 'content': [a]}], omni_mode=False, is_last_chunk=last)

    def get_text_from_token_ids(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=True)

    def get_history_token_ids(self, agent_response_texts):
        """The earlier responses' token ids the repetition penalty sees: the last penalty_history_responses responses, without
        punctuation (it carries the prosody), each id once, newest kept."""
        n = self.sampling['penalty_history_responses']
        ids = [i for r in (list(agent_response_texts)[-n:] if n > 0 else []) for i in self.tok.encode(r, add_special_tokens=False)]
        ids = [i for i in ids if any(ch.isalnum() for ch in self.tok.decode([i]))]
        return list(dict.fromkeys(reversed(ids)))[::-1]

    def get_context_length(self):
        return self.model._get_kv_cache_length()

    def _logits(self, ids):
        torch, m = self.torch, self.model
        n = self.get_context_length()
        with torch.inference_mode():
            return m.llm(inputs_embeds=m.llm.get_input_embeddings()(torch.tensor([ids], device=m.device)),
                         past_key_values=m.llm_past_key_values, use_cache=True, return_dict=True,
                         attention_mask=torch.ones((1, n + len(ids)), dtype=torch.bool, device=m.device)).logits[0, -1]

    # -- step 1 --------------------------------------------------------------------------------------------------------------------

    @contextmanager
    def init_decoding_session(self, seed=None, agent_response_texts=()):
        s = self.sampling
        seed = int.from_bytes(os.urandom(4), 'little') >> 1 if seed is None else int(seed)
        gen = self.torch.Generator(device=self.model.device).manual_seed(seed) if s['do_sample'] else None
        hist = self.get_history_token_ids(agent_response_texts)
        read = []

        def generate_next_text_token(ids):
            lg = self._logits(self.lead_ids if ids is None else list(ids))
            t = sample_text_token(lg, read, do_sample=s['do_sample'], temperature=s['temperature'], top_p=s['top_p'], top_k=s['top_k'],
                           repetition_penalty=s['repetition_penalty'], length_penalty=s['length_penalty'], history_token_ids=hist,
                           forbidden_ids=self.forbidden, terminator_ids=self.terminators, generator=gen)
            read.append(t)
            return t

        n0 = self.get_context_length()
        try: yield generate_next_text_token
        finally: self.model.llm_past_key_values.crop(n0)

    # -- step 3 --------------------------------------------------------------------------------------------------------------------

    def init_generation(self, seed=None):
        """Before the live voice: the context length to roll back to, and the response's seed (torch's global generators, which
        MiniCPM samples from)."""
        self._n_before = self.get_context_length()
        if seed is not None: self.torch.manual_seed(int(seed))

    def restore_generation_context(self):
        if self._n_before is not None and self._n_before < self.get_context_length(): self.model.llm_past_key_values.crop(self._n_before)

    def generate_response(self, prefill_text=None, forced_token_ids=(), agent_response_texts=()):
        s, torch = self.sampling, self.torch
        _STATE.update(force=list(forced_token_ids), pos=0, wrap_after=s['wrap_up_after_tokens'], wrap_penalty=s['wrap_up_length_penalty'])
        ids = self.get_history_token_ids(agent_response_texts)
        _STATE['history'] = torch.tensor([ids], dtype=torch.long, device=self.model.device) if ids else None
        tts = self.utils.TTSSamplingParams(**self.tts_params)
        bos = self.lead + prefill_text if prefill_text else None
        try:
            for wav, text in self.model.streaming_generate(
                    session_id=self.sid, bos_input=bos, generate_audio=True, use_tts_template=True, enable_thinking=False,
                    do_sample=s['do_sample'], max_new_tokens=s['max_new_tokens'], length_penalty=s['length_penalty'],
                    temperature=s['temperature'], top_p=s['top_p'], top_k=s['top_k'], repetition_penalty=s['repetition_penalty'],
                    tts_sampling_params=tts):
                if wav is not None: yield wav.reshape(-1).float().cpu().numpy(), text or ''
        except RuntimeError as e:
            # The model ended the response on its first token after the prefill: chunk_generate then has no hidden state to
            # pass on and torch.cat fails on an empty list. Only the first chunk can hit this.
            if 'non-empty list' in str(e): raise EmptyFirstChunk() from e
            raise

    def get_generated_token_ids(self):
        return list(getattr(self.model, '_streaming_generated_token_ids', []))

    def set_retained_tokens(self, n_kept, prefill_text=None):
        """After an interruption: keep in the context only the first n_kept tokens of the response (audio_join.get_retained_token_count)."""
        lead = len(self.tok.encode(self.lead + prefill_text if prefill_text else self.lead, add_special_tokens=False))
        keep = self._n_before + lead + n_kept
        if keep < self.get_context_length(): self.model.llm_past_key_values.crop(keep)

    # -- rendering clips (opp_minicpmo/render_clips.py) ------------------------------------------------------------------------

    def generate_audio_from_text(self, text, seed, max_new_tokens=50):
        """The model says `text` in the call's voice, teacher-forced, on a throwaway session: float 24 kHz, untrimmed. This resets
        the model's session: render before a call, never during one."""
        self.torch.manual_seed(seed)
        self.init_call('render', prompt=config.CLIP_PROMPT)
        self.model.streaming_prefill(session_id='render', msgs=[{'role': 'user', 'content': [config.CLIP_REQUEST]}], omni_mode=False,
                                     is_last_chunk=True)
        parts = [w.reshape(-1).float().cpu().numpy() for w, _ in self.model.streaming_generate(
            session_id='render', generate_audio=True, use_tts_template=True, enable_thinking=False, do_sample=False,
            teacher_forcing=True, teacher_forcing_text=text, max_new_tokens=max_new_tokens) if w is not None]
        return np.concatenate(parts)


def _snapshot():
    from huggingface_hub import snapshot_download
    return snapshot_download(config.MODEL['repo'], revision=config.MODEL['revision'])


def _voice():
    """The reference voice: MiniCPM-o's English demo voice, from its demo repository (see config.VOICE_REFERENCE)."""
    p = os.environ.get('OPP_VOICE')
    if p: return p
    raise FileNotFoundError('set OPP_VOICE to the reference voice wav: ' + config.VOICE_REFERENCE['how'])
