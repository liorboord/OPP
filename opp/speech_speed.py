"""Speech speed: slow the voice down without lowering its pitch, for the live voice and the clips alike.

For a model without its own speed control. The paper's configuration on MiniCPM-o 4.5 plays everything at 0.9 of the
model's pace (opp_minicpmo.config.VOICE), in both conditions: the live voice as it streams, and each clip before it plays.

Method: WSOLA (waveform-similarity overlap-add). Output frames of FRAME samples (30 ms, Hann) are laid every HOP (15 ms)
samples; frame k is read from the input near k * HOP * speed, shifted by up to TOL (12 ms, one pitch period down to about
83 Hz) to the place whose waveform best continues the previous frame, so periods line up and the pitch is kept.

SpeechStretcher is streaming and exact: its output depends only on the input samples, never on how they were split into chunks, so a
response stretched chunk by chunk is the same, sample for sample, as the whole response stretched at once. It holds back the
last FRAME + TOL input samples (about 42 ms) until the next chunk or flush(). Pure: no I/O, no clock."""
import numpy as np

SAMPLE_RATE_HZ = 24000
FRAME = 720                         # 30 ms output frames, 50 % overlap
HOP = FRAME // 2                    # 15 ms synthesis hop
TOL = 288                           # 12 ms search either side of the nominal input position


class SpeechStretcher:
    def __init__(self, speed=1.0, frame=FRAME, tol=TOL):
        self.speed = float(speed)
        self.on = self.speed != 1.0
        self.N, self.Hs, self.tol = frame, frame // 2, tol
        self.Ha = self.Hs * self.speed
        self.win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame) / frame)   # periodic Hann: halves overlap-add to 1
        self.x, self.x0 = np.zeros(0), 0          # input not yet needed again, starting at input sample x0
        self.n_in = 0                             # input samples fed
        self.k = 0                                # next output frame
        self.prev = None                          # where the previous frame was read from (input sample)
        self.acc, self.wsum = np.zeros(frame), np.zeros(frame)   # output from sample y0 on: windowed sum, window sum
        self.y0 = 0                               # output samples sent
        self.ended = None                         # None, 'done' or 'cancelled'

    def _get(self, a, b):
        """Input samples a..b (absolute); zeros past the end (only reached while finishing)."""
        out = self.x[max(a, self.x0) - self.x0:b - self.x0]
        return np.concatenate([np.zeros(max(0, self.x0 - a)), out, np.zeros(max(0, (b - a) - len(out) - max(0, self.x0 - a)))])

    def _frames(self, final):
        """Add every output frame the input allows (final: the input has ended) and yield the output no later frame changes."""
        N, Hs, tol = self.N, self.Hs, self.tol
        target = int(round(self.n_in / self.speed)) if final else None
        while True:
            if final and self.k * Hs >= target: break
            p = int(round(self.k * self.Ha))
            lo = max(0, p - tol) if self.prev is not None else p
            hi = p + tol + N if self.prev is not None else p + N
            need = max(hi, self.prev + Hs + N) if self.prev is not None else hi
            if not final and need > self.n_in: break
            if self.prev is None: pos = p
            else:
                cand = self._get(lo, hi)
                tmpl = self._get(self.prev + Hs, self.prev + Hs + N)       # how the previous frame's waveform goes on
                pos = lo + int(np.argmax(np.correlate(cand, tmpl, 'valid')))
            self.acc += self._get(pos, pos + N) * self.win; self.wsum += self.win
            self.prev = pos; self.k += 1
            out = self._take(min(Hs, target - self.y0) if final else Hs)
            self._drop()
            yield out

    def _take(self, n):
        a, w = self.acc[:n], self.wsum[:n]
        y = np.where(w > 1e-9, a / np.where(w > 1e-9, w, 1), 0.0)
        self.acc = np.concatenate([self.acc[n:], np.zeros(n)]); self.wsum = np.concatenate([self.wsum[n:], np.zeros(n)])
        self.y0 += n
        return y

    def _drop(self):
        """Forget input no later frame reads."""
        keep = min(int(round(self.k * self.Ha)) - self.tol, self.prev + self.Hs)
        if keep > self.x0:
            self.x = self.x[keep - self.x0:]; self.x0 = keep

    def process_audio_chunk(self, chunk):
        """One chunk (float, 24 kHz) in, the stretched audio that is final now out (float32, possibly empty)."""
        chunk = np.asarray(chunk, np.float32).reshape(-1)
        if not self.on: self.n_in += len(chunk); self.y0 += len(chunk); return chunk
        if not len(chunk): return np.zeros(0, np.float32)
        self.x = np.concatenate([self.x, chunk.astype(np.float64)]); self.n_in += len(chunk)
        return self._cat(self._frames(False))

    def flush(self, last=None):
        """The input ended: `last` (if any) goes in, then everything held comes out; the whole output is round(fed / speed)."""
        out = self.process_audio_chunk(last) if last is not None else np.zeros(0, np.float32)
        self.ended = 'done'
        if not self.on: return out
        return np.concatenate([out, self._cat(self._frames(True))]).astype(np.float32)

    def cancel(self):
        """The caller interrupted: what is held was never sent, so it is dropped."""
        self.ended = 'cancelled'; self.x = np.zeros(0)

    @staticmethod
    def _cat(parts):
        parts = list(parts)
        return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)

    def get_model_duration_s(self, s):
        """Seconds of stretched (sent) audio -> seconds of the model's own audio they carry."""
        return None if s is None else s * self.speed


def stretch(x, speed):
    """A whole clip (float, 24 kHz) at `speed`, as the streaming SpeechStretcher makes it (float32, round(len / speed) samples)."""
    return SpeechStretcher(speed).flush(np.asarray(x, np.float32))


def stretch_pcm16(pcm, speed):
    """A clip (int16, 24 kHz) at `speed`, as int16."""
    if float(speed) == 1.0: return pcm
    y = stretch(np.asarray(pcm, np.float32) / 32768, speed)
    return (np.clip(y, -1, 32767 / 32768) * 32768).astype(np.int16)
