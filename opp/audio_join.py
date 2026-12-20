"""Joining the clip and the live voice.

The clip plays first and the live voice follows; the two are played in sequence, never mixed. The model's live audio starts
with silence (a median of about 0.3 s, part of it inserted by the model's streaming path), so a SilenceGate holds back the
leading silence of every live response, in every condition including the baseline, and sends only a short lead-in before
the first voiced 10 ms window. After a clip the lead-in is shorter, so the live words follow the clip sooner.

Pure: no I/O and no clock, so the server and the offline checks run the same code."""
import numpy as np

SAMPLE_RATE_HZ = 24000
WIN = SAMPLE_RATE_HZ // 100            # 10 ms windows, counted from the first sample of the live voice
THRESHOLD_DB = -50.0          # window RMS, dBFS (full scale = 1.0)
LEAD_IN_MS = 120           # lead-in kept before the first voiced window, no clip played
LEAD_IN_AFTER_CLIP_MS = 30  # the same after a clip
MAX_HELD_MS = 600          # never drop more than this; a later onset is sent as is


def get_window_levels_db(x):
    """RMS level of each whole 10 ms window of x, in dBFS (a trailing partial window is left out)."""
    x = np.asarray(x, np.float32).reshape(-1)
    k = len(x) // WIN
    if not k: return np.zeros(0)
    rms = np.sqrt(np.mean(x[:k * WIN].reshape(k, WIN).astype(np.float64) ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-10))


def find_first_voiced_sample(x, threshold_db=THRESHOLD_DB):
    """Sample index of the first 10 ms window of x above threshold_db, or None."""
    v = np.nonzero(get_window_levels_db(x) > threshold_db)[0]
    return int(v[0]) * WIN if len(v) else None


def get_retained_token_count(n_ids, heard_s, made_s, dropped_s=0.0):
    """After the caller interrupts: how many of the response's text tokens to keep in the context, as the share of its audio
    the caller heard. heard_s counts sent audio only, so the dropped leading silence comes out of made_s too."""
    spoken = made_s - dropped_s
    return round(n_ids * min(1.0, (heard_s or 0) / spoken)) if spoken > 0 else 0


class SilenceGate:
    """Fed the live voice's chunks (float32, 24 kHz) in order. Until the first 10 ms window above -50 dBFS it holds them back;
    then it sends a lead-in of the last lead_in_ms before that window and everything after it. It never drops more than
    max_held_ms: if the voice starts later, what it holds is released as is. lead_in_ms 0 turns the gate off."""

    def __init__(self, lead_in_ms=LEAD_IN_MS, max_held_ms=MAX_HELD_MS, threshold_db=THRESHOLD_DB):
        self.on = lead_in_ms > 0
        self.lead, self.max_held, self.threshold_db = int(SAMPLE_RATE_HZ * lead_in_ms / 1000), int(SAMPLE_RATE_HZ * max_held_ms / 1000), threshold_db
        self.state = 'wait' if self.on else 'off'     # wait -> open | capped | released; off: no gating
        self.held = np.zeros(0, np.float32)
        self.seen = self.scanned = self.dropped = self.discarded = self.sent = 0
        self.tail = np.zeros(0, np.float32)           # the partial window after `scanned`
        self.onset = None                             # sample index of the first voiced window
        self.ended = None                             # None, 'done' or 'cancelled'
        self.all_silent = False

    def set_lead_in_ms(self, lead_in_ms):
        """Change the lead-in before any audio was fed (a clip plays first: LEAD_IN_AFTER_CLIP_MS)."""
        if self.seen == 0 and self.on: self.lead = int(SAMPLE_RATE_HZ * max(0, lead_in_ms) / 1000)

    def _scan(self, chunk):
        if self.onset is not None: return
        buf = np.concatenate([self.tail, chunk])
        k = len(buf) // WIN
        i = find_first_voiced_sample(buf[:k * WIN], self.threshold_db)
        if i is not None: self.onset = self.scanned + i
        self.scanned += k * WIN; self.tail = buf[k * WIN:]

    def _out(self, x):
        x = np.asarray(x, np.float32); self.sent += len(x); return x

    def _release(self):
        out, self.held = self.held, np.zeros(0, np.float32)
        return self._out(out)

    def process_audio_chunk(self, chunk):
        """One chunk in, the audio to send now out (possibly empty)."""
        chunk = np.asarray(chunk, np.float32).reshape(-1)
        self._scan(chunk); self.seen += len(chunk)
        if self.state != 'wait': return self._out(chunk)
        self.held = np.concatenate([self.held, chunk])
        if self.onset is not None:
            drop = max(0, self.onset - self.lead)
            if drop > self.max_held: self.state = 'capped'; return self._release()
            self.state, self.dropped = 'open', drop
            out, self.held = self.held[drop:], np.zeros(0, np.float32)
            return self._out(out)
        if self.scanned - self.lead > self.max_held:
            self.state = 'capped'; return self._release()
        return np.zeros(0, np.float32)

    def flush(self):
        """The live voice ended: what is still held (all below the threshold) goes out as is."""
        self.ended = 'done'
        if self.state == 'wait':
            self.all_silent = self.onset is None
            if self.onset is None and len(self.tail):
                if find_first_voiced_sample(np.pad(self.tail, (0, WIN - len(self.tail))), self.threshold_db) is not None:
                    self.onset = self.scanned; self.all_silent = False
            self.state = 'released'
            return self._release()
        return np.zeros(0, np.float32)

    def cancel(self):
        """The caller interrupted: held audio was never played, so it is dropped."""
        self.ended = 'cancelled'
        if self.state == 'wait': self.discarded = len(self.held); self.held = np.zeros(0, np.float32); self.state = 'released'

    def get_statistics(self):
        return dict(leading_silence_dropped_ms=round(self.dropped * 1000 / SAMPLE_RATE_HZ), gate=self.state,
                    onset_ms=None if self.onset is None else round(self.onset * 1000 / SAMPLE_RATE_HZ), all_silent=self.all_silent)


def create_heard_audio(clip, live_chunks, heard_s=None):
    """What the caller heard from one response, 24 kHz float: the clip (int16 or float), then the live voice as sent; heard_s
    (an interruption) cuts the live part after that many seconds."""
    parts = []
    if clip is not None and len(clip):
        c = np.asarray(clip)
        parts.append(c.astype(np.float32) / 32768 if c.dtype == np.int16 else c.astype(np.float32))
    live = np.concatenate(live_chunks).astype(np.float32) if live_chunks else np.zeros(0, np.float32)
    if heard_s is not None: live = live[:int(heard_s * SAMPLE_RATE_HZ)]
    return np.concatenate(parts + [live]) if parts or len(live) else np.zeros(0, np.float32)
