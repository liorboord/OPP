"""Render the booking catalog's clips with your own copy of the model and the reference voice. The clips are not distributed.

    OPP_VOICE=/path/to/ref_en_dlc_1.wav python opp_minicpmo/render_clips.py [--only TEXT ...] [--force]

Each clip in clips.json (this implementation's recording of languages/en_US/domains/booking/catalog.json) is rendered as the test run
rendered it (opp/clips.py has the rules, opp/render.py the loop shared with opp_stepaudio2/), with the seed and carrier
clips.json records, checked by Whisper large-v3-turbo, and written to opp_minicpmo/<clip path> (int16, 24 kHz, at the
model's own pace: the speech speed is applied when a clip plays). A clip already on disk is kept unless --force.

GPU inference is not bit-exact across GPUs and library versions, so a rendered clip is a new take of the same words with the
same settings, not the file the test run played; clips.json's sha256 names that file. The report says per clip which seed
passed, what Whisper heard, and whether the file is byte-identical to the test run's. A clip that fails every try is left out
and is never played (opp.catalog.load(path, on_disk=True) drops clips that are not on disk).

Needs a CUDA GPU and the model's requirements. On one A100-SXM4-80GB the full render took 34 minutes, and 153 of
161 clips passed (2026-12-02). (--record, which writes the takes made into clips.json, is for a first recording; here
clips.json is the test run's record.)"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from opp import render  # noqa: E402
from opp_minicpmo import config  # noqa: E402


def say():
    from opp_minicpmo.adapter import MiniCPMo
    return MiniCPMo().say


def recognizer():
    return render.Whisper(config.WHISPER_LANGUAGE, config.WHISPER_HESITATION_PROMPT)


def main(argv=None):
    return render.main(argv, description=__doc__.split('\n')[0], make_say=say, recognizer=recognizer, catalog=config.CATALOG,
                       clips=config.CLIPS, report=HERE / 'clips' / 'render_report.json')


if __name__ == '__main__':
    sys.exit(main())
