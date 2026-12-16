"""Render the booking catalog's clips in Step-Audio 2 mini's default female voice. The clips are not distributed.

    python opp_stepaudio2/render_clips.py [--only TEXT ...] [--force] [--record]

Each clip in clips.json (this implementation's recording of languages/en_US/domains/booking/catalog.json) is rendered by the
paper's rules (opp/clips.py; the loop is opp/render.py, shared with opp_minicpmo/): the model says the text (or the text
and a carrier, for a clip cut from a longer take) with its text tokens forced and its audio free, token2wav speaks it in the
voice, several seeds are tried, and Whisper large-v3-turbo checks each take. A clip is written to opp_stepaudio2/<clip
path> (int16, 24 kHz, at the model's own pace); one already on disk is kept unless --force. A clip that fails every try is
left out and is never played (opp.catalog.load(path, on_disk=True) drops clips that are not on disk).

clips.json starts as a recording plan: the same files, seeds and carriers as MiniCPM-o's recording, and no sha256 (nothing
has been rendered in this voice yet). --record writes what a render made into it (each clip's sha256, length, and the seed
and carrier that passed), so that the file names the takes that play.

Needs a CUDA GPU and setup_gpu.sh. Untested: no clip has been rendered by this script yet."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from opp import render  # noqa: E402
from opp_stepaudio2 import config  # noqa: E402


def say():
    from opp_stepaudio2.adapter import StepAudio2
    return StepAudio2.load().say


def recognizer():
    return render.Whisper(config.WHISPER_LANGUAGE, config.WHISPER_HESITATION_PROMPT)


def main(argv=None):
    return render.main(argv, description=__doc__.split('\n')[0], make_say=say, recognizer=recognizer, catalog=config.CATALOG,
                       clips=config.CLIPS, report=HERE / 'clips' / 'render_report.json')


if __name__ == '__main__':
    sys.exit(main())
