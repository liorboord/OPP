"""docs/porting_example.py: the minimal port runs a call through opp.response on CPU."""
import contextlib
import importlib.util
import io
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('porting_example', os.path.join(ROOT, 'docs', 'porting_example.py'))
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)


def test_text_only_call():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert ex.main() == 0
    lines = out.getvalue().splitlines()
    assert len(lines) == len(ex.RESPONSES)
    forms = [l.split('-> ')[1].split()[0] for l in lines]
    assert forms == ['exact', 'first_word', 'none', 'exact', 'exact']
    assert all(l.split('heard: ')[1] == r for l, r in zip(lines, ex.RESPONSES))   # every response heard whole, in order


def test_generic_package_needs_no_model_code():
    import subprocess
    import sys
    code = ('import sys, opp, opp.catalog, opp.clip_rendering, opp.audio_join, opp.model, opp.token_generation, opp.continuation, opp.clip_selection, opp.settings, '
            'opp.speech_speed, opp.response, opp.segmentation; '
            'print(sorted(m for m in sys.modules if m.split(".")[0] in ("opp_minicpmo", "torch", "transformers")))')
    out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert out.strip() == '[]'
