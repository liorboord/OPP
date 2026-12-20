"""opp_minicpmo/check_run_records.py on synthetic records in the development server's format (the real ones are not released)."""
import importlib.util
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('check', os.path.join(ROOT, 'opp_minicpmo', 'check_run_records.py'))
check = importlib.util.module_from_spec(spec); spec.loader.exec_module(check)
F = check.RECORD_FIELDS
SETTINGS = {F['on']: True, F['force']: False}


def turn(n, text, form, clip=None, played=None, prefill=None, played_turn=None):
    return {'turn': n, F['settings']: SETTINGS, F['played_turn']: played_turn,
            F['read']: {F['text']: text, F['form']: form, F['clip']: clip, F['played']: played, F['prefill']: prefill}}


def write(tmp_path, recs):
    d = tmp_path / 'sessions' / 'a'; d.mkdir(parents=True)
    (d / 'turns.jsonl').write_text('\n'.join(json.dumps(r) for r in recs))
    return str(tmp_path / 'sessions')


def catalog():
    return check.C.load_catalog(os.path.join(ROOT, 'languages', 'en_US', 'domains', 'booking', 'catalog.json'))


def test_agreeing_records_pass(tmp_path):
    recs = [turn(1, 'Sure, the', 'exact', 'Sure,', 'Sure,', 'Sure,', 'Sure,'),
            turn(2, 'We have a', F['first_word_form'], 'We', 'We', 'We', 'We'),
            turn(3, 'Sure, the', 'none')]                       # "Sure," was played two turns ago: no clip
    assert check.check_selection(write(tmp_path, recs), catalog(), show=0)


def test_a_differing_record_fails(tmp_path):
    recs = [turn(1, 'Sure, the', 'none')]
    assert not check.check_selection(write(tmp_path, recs), catalog(), show=0)
