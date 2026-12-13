"""results/: only the listed columns, every value an id, a number or one of a fixed set of words (so no text of a call or a
response can be in it), and the paper's figures recomputed from these files alone."""
import csv
import importlib.util
import pathlib
import re

import pytest

RESULTS = pathlib.Path(__file__).resolve().parent.parent / 'results'
ID = {'call': r'SNG\d{4}', 'turn': r't\d{2}'}
FLAG = r'[01]'
MS = r'(-?\d+\.\d)?'
TURNS = {**ID, 'condition': r'baseline|opp|blind_prefix', 'scored': FLAG, 'failed': FLAG,
         'path': r'exact|first_word|blind|none', 'false_start': FLAG, 'response_seed': r'(\d+)?',
         'caller_pcm_sha256': r'[0-9a-f]{64}', 'ttfa_ms': MS, 'live_onset_ms': MS, 'gap_after_clip_ms': MS,
         'turn_detection_ms': MS}
CONTINUATION = {'continuation_ms': MS, 'continuation_measured_at': r'(live_onset|recognizer|first_sound)?'}
JUDGMENTS = {**ID, 'condition': r'baseline|opp|blind_prefix', 'response_run': r'66|72', 'judge': r'[12]',
             'quality': r'good|acceptable|poor', 'prefix_marked': FLAG, 'prefix_fit': r'natural|awkward|wrong|none',
             'truncated': FLAG, 'role_break': FLAG, 'follow_up_question': FLAG}
TEST_SET = {**ID, 'call_index': r'\d+', 'domain': r'hotel|restaurant', 'source_sha256': r'[0-9a-f]{64}',
            'gain_db': r'-?\d+\.\d', 'log_index': r'\d+', 'customer_turn': r'\d+', 'cut_start_ms': r'\d+',
            'cut_end_ms': r'\d+', 'scored': FLAG, 'caller_wav_sha256': r'[0-9a-f]{64}', 'caller_pcm_sha256': r'[0-9a-f]{64}'}
FILES = {'test_set.csv': TEST_SET, 'run66_turns.csv': {**TURNS, **CONTINUATION}, 'run72_turns.csv': TURNS,
         'run66_judgments.csv': JUDGMENTS, 'run72_judgments.csv': JUDGMENTS}


def test_only_the_listed_files():
    assert sorted(p.name for p in RESULTS.glob('*.csv')) == sorted(FILES)


@pytest.mark.parametrize('name', sorted(FILES))
def test_columns_and_values(name):
    allowed = FILES[name]
    with open(RESULTS / name, newline='') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(allowed), f'{name}: columns {reader.fieldnames}'
        rows = list(reader)
    assert rows
    for i, row in enumerate(rows, 2):
        for col, pattern in allowed.items():
            assert re.fullmatch(pattern, row[col]), f'{name}:{i}: {col} = {row[col][:40]!r}'


def test_the_paper_figures_recompute():
    spec = importlib.util.spec_from_file_location('check_tables', RESULTS / 'check_tables.py')
    ct = importlib.util.module_from_spec(spec); spec.loader.exec_module(ct)
    wrong = [(label, value, published) for label, value, published in ct.figures()
             if value != published and label not in ct.KNOWN]
    assert not wrong
