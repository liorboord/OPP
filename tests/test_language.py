"""opp/languages/: the words OPP's rules use come from language.json, and none are left in the method's code."""
import ast
import json
import pathlib
import re

import pytest

from opp import clip_rendering, clip_selection, language, segmentation

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_the_paper_language_is_found_and_an_unknown_one_is_an_error():
    assert 'en_US' in language.available()
    with pytest.raises(FileNotFoundError, match='no language'):
        language.load('xx_XX')


def test_the_package_holds_only_the_words_and_the_domains_stay_outside():
    """opp/languages/ holds each language's words and nothing an implementation uses; the paper's domain is outside opp/."""
    files = sorted(str(p.relative_to(ROOT / 'opp' / 'languages')) for p in (ROOT / 'opp' / 'languages').rglob('*') if p.is_file())
    assert files == ['README.md'] + [f'{c}/language.json' for c in language.available()]
    assert (ROOT / 'languages' / 'en_US' / 'domains' / 'booking' / 'catalog.json').exists()


def test_the_rules_use_the_words_of_language_json():
    w = json.loads((ROOT / 'opp' / 'languages' / 'en_US' / 'language.json').read_text())
    assert segmentation.INTERJECTIONS == set(w['unit']['interjections']) and segmentation.ACKNOWLEDGMENT_WORDS == set(w['unit']['acknowledgment_words'])
    assert [f for f, _ in segmentation.FAMILIES] == [f for f, _ in w['unit']['families']]
    assert clip_selection.GREETING_WORDS == tuple(w['select']['greeting_words'])
    assert clip_rendering.CANON == w['clips']['spellings'] and clip_rendering.HUM_WORD == w['clips']['hum']['word']
    for _, rx in segmentation.FAMILIES + [('greeting', clip_selection.GREETING_START)]:
        re.compile(rx)


def test_no_word_list_is_left_in_the_method_code():
    """No string literal in opp/ is one of the language's words, apart from the rules' own examples in docstrings."""
    w = json.loads((ROOT / 'opp' / 'languages' / 'en_US' / 'language.json').read_text())
    lists = [v for part in w.values() if isinstance(part, dict) for v in part.values() if isinstance(v, list)]
    words = {x for v in lists for x in v if isinstance(x, str)} - {''} | {w['clips']['hum']['word']}
    words -= {'ok'}     # also a result field and status in the code (dict(ok=...), return 'ok'), not a word
    found = []
    for p in sorted((ROOT / 'opp').glob('*.py')):
        t = ast.parse(p.read_text())
        docs = {id(n.body[0].value) for n in ast.walk(t) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))
                and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        found += [f'{p.name}:{n.lineno} {n.value!r}' for n in ast.walk(t)
                  if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs and n.value.lower() in words]
    assert not found, found


def test_the_implementations_read_their_texts_from_their_language_files():
    """Each implementation's prompts live in <implementation>/languages/<code>.json, never as a literal in its code."""
    found = []
    for impl in ('opp_minicpmo', 'opp_stepaudio2'):
        w = json.loads((ROOT / impl / 'languages' / 'en_US.json').read_text())
        texts = {v for k, v in w.items() if isinstance(v, str) and k not in ('language', 'about') and len(v) > 2}
        for p in sorted((ROOT / impl).glob('*.py')):
            found += [f'{impl}/{p.name}:{n.lineno}' for n in ast.walk(ast.parse(p.read_text()))
                      if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in texts]
    assert not found, found
