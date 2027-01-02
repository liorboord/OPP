"""Fail if a public file uses a development term instead of the paper's vocabulary.

The paper's terms: response, response prefix, prefix catalog, exact match, first-word clip, live voice, baseline.
Development terms that must not appear in names, settings or documents are listed in BANNED."""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BANNED = ('opener', 'opening', 'reply', 'replies', 'trim', 'swap', 'filler')
SKIP_DIRS = {'.git', '.github', '__pycache__', '.pytest_cache', 'clips', '.claude'}
SKIP_FILES = {'LICENSE', 'check_vocabulary.py', 'prompt.txt', 'response_rule.txt'}
# A domain's prompt to the model (languages/<code>/domains/<name>/prompt.txt, response_rule.txt) is quoted verbatim and is allowed its
# wording; the development server's record field names, read by opp_minicpmo/check_run_records.py, are marked line by line.
# So are the lines of docs/index.html that name other methods in the paper's words for them.
ALLOWED_LINES = (re.compile(r'Keep replies to one or two short spoken'), re.compile(r'# vocabulary: record field$'),
                 re.compile(r'# verbatim prompt$'), re.compile(r'<!-- vocabulary: other methods -->$'))
SUFFIXES = {'.py', '.md', '.json', '.cff', '.toml', '.yml', '.yaml', '.html', '.js', '.txt', '.ipynb', ''}
# The paper's abstract, quoted verbatim in README.md, names other methods in their own words ("pre-recorded fillers"):
# a block between these two markers is the paper's text and keeps its wording.
VERBATIM_START, VERBATIM_END = '<!-- verbatim: the paper -->', '<!-- /verbatim -->'


def main():
    bad = []
    for p in sorted(ROOT.rglob('*')):
        if p.is_dir() or set(p.relative_to(ROOT).parts) & SKIP_DIRS or p.name in SKIP_FILES or p.suffix not in SUFFIXES:
            continue
        quoted = False
        for i, line in enumerate(p.read_text(errors='ignore').splitlines(), 1):
            if line.strip() in (VERBATIM_START, VERBATIM_END): quoted = line.strip() == VERBATIM_START; continue
            if quoted or any(r.search(line) for r in ALLOWED_LINES): continue
            for w in BANNED:
                if re.search(rf'(?i)(?<![a-z]){w}', line):
                    bad.append(f'{p.relative_to(ROOT)}:{i}: {w!r}: {line.strip()[:100]}')
    print('\n'.join(bad) or 'vocabulary ok')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
