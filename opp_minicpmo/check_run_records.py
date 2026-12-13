"""Check that opp/ makes the same decisions as the server that produced the paper's numbers.

Replays the server's own per-turn records of a test run through this library and compares, turn by turn:

  step 2   the form (exact match, first-word clip, none), the clip and the played words      opp.select.select
  step 3   the prefilled text                                                                 opp.resume.model_text
  step 1   where reading stopped (needs --tokenizer)                                          opp.reader.unit_closed
  step 3   the tokens forced after the played words (needs --tokenizer)                       opp.resume.continuation_after

Each turn is replayed with the history the server itself recorded for the call (the clips and forms of earlier turns), so a
difference is a difference in the rule, not a knock-on effect.

The records are not released: they hold the text of each response, and responses quote the SpokenWOZ callers (CC BY-NC 4.0;
see NOTICE). They are the server's session records of run 66, one `turns.jsonl` per call under `sessions/<session>/`, held by
the authors. On them this script reports, for the 84 calls of condition opp_noswap:

  step 2: 793 / 793 turns agree          prefill: 501 / 501 exact matches
  step 1: 819 / 819 reads agree          continuation: 617 / 617

(step 1 and the continuation also count reads outside the 84 calls in the same records). Which hesitation clip of a first
word plays is not compared: the server rotated them across its whole process, which per-call records do not capture.

usage: python opp_minicpmo/check_run_records.py RECORDS_DIR [--catalog languages/en_US/domains/booking/catalog.json] [--tokenizer tokenizer.json] [--show N]
       (--tokenizer: the model's tokenizer.json; needs the `tokenizers` package)"""
import argparse
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opp import catalog as C, reader, resume, select as S  # noqa: E402
from opp_minicpmo import config  # noqa: E402

# The development server's record format. Its field names predate the paper's vocabulary; they are read here, never written.
F = dict(read='decode', text='decoded_text', ids='token_ids', closed='closed', form='path', clip='opening',  # vocabulary: record field
         played='said', prefill='bos_text', played_turn='filler', forced='forced_continuation',      # vocabulary: record field
         first_word_form='firstword', settings='settings', on='fillers_on', force='opening_force')   # vocabulary: record field
FORMS = {'exact': S.EXACT, F['first_word_form']: S.FIRST_WORD, 'none': S.NONE}


def calls(root):
    for p in sorted(glob.glob(os.path.join(root, '**', 'turns.jsonl'), recursive=True)):
        recs = sorted((json.loads(l) for l in open(p)), key=lambda r: r.get('turn', 0))
        if recs: yield p, recs


def is_opp(recs):
    """A call of the paper's OPP condition: clips on, and no clip of another response's words ever forced."""
    s = recs[0].get(F['settings']) or {}
    return bool(s.get(F['on'])) and s.get(F['force']) is False


def check_selection(root, cat, show):
    st, diffs, rot = collections.Counter(), [], C.Rotation()
    for path, recs in calls(root):
        if not is_opp(recs): continue
        st['calls'] += 1
        played, forms = [], []
        for r in recs:
            d = r.get(F['read'])
            if not d:
                played.append(r.get(F['played_turn'])); forms.append(None); continue
            sel = S.select(d[F['text']], cat, rot, played, forms)
            form = FORMS.get(d[F['form']], d[F['form']])
            clip = d.get(F['clip']) if form != S.NONE else None
            mine = None if sel.clip is None else (sel.clip.word if sel.form == S.FIRST_WORD else sel.clip.text)
            ok = sel.form == form and mine == clip and (sel.played or None) == (d.get(F['played']) or None)
            st['turns'] += 1; st['agree' if ok else 'differ'] += 1
            if ok and form == S.EXACT:
                st['exact'] += 1; st['prefill_agree'] += resume.model_text(sel.played) == d.get(F['prefill'])
            if not ok: diffs.append((path, r.get('turn'), d[F['text']], (form, clip), (sel.form, mine, sel.reason)))
            played.append(r.get(F['played_turn'])); forms.append(form)
    print(f"step 2: {st['agree']} / {st['turns']} turns agree in {st['calls']} calls; "
          f"prefill: {st['prefill_agree']} / {st['exact']} exact matches")
    for x in diffs[:show]: print('  differs:', x)
    return not diffs and st['prefill_agree'] == st['exact']


def check_reading(root, tokenizer, show):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer)
    decode = lambda ids: tok.decode(list(ids), skip_special_tokens=True)
    st, bad = collections.Counter(), []
    for path, recs in calls(root):
        for r in recs:
            d = r.get(F['read'])
            if not d or not d.get(F['ids']): continue
            ids = d[F['ids']]
            st['reads'] += 1
            stop_ok = (decode(ids) == d[F['text']] and reader.unit_closed(d[F['text']]) == d.get(F['closed'])
                       and not any(reader.unit_closed(decode(ids[:k])) for k in range(1, len(ids))))
            st['reads_agree'] += stop_ok
            if not stop_ok: bad.append(('step 1', path, d[F['text']]))
            fc = d.get(F['forced'])
            if fc is None or d[F['form']] == 'none': continue
            st['forced'] += 1
            c = resume.continuation_after(ids, d[F['played']], decode)
            # the server also cut before tokens its sampler forbids; without that list, its ids must be a prefix of ours
            same = c['ids'] == fc['ids'] or (c['ids'][:len(fc['ids'])] == fc['ids'] and fc['reason'].startswith('forced (cut'))
            st['forced_agree'] += same
            if not same: bad.append(('continuation', path, d[F['text']], fc['ids'], c['ids']))
    print(f"step 1: {st['reads_agree']} / {st['reads']} reads agree; continuation: {st['forced_agree']} / {st['forced']}")
    for x in bad[:show]: print('  differs:', x)
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('records')
    ap.add_argument('--catalog', default=str(config.CATALOG))
    ap.add_argument('--tokenizer')
    ap.add_argument('--show', type=int, default=10)
    a = ap.parse_args()
    ok = check_selection(a.records, C.load(a.catalog), a.show)
    if a.tokenizer: ok = check_reading(a.records, a.tokenizer, a.show) and ok
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
