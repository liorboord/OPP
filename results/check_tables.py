"""Recompute the paper's evaluation figures from the files in results/ alone, and compare them with the paper.

    python results/check_tables.py          # prints each figure, computed and as published; exits 1 on a mismatch

Covers Table I (TTFA by turn group, with the turn counts under it), Table II (responses rated poor) and the figures of
Section IV that these files support. Point estimates and counts only: the paper's intervals come from resampling calls,
which this script does not repeat.
"""
import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def load(name):
    with open(HERE / name, newline='') as f:
        return list(csv.DictReader(f))


def num(x):
    return float(x) if x != '' else None


def med(xs, scale=1000):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) / scale, len(xs)


def figures():
    """Every figure as (label, computed, published), the computed value formatted as the paper prints it."""
    out = []
    add = lambda label, value, published: out.append((label, value, published))
    s2 = lambda v: f'{v:.2f}'
    pct = lambda a, n: f'{100 * a / n:.1f}%'

    t66 = load('run66_turns.csv')
    by = {}
    for r in t66:
        by.setdefault((r['call'], r['turn']), {})[r['condition']] = r
    pairs = [(v['opp'], v['baseline']) for v in by.values()]
    scored = [(o, b) for o, b in pairs if o['scored'] == '1']
    add('scored turns per condition', str(len(scored)), '541')
    add('calls', str(len({o['call'] for o, _ in scored})), '84')

    # Table I: groups are what OPP did on the turn; the baseline is measured on the same turns
    groups = [('All scored turns', lambda o: True, '541', ('0.56', '1.53', '-0.99', None, '1.66', '2.30')),
              ('Clip played', lambda o: o['path'] in ('exact', 'first_word'), '409 (75.6%)',
               ('0.51', '1.53', '-1.02', '0.41', '1.57', '2.40')),
              ('Exact match', lambda o: o['path'] == 'exact', '347 (64.1%)', ('0.50', '1.53', '-1.03', '0.43', '1.55', '2.44')),
              ('First word', lambda o: o['path'] == 'first_word', '62 (11.5%)', ('0.65', '1.52', '-0.87', '0.20', '1.98', '1.53')),
              ('No clip', lambda o: o['path'] == 'none', '132 (24.4%)', ('1.73', '1.52', '+0.18', None, '1.73', '1.54'))]
    counts = {'OPP': [], 'baseline': []}
    for name, pred, turns, pub in groups:
        g = [(o, b) for o, b in scored if pred(o)]
        n = str(len(g)) if name == 'All scored turns' else f'{len(g)} ({100 * len(g) / len(scored):.1f}%)'
        add(f'Table I, {name}: turns', n, turns)
        opp_ttfa, n_o = med(num(o['ttfa_ms']) for o, _ in g)
        base_ttfa, n_b = med(num(b['ttfa_ms']) for _, b in g)
        d = [num(o['ttfa_ms']) - num(b['ttfa_ms']) for o, b in g if o['ttfa_ms'] and b['ttfa_ms']]
        diff = float(np.median(d)) / 1000
        add(f'Table I, {name}: TTFA OPP', s2(opp_ttfa), pub[0])
        add(f'Table I, {name}: TTFA baseline', s2(base_ttfa), pub[1])
        add(f'Table I, {name}: difference', f'{diff:+.2f}'.replace('+-', '-') if diff >= 0 else f'{diff:.2f}', pub[2])
        for k, v in zip(counts, (n_o, n_b)):
            counts[k].append(str(v))
    published = {'OPP': '476, 364, 313, 51, 112', 'baseline': '487, 374, 321, 53, 113'}
    for k, v in counts.items():
        add(f'Table I note, turns measured: {k}', ', '.join(v), published[k])

    # Section IV, time to first audio
    opp_all = [num(o['ttfa_ms']) for o, _ in scored if o['ttfa_ms']]
    base_all = [num(b['ttfa_ms']) for _, b in scored if b['ttfa_ms']]
    add('mean TTFA, baseline', s2(np.mean(base_all) / 1000), '1.65')
    add('mean TTFA, OPP', s2(np.mean(opp_all) / 1000), '0.97')
    add('90th percentile TTFA, baseline', s2(np.percentile(base_all, 90) / 1000), '2.68')
    add('90th percentile TTFA, OPP', s2(np.percentile(opp_all, 90) / 1000), '1.80')
    from_end = lambda r: num(r['ttfa_ms']) - num(r['turn_detection_ms']) if r['ttfa_ms'] and r['turn_detection_ms'] else None
    add('TTFA from the detected turn end, baseline', s2(med(from_end(b) for _, b in scored)[0]), '1.25')
    add('TTFA from the detected turn end, OPP', s2(med(from_end(o) for o, _ in scored)[0]), '0.25')
    add('false starts of 541, OPP and baseline', f"{sum(o['false_start'] == '1' for o, _ in scored)} and "
        f"{sum(b['false_start'] == '1' for _, b in scored)}", '65 and 54')

    # Section IV, after the clip
    gap = lambda pred: med(num(o['gap_after_clip_ms']) for o, _ in scored if pred(o) and o['gap_after_clip_ms'])[0]
    add('pause after the clip, median', s2(gap(lambda o: True)), '0.41')
    add('pause after an exact-match clip, median', s2(gap(lambda o: o['path'] == 'exact')), '0.43')
    live_opp = med(num(o['live_onset_ms']) for o, _ in scored if o['live_onset_ms'])[0]
    first_base = med(num(b['ttfa_ms']) for _, b in scored if b['ttfa_ms'])[0]
    add('live voice (OPP) minus baseline first sound, difference of medians', s2(live_opp - first_base), '0.13')
    sub = lambda pred: float(np.median([num(o['continuation_ms']) - num(b['continuation_ms']) for o, b in scored
                                        if pred(o) and o['continuation_ms'] and b['continuation_ms']])) / 1000
    add('time to continuation (TTC), paired median difference', s2(sub(lambda o: True)), '-0.63')
    add('TTC after a first-word clip, paired median difference', f"{sub(lambda o: o['path'] == 'first_word'):+.2f}", '+0.24')

    # Section IV, turns excluded from scoring, and all turns played
    unscored = [(o, b) for o, b in pairs if o['scored'] == '0']
    add('turns excluded from scoring', str(len(unscored)), '112')
    for label, sub, pub in (('excluded turns', unscored, ('0.70', '1.54', '63', '-1.01')),
                            ('all 653 turns', pairs, ('0.56', '1.53', None, '-1.00'))):
        o_m, n_o = med(num(o['ttfa_ms']) for o, _ in sub)
        b_m, n_b = med(num(b['ttfa_ms']) for _, b in sub)
        add(f'{label}: median TTFA, OPP', s2(o_m), pub[0])
        add(f'{label}: median TTFA, baseline', s2(b_m), pub[1])
        if pub[2]:
            add(f'{label}: turns measured in each condition', f'{n_o} and {n_b}', f'{pub[2]} and {pub[2]}')
        d = [num(o['ttfa_ms']) - num(b['ttfa_ms']) for o, b in sub if o['ttfa_ms'] and b['ttfa_ms']]
        add(f'{label}: paired median difference', s2(np.median(d) / 1000), pub[3])

    # Table II and the response quality paragraph (run 66's own judge session)
    j66 = [r for r in load('run66_judgments.csv') if r['response_run'] == '66']
    key = lambda r: (r['call'], r['turn'], r['condition'])
    scored_keys = {(o['call'], o['turn']) for o, _ in scored}
    for judge, pub in (('1', ('14.8%', '12.4%', '3.2%', '1.3%')), ('2', ('14.4%', '13.1%', '1.3%', '1.1%'))):
        for i, cond in enumerate(('baseline', 'opp')):
            rs = [r for r in j66 if r['judge'] == judge and r['condition'] == cond and (r['call'], r['turn']) in scored_keys]
            add(f'Table II, poor, judge {judge}, {cond} (of {len(rs)})', pct(sum(r['quality'] == 'poor' for r in rs), len(rs)), pub[i])
            m = [r for r in rs if r['prefix_marked'] == '1']
            add(f'prefix rated wrong, judge {judge}, {cond}', pct(sum(r['prefix_fit'] == 'wrong' for r in m), len(m)), pub[2 + i])
    fw = {(o['call'], o['turn']) for o, _ in scored if o['path'] == 'first_word'}
    for judge in ('1', '2'):
        n = {c: sum(r['quality'] == 'poor' for r in j66 if r['judge'] == judge and r['condition'] == c
                    and (r['call'], r['turn']) in fw) for c in ('opp', 'baseline')}
        add(f'first-word turns rated poor, judge {judge}, OPP and baseline', f"{n['opp']} and {n['baseline']}", '4 and 5')
    level = {}
    for r in j66:
        level.setdefault(key(r), {})[r['judge']] = r['quality']
    both = [v for v in level.values() if len(v) == 2]
    add('judges give the same level', f"{100 * sum(v['1'] == v['2'] for v in both) / len(both):.0f}%", '79%')
    add('judges agree on poor or not', f"{100 * sum((v['1'] == 'poor') == (v['2'] == 'poor') for v in both) / len(both):.0f}%", '93%')
    j72 = load('run72_judgments.csv')
    again = [r for r in j72 if r['response_run'] == '66']
    first = {(key(r), r['judge']): r['quality'] for r in j66}
    rep = {j: sum(first[(key(r), j)] == r['quality'] for r in again if r['judge'] == j) for j in ('1', '2')}
    add('responses rated again in a later session', str(len(again) // 2), '120')
    add('own level repeated, judge 1 and judge 2', f"{rep['1']} and {rep['2']}", '88 and 98')

    # What reading adds: the blind prefix (run 72), paired by turn with OPP in run 66
    t72 = {(r['call'], r['turn']): r for r in load('run72_turns.csv')}
    bp = [(t72[(o['call'], o['turn'])], o) for o, _ in scored]
    add('blind prefix, median TTFA', s2(med(num(x['ttfa_ms']) for x, _ in bp)[0]), '0.43')
    d = [num(x['ttfa_ms']) - num(o['ttfa_ms']) for x, o in bp if x['ttfa_ms'] and o['ttfa_ms']]
    add('blind prefix minus OPP, paired median', s2(np.median(d) / 1000), '-0.10')
    add('blind prefix, gap after the prefix', s2(med(num(x['gap_after_clip_ms']) for x, _ in bp)[0]), '0.57')
    blind = [r for r in j72 if r['condition'] == 'blind_prefix']
    for judge, pub in (('1', ('17.0%', '10.1%', '52')), ('2', ('19.4%', '6.4%', '33'))):
        rs = [r for r in blind if r['judge'] == judge]
        add(f'blind prefix, poor, judge {judge} (of {len(rs)})', pct(sum(r['quality'] == 'poor' for r in rs), len(rs)), pub[0])
        m = [r for r in rs if r['prefix_marked'] == '1']
        w = sum(r['prefix_fit'] == 'wrong' for r in m)
        add(f'blind prefix, prefix rated wrong, judge {judge}', f'{pct(w, len(m))} ({w} of {len(m)})', f'{pub[1]} ({pub[2]} of 514)')
    return out


# Where the paper, as of 2026-12-10, prints a figure that the data do not give, and why. Shown, never counted as a match.
KNOWN = {}


def main():
    bad = 0
    for label, value, published in figures():
        ok = value == published
        mark = 'ok ' if ok else 'kn ' if label in KNOWN else 'XX '
        bad += not ok and label not in KNOWN
        print(f'{mark} {label:62s} {value:>22s}   paper {published}')
        if not ok and label in KNOWN:
            print(f'      known difference: {KNOWN[label]}')
    print(f'\n{bad} mismatch(es)' if bad else '\nevery figure matches the paper' + (', apart from the known differences marked kn' if KNOWN else ''))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
