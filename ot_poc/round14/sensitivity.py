"""Descriptive sensitivity to the three shared noise draws. No additional sampling."""
from collections import Counter
from pathlib import Path
from statistics import mean
import csv

ROOT = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    probes = rows(ROOT / 'early' / 'support.csv')
    scores = rows(ROOT.parent / 'round13' / 'report' / 'videos.csv')
    arms = {(r['scene'], r['seed'], r['arm']): r for r in scores}
    seeds = sorted({r['seed'] for r in probes})
    scenes = sorted({r['scene'] for r in probes})
    assert len(seeds) == 3 and len(scenes) == 7 and len(probes) == 21
    assert Counter((r['scene'], r['seed']) for r in probes) == Counter((s, k) for s in scenes for k in seeds)
    for r in probes:
        def arm(name):
            return arms[r['scene'], r['seed'], name]
        r['dG'] = float(arm('NU')['G']) - float(arm('BU')['G'])
        if float(r['short']) >= 1:
            assert arm('NU')['rgb'] == arm('NM')['rgb']
        if float(r['orig']) >= 1:
            assert arm('BU')['rgb'] == arm('BM')['rgb']
        assert abs(float(r['short']) - float(r['orig']) - float(r['contrast_change']) - float(r['state_change'])) < 1e-9

    def stats(group, subset):
        item = dict(group=group, count=len(subset))
        for key in ('orig', 'mixed', 'short'):
            item['unreachable_' + key] = sum(float(r[key]) >= 1 for r in subset)
        for key in ('contrast_change', 'state_change', 'dG'):
            item[key] = mean(float(r[key]) for r in subset)
        item['raised_at_same_state'] = sum(float(r['contrast_change']) > 0 for r in subset)
        item['lower_ungated_G'] = sum(r['dG'] < 0 for r in subset)
        return item

    out = [stats('all', probes)]
    for k in seeds:
        out.append(stats('seed_' + k, [r for r in probes if r['seed'] == k]))
    for key, values in [('seed', seeds), ('scene', scenes)]:
        for v in values:
            out.append(stats('omit_' + key + '_' + v, [r for r in probes if r[key] != v]))
    for status in (False, True):
        out.append(stats('short_unreachable_' + str(status),
                         [r for r in probes if (float(r['short']) >= 1) == status]))
    with (ROOT / 'early' / 'sensitivity.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    for r in out:
        print(r['group'], r['count'], *[round(x, 5) for x in list(r.values())[2:]])


if __name__ == '__main__':
    main()
