"""Development-only colour-reader ablation; test configuration is never changed."""
from __future__ import annotations

import argparse
import copy
import csv
import itertools

from .calibrate import dev_labels, TAUS_LOW, TAUS_HIGH, PASS_SHARES, FAIL_SHARES, _distance
from .common import CONFIGS, DETECTIONS_DIR, MODELS, RESULTS, TABLES_DIR, iter_jsonl, load_json, load_prompts, read_jsonl, save_json, write_jsonl
from .human import HUMAN_CHOICES, VERIFIER_TO_HUMAN
from .rules import verify
from .stats import cohen_kappa

ARMS = ('start_hsv', 'tuned_hsv', 'tuned_clip')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-cache', action='store_true')
    args = parser.parse_args()
    evidence = RESULTS / 'ablation_logs'
    if args.from_cache:
        labels = dev_labels()
        prompts = {p['prompt_id']: p for p in load_prompts('dev') if p['skill'] == 'colour'}
        detections = [d for m in MODELS for d in iter_jsonl(DETECTIONS_DIR / f'dev_{m}.jsonl')
                      if d['prompt_id'] in prompts and f'{m}:{d["image_id"]}' in labels]
        if len(detections) != 80:
            raise SystemExit('Expected exactly 80 labelled development colour images.')
        base = load_json(CONFIGS / 'verifier_start.json')

        def score(config):
            verdicts = [verify(d, prompts[d['prompt_id']], config) for d in detections]
            truth = [labels[f'{d["model"]}:{d["image_id"]}'] for d in detections]
            kappa = cohen_kappa([VERIFIER_TO_HUMAN[v['verdict']] for v in verdicts], truth, HUMAN_CHOICES)
            return kappa, verdicts, truth

        configs = {'start_hsv': copy.deepcopy(base)}
        for reader in ('hsv', 'clip'):
            candidates = []
            for low, high, passed, failed in itertools.product(TAUS_LOW, TAUS_HIGH, PASS_SHARES, FAIL_SHARES):
                if high < low:
                    continue
                config = copy.deepcopy(base)
                config['colour']['reader'] = reader
                config['detection']['colour'] = {'tau_low': low, 'tau_high': high}
                prefix = 'clip_' if reader == 'clip' else ''
                config['colour'][prefix + 'pass_share'] = passed
                config['colour'][prefix + 'fail_share'] = failed
                params = {'tau_low': low, 'tau_high': high, 'pass_share': passed, 'fail_share': failed}
                candidates.append((round(score(config)[0], 6), -_distance(params), config))
            candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
            configs['tuned_' + reader] = candidates[0][2]
        evidence.mkdir(parents=True, exist_ok=True)
        for arm, config in configs.items():
            _, verdicts, truth = score(config)
            for verdict, reference in zip(verdicts, truth):
                verdict['reference_label'] = reference
                verdict['reference_source'] = 'Claude AI vision-language annotation'
                verdict['ablation_arm'] = arm
            write_jsonl(evidence / f'dev_colour_{arm}.jsonl', verdicts)
    rows = []
    for arm in ARMS:
        records = read_jsonl(evidence / f'dev_colour_{arm}.jsonl')
        if len(records) != 80 or any(r['split'] != 'dev' or r['skill'] != 'colour' for r in records):
            raise SystemExit('Invalid development-only ablation evidence.')
        kappa = cohen_kappa([VERIFIER_TO_HUMAN[r['verdict']] for r in records],
                            [r['reference_label'] for r in records], HUMAN_CHOICES)
        rows.append({'arm': arm, 'split': 'dev', 'n_images': len(records), 'kappa': kappa})
        print(f'{arm}: n={len(records)}, development colour kappa={kappa:.6f}')
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    save_json(TABLES_DIR / 'ablation.json', {'selection_split': 'dev', 'test_retuned': False, 'rows': rows})
    with (TABLES_DIR / 'ablation.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tex = '\\begin{tabular}{lc}\n\\toprule\nColour reader & Dev $\\kappa$ \\\\\n\\midrule\n'
    names = {'start_hsv': 'HSV, initial thresholds', 'tuned_hsv': 'HSV, dev-tuned', 'tuned_clip': 'CLIP, dev-tuned'}
    tex += '\n'.join(f'{names[r["arm"]]} & {r["kappa"]:.3f} \\\\' for r in rows)
    tex += '\n\\bottomrule\n\\end{tabular}\n'
    (TABLES_DIR / 'ablation.tex').write_text(tex, encoding='utf-8')


if __name__ == '__main__':
    main()
