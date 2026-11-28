"""Offline reproduction from committed evidence; optional raw-cache and GPU runs."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

from .common import CONFIGS, DETECTIONS_DIR, ROOT, TABLES_DIR, VERDICTS_DIR, load_json, read_jsonl, save_json
from .rules import config_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-cache', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    log_dir = ROOT / 'results/logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with (log_dir / 'reproduction.log').open('w', encoding='utf-8') as log:
        def record(message):
            message = '\n'.join(line.rstrip() for line in message.splitlines()).replace(str(ROOT), '.')
            print(message, flush=True)
            log.write(message + '\n')
            log.flush()

        def run(module, *arguments):
            record('$ python -m ' + module + ' ' + ' '.join(arguments))
            result = subprocess.run([sys.executable, '-m', module, *arguments], cwd=ROOT,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding='utf-8', errors='replace')
            record(result.stdout.rstrip())
            if result.returncode:
                raise SystemExit(result.returncode)

        record('UCS532 P41 reproducibility run ' + datetime.now(timezone.utc).isoformat())
        record('Platform: ' + platform.platform() + '; Python: ' + platform.python_version())
        for package in ('numpy', 'scipy', 'scikit-learn', 'matplotlib', 'pillow'):
            record(package + '==' + importlib.metadata.version(package))
        record('Generation design: SD-1.5 test seeds [0, 1, 2, 3]; SDXL test seeds [1].')
        record('Statistics seeds: headline/difficulty bootstrap 0; paired comparison 1; H4 4; reference ranking 3; validation bootstrap 0.')
        run('compbench.prompts', '--check')
        cfg = load_json(CONFIGS / 'verifier.json')
        if not cfg.get('frozen'):
            raise SystemExit('Refusing to reproduce test results with an unfrozen verifier.')
        expected_hash = config_hash(cfg)
        record('Frozen verifier hash: ' + expected_hash)
        if args.gpu:
            for split in ('dev', 'test'):
                for model in ('sd15', 'sdxl'):
                    seeds = ('1',) if model == 'sdxl' and split == 'test' else ('0', '1', '2', '3')
                    extra = ('--low-vram',) if model == 'sdxl' else ()
                    run('compbench.generate', '--split', split, '--model', model, '--seeds', *seeds, *extra)
                    run('compbench.detect', '--split', split, '--model', model, '--with-shuffle', '--clip')
        if args.from_cache or args.gpu:
            for split in ('dev', 'test'):
                for model in ('sd15', 'sdxl'):
                    if not (DETECTIONS_DIR / f'{split}_{model}.jsonl').exists():
                        raise SystemExit('Download detection-caches.zip from the data-v1 release first.')
                run('compbench.verify', '--split', split)
            run('compbench.coco_check', 'score')
        else:
            record('Mode: offline replay of committed per-image verdict logs; no detector inference or retuning.')
        for model, count, seeds in [('sd15', 1200, {0, 1, 2, 3}), ('sdxl', 300, {1})]:
            rows = read_jsonl(VERDICTS_DIR / f'test_{model}.jsonl')
            if len(rows) != count or {r['seed'] for r in rows} != seeds:
                raise SystemExit(f'Unexpected test count or seed set for {model}.')
            if any(r['config_hash'] != expected_hash for r in rows):
                raise SystemExit(f'Verifier hash mismatch in {model} verdict logs.')
            record(f'{model}: {len(rows)} images; seeds {sorted(seeds)}; verdicts {dict(Counter(r["verdict"] for r in rows))}')
        run('compbench.score', '--split', 'test')
        if args.from_cache or args.gpu:
            run('compbench.controls', '--split', 'test')
            run('compbench.ablate', '--from-cache')
        else:
            record('Controls: retained committed controls_test.json and coco_check.json; raw-cache mode reruns them.')
            run('compbench.ablate')
        run('compbench.human', 'analyse')
        summary = load_json(TABLES_DIR / 'test_summary.json')
        reference = load_json(TABLES_DIR / 'human_validation.json')
        summary['hypotheses']['H5']['call'] = reference['H5']['call']
        summary['hypotheses']['H5']['reference'] = reference['reference_source']
        save_json(TABLES_DIR / 'test_summary.json', summary)
        from .score import write_markdown
        write_markdown(summary, 'test')
        run('compbench.figures')
        record(f'CPU reproduction elapsed seconds: {time.perf_counter() - started:.3f}')
        record('Main table: results/tables/test_headline.csv; validation: results/tables/human_validation.json')


if __name__ == '__main__':
    main()
