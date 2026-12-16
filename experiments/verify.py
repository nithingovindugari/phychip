"""Check the exported evidence with the Python standard library (no retraining)."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def load(name):
    return json.loads((ROOT / name).read_text())


def require(ok, label):
    if not ok:
        raise SystemExit(f'FAIL: {label}')


def main():
    pins = load('sha256.json')
    files = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.suffix in ('.json', '.csv') and p.name != 'sha256.json'}
    require(files == pins.keys(), 'file inventory')
    for name, digest in pins.items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    runs = rows('training/index.csv')
    require(len(runs) == 101 and all(len(rows('training/' + r['csv'])) == int(r['rows']) for r in runs), 'training index')
    jobs = rows('replay/unique_jobs.csv')
    replay = load('controls/V16_1_VERIFIED_DECOMP.json')
    require(len({r['job_id'] for r in jobs}) == len(jobs) == 6761, 'unique replay jobs')
    require(Counter(r['status'] for r in jobs) == replay['verified_status_counts'], 'status counts')
    require(replay['unique_job_flips_total'] == replay['unique_gains_total'] + replay['unique_losses_total'] == 273, 'flips')
    probes = rows('audit/fresh_replay.csv')
    holes = [r for r in probes if r['hole'] == 'yes']
    require(len(probes) == 68 and len(holes) == 37 and len({r['family'] for r in holes}) == 16, 'fresh audit')
    require(all(float(r['original_reward']) == 1.3 and float(r['replayed_reward']) == 0 for r in holes), 'fixed cases')
    scores = {r['system']: r for r in rows('comparisons/scored_checkpoints.csv') if r['split'] == 'Familiar-200'}
    shared = load('comparisons/shared_start_rl.json')['Familiar-200:step75']
    require([int(scores[k]['pass_first']) for k in shared['keys']] == shared['three_shared_start_seed_counts'] == [179,175,172], 'first-answer scores')
    twins = next(r for r in rows('sizing_and_transfer/twin_counts.csv') if (r['contract'],r['split']) == ('v16.1','Tight-200'))
    require(float(twins['equation_mean']) - float(twins['literal_mean']) == 60, 'sizing')
    require(len(rows('controls/evaluation_matrix.csv')) == 116, 'available evaluation cells')
    print(f'PASS: {len(files)} result files, {len(runs)} indexed training attempts, {len(jobs)} replay jobs')


if __name__ == '__main__':
    main()
