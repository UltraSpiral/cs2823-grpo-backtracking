"""Learning-rate pilot for the 1.5B supervised recipe.

With the 0.5B learning rate (2e-5), 1.5B supervised runs flip between reading the menu and choosing by letter
position: four of twelve seeds in runs/scale/starts reached lambda >= 0.8 and later fell below 0.3, which no
0.5B run did. This pilot repeats the runs/scale start recipe with two lower learning rates and changes nothing
else: same model, examples, steps, checks, start rule, and saved-checkpoint handling (via onefile).

Choice rule, fixed before any pilot run and based only on supervised training (no GRPO result is used):
  A seed reads the labels stably if some check has lambda >= 0.8 with return accuracy >= 0.9 and no later check
  has lambda < 0.5. The learning rate with the most stable seeds is used for a 1.5B start study; ties go to the
  larger rate, the one closer to the 0.5B setting. If neither rate gives a stable seed, the 1.5B result rests on
  the pre-registered run at 2e-5 alone.
Reported but not used for the choice: the probability of continuing the retreat after DEAD at label-reading
checks (whether stable 1.5B readers sit at the ceiling), and checkpoints that meet the start rule.

Seeds 60-63 belong to no other study.

python -m backtracking.lr_pilot freeze                                   (CPU)
sbatch --array=0-7 ... jobs/gpu.sh lr_pilot run --manifest M --index {index} --output runs/scale/lr-pilot
python -m backtracking.lr_pilot report --manifest M --root runs/scale/lr-pilot      (CPU)
"""
import argparse
import json
from pathlib import Path

from backtracking import scale
from backtracking.common import digest, write_json


LEARNING_RATES = (1e-5, 5e-6)


SEEDS = (60, 61, 62, 63)


BASELINE_RATE = 2e-5


SOURCES = scale.SOURCES + ('backtracking/onefile.py', 'backtracking/lr_pilot.py')


RULE = dict(stable='some check with lambda >= 0.8 and return accuracy >= 0.9, and no later check with lambda < 0.5',
            choose='the rate with the most stable seeds; ties to the larger rate; none stable -> keep 2e-5 results alone')


def freeze(output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'lr-pilot.json'
    if path.exists():
        raise FileExistsError(path)
    template = Path('runs/scale/starts-full.json')
    manifest = json.loads(template.read_text())
    manifest['tasks'] = [dict(label=f'lr{lr:g}-seed{seed}', arm='canonical', seed=seed, learning_rate=lr)
                         for lr in LEARNING_RATES for seed in SEEDS]
    manifest['sft']['learning_rate'] = f'per task: {", ".join(f"{lr:g}" for lr in LEARNING_RATES)} (0.5B and runs/scale: 2e-5)'
    manifest['archive'] = str(scale.ARCHIVE / 'lr-pilot')
    manifest['source_sha256'] = {name: digest(Path(name)) for name in SOURCES}
    manifest['pilot'] = dict(template=str(template), template_sha256=digest(template), rule=RULE,
                             runner='python -m backtracking.lr_pilot run (starts.run with policy.FORMAT_LR set per task, via onefile)')
    with path.open('x') as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(path, f"{len(manifest['tasks'])} tasks")


def run(manifest_path, index, root):
    from backtracking import onefile, policy, starts

    onefile.patch()
    spec = json.loads(manifest_path.read_text())['tasks'][index]
    assert policy.FORMAT_LR == BASELINE_RATE
    policy.FORMAT_LR = spec['learning_rate']
    assert policy.fit_format.__globals__['FORMAT_LR'] == spec['learning_rate']
    print(f"{spec['label']}: supervised learning rate {spec['learning_rate']:g}", flush=True)
    starts.run(manifest_path, index, root)
    write_json(root / spec['label'] / 'learning_rate.json', dict(learning_rate=spec['learning_rate']))


def stable(checks):
    for i, r in enumerate(checks):
        if r['lambda_return'] >= .8 and r['return_accuracy'] >= .9:
            return all(later['lambda_return'] >= .5 for later in checks[i + 1:])
    return False


def checks_of(directory):
    return [json.loads(line) for line in (directory / 'metrics.jsonl').open() if '"check"' in line]


def report(manifest_path, root):
    manifest = json.loads(manifest_path.read_text())
    rows, by_rate = [], {}
    for spec in manifest['tasks']:
        directory = root / spec['label']
        if not (directory / 'PASSED').is_file():
            print(f"{spec['label']}: incomplete")
            continue
        checks = checks_of(directory)
        reading = [r['backward_after_dead'] for r in checks if r['lambda_return'] >= .8 and r['return_accuracy'] >= .9]
        row = dict(label=spec['label'], learning_rate=spec['learning_rate'], seed=spec['seed'], stable=stable(checks),
                   lambdas=[round(r['lambda_return'], 3) for r in checks], after_dead_when_reading=reading,
                   qualifying_steps=[r['step'] for r in checks if r['qualifies']])
        rows.append(row)
        by_rate.setdefault(spec['learning_rate'], []).append(row)
        print(f"{row['label']:16s} stable={row['stable']!s:5s} lambda {row['lambdas']} after-DEAD when reading "
              f"{[round(x, 2) for x in reading]} qualifying {row['qualifying_steps']}")
    baseline = [dict(seed=int(d.name.split('seed')[1].split('.')[0]), stable=stable(checks_of(d)))
                for d in sorted(Path('runs/scale/starts').glob('canonical-seed*')) if (d / 'metrics.jsonl').exists()]
    counts = {lr: sum(r['stable'] for r in by_rate.get(lr, [])) for lr in LEARNING_RATES}
    complete = all(len(by_rate.get(lr, [])) == len(SEEDS) for lr in LEARNING_RATES)
    best = max(LEARNING_RATES, key=lambda lr: (counts[lr], lr)) if complete and max(counts.values()) > 0 else None
    out = dict(manifest_sha256=digest(manifest_path), rule=RULE, stable_seeds=counts, complete=complete,
               chosen_learning_rate=best, baseline_2e5_stable=f"{sum(b['stable'] for b in baseline)} of {len(baseline)}",
               runs=rows)
    write_json(root / 'choice.json', out)
    print('stable seeds by rate', counts, '| at 2e-5:', out['baseline_2e5_stable'], '| chosen', best)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    frozen = commands.add_parser('freeze')
    frozen.add_argument('--output', type=Path, default=Path('runs/scale'))
    ran = commands.add_parser('run')
    ran.add_argument('--manifest', type=Path, required=True)
    ran.add_argument('--index', type=int, required=True)
    ran.add_argument('--output', type=Path, required=True)
    reported = commands.add_parser('report')
    reported.add_argument('--manifest', type=Path, required=True)
    reported.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze(args.output)
    elif args.command == 'run':
        run(args.manifest, args.index, args.output)
    else:
        report(args.manifest, args.root)
