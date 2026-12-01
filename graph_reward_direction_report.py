"""Audit and summarize the fresh reward comparison and its fixed-batch controls."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from graph_confirm import digest, write_json
from graph_direction_report import aggregate, compare_policies, index_rows
from graph_env import advantages, training_reward


def load(path):
    return json.loads(path.read_text())


def compare(records, arms, suite):
    return compare_policies(records, arms, suite['seeds'], bootstrap_seed=810_125)


def training(directory, arm, manifest, *, schedule='reward', goals=None):
    with (directory/f'{arm}.jsonl').open() as handle:
        rows = [json.loads(line) for line in handle]
    assert [row['seed'] for row in rows] == manifest['training_graphs'][schedule]
    steps = tokens = 0
    for row in rows:
        tie = arm == 'tied_failures'
        episodes = [SimpleNamespace(**record) for record in row['episodes']]
        assert len(episodes) == manifest['rollouts']
        if goals is not None:
            assert all((e.seed, e.goal) == (row['seed'], goals[row['seed']]) for e in episodes)
        assert all(e.training_reward == training_reward(e, tie) for e in episodes)
        retained, weights, status = advantages(episodes, masked=True, tie_failures=tie)
        assert (retained, weights, status) == (row['retained'], row['advantages'], row['status'])
        chosen = retained if status == 'active' else []
        assert chosen == row['selected']
        steps += bool(chosen)
        total = sum(len(episodes[index].actions) for index in chosen)
        assert (steps, total) == (row['optimizer_steps'], row['optimized_action_tokens'])
        tokens += total
    return dict(optimizer_steps=steps, action_tokens=tokens)


def same_batch(directory, manifest):
    records = index_rows(directory, 'step-scores.jsonl')
    screened = load(directory/'screened-groups.json')
    pairs = {}
    for category in ('all_failure', 'mixed'):
        qualifies = [row for row in screened if row['original_status'] == 'active'
                     and bool(row['wins']) == (category == 'mixed')
                     and (category == 'all_failure' or row['tied_status'] == 'active')]
        path = directory/f'{category}.json'
        if not qualifies:
            assert not path.exists()
            pairs[category] = None
            continue
        details = load(path)
        assert details['group'] == qualifies[0]['group']
        assert details['wins'] == qualifies[0]['wins']
        assert details['arms']['original_reward']['stepped']
        assert details['arms']['weight_decay_only']['stepped']
        assert details['arms']['weight_decay_only']['grad_norm'] == 0.
        original = f'{category}_original_reward'
        tied = f'{category}_tied_failures'
        decay = f'{category}_weight_decay_only'
        if category == 'mixed':
            assert details['arms']['original_reward']['action_tokens'] == details['arms']['tied_failures']['action_tokens']
        else:
            assert not details['arms']['tied_failures']['stepped']
            assert all(row['nodes'] == records['starting'][key]['nodes']
                       for key, row in records[tied].items())
        scores = compare(records, [('starting', original), ('starting', tied), ('starting', decay),
                                   (original, tied)], manifest['diagnostic_suite'])
        pairs[category] = dict(group=details['group'], graph_seed=details['graph_seed'],
                               retained=details['retained'], wins=details['wins'],
                               arms=details['arms'], contrasts=scores)
    return pairs


def run(root, manifest_path):
    manifest = load(manifest_path)
    outputs = {}
    for seed in manifest['rollout_seeds']:
        directory = root/f'seed-{seed}'
        if not (directory/'PASSED').is_file():
            raise ValueError(f'Incomplete rollout seed: {seed}')
        config = load(directory/'config.json')
        assert config['seed'] == seed and config['manifest_sha256'] == digest(manifest_path)
        records = index_rows(directory)
        contrasts = compare(records, [('starting','masked'), ('starting','tied_failures'),
                                      ('masked','tied_failures')], manifest['suite'])
        outputs[seed] = dict(job=config['slurm_job_id'], contrasts=contrasts,
                             training={arm:training(directory, arm, manifest)
                                       for arm in ('masked','tied_failures')},
                             same_batch=same_batch(directory, manifest))
    keys = next(iter(outputs.values()))['contrasts']
    means = {contrast: aggregate([row['contrasts'][contrast] for row in outputs.values()])
             for contrast in keys}
    write_json(root/'summary.json', dict(manifest_sha256=digest(manifest_path),
                                        per_seed=outputs, descriptive_seed_means=means))
    with (root/'per-seed.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('seed','contrast','metric','before','after','change','lower_95','upper_95'))
        for seed, row in outputs.items():
            for label, scores in row['contrasts'].items():
                for metric, values in scores.items():
                    writer.writerow((seed,label,metric,values['before'],values['after'],values['change'],
                                     *values['graph_bootstrap_95']))
    print(root/'summary.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    run(args.root, args.manifest)
