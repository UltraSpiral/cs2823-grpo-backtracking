"""Audit and summarize the crossed training schedules from saved rollouts and scores."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from graph_confirm import digest, write_json
from graph_direction import factors
from graph_direction_report import aggregate, index_rows
from graph_env import ACTIONS
from graph_reward_direction_report import compare, load, training
from graph_schedule_replication import ARMS

PRIMARY = 'post_turn_backward_given_legal'


def summarize(path, root):
    manifest = load(path)
    fingerprint = digest(path)
    results = []
    reference = None
    for index, block in enumerate(manifest['blocks']):
        directory = root / f'block-{index}'
        if not (directory / 'PASSED').is_file():
            raise ValueError(f'Incomplete replication block: {directory}')
        config = load(directory / 'config.json')
        assert config['block'] == block and config['manifest_sha256'] == fingerprint
        schedule = block['experiment']
        design = manifest['schedule_designs'][schedule]
        assert [row['seed'] for row in design] == manifest['training_graphs'][schedule]
        balance = Counter((row['goal_branch'], row['goal_first_forward']) for row in design)
        assert len(balance) == 4 and set(balance.values()) == {len(design) // 4}
        records = index_rows(directory)
        assert set(records) == {'starting', *ARMS}
        for rows in records.values():
            for row in rows.values():
                for node in row['nodes'].values():
                    assert len(node['logits']) == len(ACTIONS)
                    derived = factors(node['logits'], node['legal'], node['correct'])
                    assert all(node[field] == value for field, value in derived.items())
        if reference is None:
            reference = records['starting']
        else:
            assert records['starting'] == reference
        contrasts = compare(records, [('starting', arm) for arm in ARMS]
                            + [ARMS], manifest['suite'])
        assert PRIMARY in contrasts['tied_failures_vs_masked']
        stats = {
            arm: training(directory, arm, manifest, schedule=schedule,
                          goals={row['seed']: row['goal'] for row in design})
            for arm in ARMS
        }
        results.append(dict(block=block, job=config['slurm_job_id'], contrasts=contrasts,
                            training=stats))
    names = results[0]['contrasts']
    by_schedule = {
        schedule: {name: aggregate([row['contrasts'][name] for row in results
                                    if row['block']['experiment'] == schedule])
                   for name in names}
        for schedule in manifest['training_graphs']
    }
    means = {name: aggregate([row['contrasts'][name] for row in results]) for name in names}
    write_json(root / 'summary.json', dict(manifest_sha256=fingerprint, primary_metric=PRIMARY,
                                          per_block=results, descriptive_by_schedule=by_schedule,
                                          descriptive_across_blocks=means))
    with (root / 'per-block.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('schedule', 'seed', 'job', 'contrast', 'metric', 'before', 'after',
                         'change', 'lower_95', 'upper_95'))
        for row in results:
            block = row['block']
            for name, metrics in row['contrasts'].items():
                for metric, values in metrics.items():
                    writer.writerow((block['experiment'], block['rollout_seed'], row['job'], name,
                                     metric, values['before'], values['after'], values['change'],
                                     *values['graph_bootstrap_95']))
    print(root / 'summary.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    summarize(args.manifest, args.root)
