"""Measure reward signal for the unmodified prompt-only initialization."""
import argparse
import json
from pathlib import Path

import torch

from graph_retrace import CALIBRATION_START, forced_suite, free_calibration, scout
from graph_train import Policy


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision('high')
    policy = Policy(args.checkpoint)
    calibration = free_calibration(policy)
    counts = {depth: forced_suite(policy, depth, budget, CALIBRATION_START + offset)
              for depth, budget, offset in ((3, 14, 0), (6, 20, 1000))}
    groups = scout(policy, seed=42, groups=16, rollouts=48, temperature=1.7)
    active = [row for row in groups if row['status'] == 'active']
    contributing = sum(row['contributing'] for row in active)
    goal_groups = sum(row['retained_success'] > 0 for row in active)
    result = dict(checkpoint=str(args.checkpoint.resolve(strict=True)), temperature=1.7,
                  free_calibration=calibration, forced_returns=counts, groups=groups,
                  total_retained=sum(row['retained'] for row in groups),
                  active_groups=len(active), contributing=contributing,
                  active_groups_with_retained_success=goal_groups,
                  sufficient_masked_signal=len(active) >= 2 and contributing >= 12 and goal_groups > 0)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result), flush=True)
    (args.output/'PASSED').touch()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args())
