"""How much of a success gain is "stops less", and how much is "chooses better letters".

Two checkpoints, start and trained. A hybrid policy takes P(STOP) from one and the choice among the
six letters from the other. Free search (the longrun evaluation, same graphs, same fixed draws) is run
for the four combinations:

    start          stop from start,   letters from start
    stop_only      stop from trained, letters from start
    letters_only   stop from start,   letters from trained
    trained        stop from trained, letters from trained

The stop part of the gain is the Shapley average
    ((stop_only - start) + (trained - letters_only)) / 2
and the letter part is the rest. This is the split used for the first experiment (letters.py), made
on live rollouts instead of fitted tables. A second, cruder check is also reported: each checkpoint
with STOP forbidden.

python -m backtracking.stopsplit run --start C0 --trained C1 --output O.json [--tree --depths 1,2,3]
"""
import argparse
import json
from pathlib import Path


class Hybrid:
    """Policy whose P(STOP) comes from `stop` and whose letter choice comes from `letters`."""

    def __init__(self, stop, letters, forbid_stop=False):
        self.stop, self.letters, self.forbid_stop = stop, letters, forbid_stop
        self.codes, self.tokenizer = letters.codes, letters.tokenizer

    def prompt(self, episode):
        return self.letters.prompt(episode)

    def logits(self, prompts):
        """Log-probabilities over the seven actions (a valid input to log_softmax at temperature 1)."""
        letters = self.letters.logits(prompts).log_softmax(-1)
        if self.forbid_stop:
            p_stop = letters.new_zeros(len(prompts))
        elif self.stop is self.letters:
            return letters
        else:
            p_stop = self.stop.logits(prompts).log_softmax(-1)[:, -1].exp()
        among = letters[:, :-1].log_softmax(-1)  # the six letters, renormalised
        out = letters.clone()
        out[:, :-1] = among + (1 - p_stop).clamp_min(1e-12).log()[:, None]
        out[:, -1] = p_stop.clamp_min(1e-12).log()
        return out


def run(args):
    import torch

    from backtracking import longrun

    if args.tree:
        from backtracking import tree_start
        load = lambda path: tree_start.TreePolicy(path, args.prompt)
    else:
        from backtracking import neutral
        load = lambda path: neutral.load(path, args.system)
    start, trained = load(args.start), load(args.trained)

    def measure(policy):
        with torch.no_grad():
            if args.tree:
                # tree_start.evaluate uses half the graphs from depth 3 on; match it.
                return {str(depth): tree_start.free_search(policy, 2, depth,
                                                           args.graphs if depth < 3 else args.graphs // 2)
                        for depth in args.depths}
            seeds = list(range(longrun.EVAL_START, longrun.EVAL_START + longrun.EVAL_GRAPHS))
            return {'fork': longrun.free_search(policy, seeds)}

    variants = dict(start=Hybrid(start, start), stop_only=Hybrid(trained, start),
                    letters_only=Hybrid(start, trained), trained=Hybrid(trained, trained),
                    start_no_stop=Hybrid(start, start, True), trained_no_stop=Hybrid(trained, trained, True))
    raw = {name: measure(policy) for name, policy in variants.items()}
    result = dict(start=str(args.start), trained=str(args.trained), raw=raw, split={})
    for task in raw['start']:
        key = next(k for k in ('free_success', 'success') if k in raw['start'][task])
        r = {name: raw[name][task][key] for name in variants}
        gain = r['trained'] - r['start']
        stop_part = ((r['stop_only'] - r['start']) + (r['trained'] - r['letters_only'])) / 2
        result['split'][task] = dict(success=r, gain=gain, stop_part=stop_part, letter_part=gain - stop_part,
                                     stop_share=stop_part / gain if abs(gain) > 1e-9 else None)
        print(task, json.dumps(result['split'][task]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=str) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    started = commands.add_parser('run')
    started.add_argument('--start', type=Path, required=True)
    started.add_argument('--trained', type=Path, required=True)
    started.add_argument('--output', type=Path, required=True)
    started.add_argument('--tree', action='store_true')
    started.add_argument('--prompt', default='neutral')
    started.add_argument('--depths', type=lambda text: [int(x) for x in text.split(',')], default=[1, 2, 3])
    started.add_argument('--graphs', type=int, default=64)
    started.add_argument('--system', choices=('instructed', 'neutral'), default='instructed')
    run(parser.parse_args())
