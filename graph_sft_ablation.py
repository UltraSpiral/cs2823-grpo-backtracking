"""Hold SFT examples fixed and switch the loss on backward action targets."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random

import torch
import torch.nn.functional as F

from graph_retrace import free_calibration, retracing_examples, scout
from graph_train import FORMAT_LR, Policy, save

SEED = 42
STEPS = 320
BATCH = 4
GRAPHS = 256


def fit_backward_targets(policy, seed, graph_seed_start, backward_loss):
    examples = [
        row for i in range(GRAPHS)
        for row in retracing_examples(policy, graph_seed_start+i, forward_weight=2,
                                      stop_example='early' if i % 8 == 0 else None,
                                      return_kinds=True)
    ]
    data_hash = hashlib.sha256(
        json.dumps(examples,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    optimizer = torch.optim.AdamW(policy.model.parameters(),lr=FORMAT_LR,fused=True)
    rng = Random(seed)
    sample_hash = hashlib.sha256()
    used = Counter()
    for step in range(1, STEPS+1):
        indices = rng.sample(range(len(examples)),BATCH)
        sample_hash.update(bytes(str(indices),encoding='ascii'))
        prompts, actions, kinds = zip(*(examples[index] for index in indices))
        used.update(kinds)
        optimizer.zero_grad(set_to_none=True)
        logits=policy.logits(prompts,full=True)
        losses=F.cross_entropy(logits,policy.codes[list(actions)],reduction='none')
        enabled=losses.new_tensor([backward_loss or kind!='backward' for kind in kinds])
        loss=(losses*enabled).mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(policy.model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if step % 80==0:
            print(f'SFT step {step}, loss {loss.item():.4f}, gradient norm {norm.item():.4f}',
                  flush=True)
    return dict(backward_loss=backward_loss, seed=seed, graph_seed_start=graph_seed_start,
                learning_rate=FORMAT_LR, sft_graphs=GRAPHS, steps=STEPS, batch_size=BATCH,
                data_sha256=data_hash, schedule_sha256=sample_hash.hexdigest(),
                sampled_target_slots=dict(used),
                supervised_target_slots={k:v if backward_loss or k!='backward' else 0
                                         for k,v in used.items()})


def train(args):
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('high')
    args.output.mkdir(parents=True, exist_ok=False)
    policy = Policy(args.checkpoint)
    report = fit_backward_targets(policy, SEED, 1_000_000 + 100 * SEED, args.backward_loss)
    with torch.inference_mode():
        report.update(base=str(args.checkpoint.resolve()),
                      free_calibration=free_calibration(policy),
                      masked_scout=scout(policy, seed=SEED, groups=16, rollouts=48, temperature=1.7))
    (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    save(policy,args.output/'starting_policy',archive=args.archive)
    print(json.dumps({k:v for k,v in report.items() if k!='masked_scout'}),flush=True)
    (args.output/'PASSED').touch()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--backward-loss',action='store_true')
    train(parser.parse_args())
