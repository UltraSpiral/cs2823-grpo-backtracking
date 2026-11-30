"""Measure full-parameter gradient alignment for saved retained rollouts."""
import argparse
import json
from pathlib import Path

import torch

from graph_env import ACTIONS, STOP
from graph_followup import forced_trace
from graph_train import Policy, task

SEEDS = (42, 43, 44)
TARGETS = ('two_edge_log_mass', 'two_edge_log_mass_given_no_stop')
GRAPHS = 16


def target_gradients(policy, params, suite):
    contexts = []
    for seed in suite['seeds'][:GRAPHS]:
        for state, _, correct in forced_trace(seed, suite['depth'], suite['budget'])[1:]:
            contexts.append((policy.prompt(state), [ACTIONS.index(code) for code in correct]))
    accumulated = {}
    for target in TARGETS:
        components = [torch.zeros_like(p) for p in params]
        for start in range(0, len(contexts), 4):
            prompts, targets = zip(*contexts[start:start+4])
            logits = policy.logits(prompts)
            columns = torch.tensor(targets,device=logits.device)
            numerator = logits.gather(1,columns).logsumexp(dim=-1)
            denominator = logits if target==TARGETS[0] else logits[:,:ACTIONS.index(STOP)]
            score = (numerator - denominator.logsumexp(dim=-1)).sum()/len(contexts)
            grads = torch.autograd.grad(score,params)
            for total, grad in zip(components,grads,strict=True):
                total.add_(grad)
        accumulated[target] = components
    return accumulated


def vector_dot(left, right):
    return torch.stack([torch.dot(a.reshape(-1),b.reshape(-1)) for a,b in zip(left,right,strict=True)]).sum()


def rollout_gradient(policy, params, record, temperature):
    episode=task(record['seed'])
    assert episode.goal==record['goal'] and not record['backward']
    prompts, actions=[],[]
    for entry in record['actions']:
        prompts.append(policy.prompt(episode))
        actions.append(ACTIONS.index(entry['action']))
        episode.step(entry['action'])
    assert episode.done and episode.trace==record['actions']
    logits=policy.logits(prompts)/temperature
    indices=torch.tensor(actions,device=logits.device)
    logp=logits.log_softmax(dim=-1).gather(1,indices[:,None]).mean()
    return torch.autograd.grad(logp,params)


def inspect_group(policy, group, suite, temperature):
    params=tuple(p for p in policy.model.parameters() if p.requires_grad)
    references=target_gradients(policy,params,suite)
    norms={key:torch.sqrt(vector_dot(g,g)) for key,g in references.items()}
    rows=[]
    for i,advantage in zip(group['retained'],group['advantages'],strict=True):
        record=group['episodes'][i]
        gradient=rollout_gradient(policy,params,record,temperature)
        norm=torch.sqrt(vector_dot(gradient,gradient))
        projections={}
        for name, reference in references.items():
            dot=vector_dot(gradient,reference)
            projections[name]=dict(raw_dot=dot.item(),
                                   cosine=(dot/(norm*norms[name])).item(),
                                   weighted_dot=(dot * advantage/len(group['retained'])).item())
        rows.append(dict(trajectory=i,success=record['success'],reward=record['reward'],
                         moves=len([a for a in record['actions'] if a['direction']=='forward']),
                         advantage=advantage,projections=projections))
    return rows


def run(args):
    torch.set_float32_matmul_precision('high')
    args.output.mkdir(parents=True,exist_ok=False)
    report={}
    for seed in SEEDS:
        root=Path('runs')/f'qwen-base-retrace-temp17-seed{seed}'
        config=json.loads((root/'return-eval/config.json').read_text())
        train=json.loads((root/'masked/config.json').read_text())
        suite=next(s for s in config['suites'] if s['depth']==3)
        with (root/'masked/metrics.jsonl').open() as handle:
            groups=[r for line in handle if (r:=json.loads(line))['event']=='trajectories'
                    and r['advantages']]
        assert groups
        report[seed]={}
        for phase,group,source in (('before_first_update',groups[0],'starting'),
                                   ('after_last_update',groups[-1],'masked')):
            policy=Policy(config['checkpoints'][source])
            rows=inspect_group(policy,group,suite,train['temperature'])
            summary={}
            for target in TARGETS:
                summary[target]={}
                for label, success in (('success',True),('failure',False)):
                    values=[r['projections'][target]['weighted_dot'] for r in rows if r['success']==success]
                    summary[target][label]=dict(trajectories=len(values),positive=sum(x>0 for x in values),
                                                negative=sum(x<0 for x in values),sum_weighted_dot=sum(values))
            entry=dict(checkpoint=config['checkpoints'][source],group=group['group'],
                       training_graph=group['episodes'][0]['seed'],temperature=train['temperature'],
                       target_graphs=suite['seeds'][:GRAPHS],trajectory_projections=rows, summary=summary)
            report[seed][phase]=entry
            print(seed,phase,group['group'],json.dumps(summary),flush=True)
            del policy
    (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (args.output/'PASSED').touch()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
