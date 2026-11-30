"""Validate and summarize the remaining analyses for the methods/results draft."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from random import Random
from statistics import fmean, median
from types import SimpleNamespace

from graph_env import advantages, select_update_terms

RECIPES = ('prompt', 'shortest', 'retrace')
MODES = ('standard', 'masked')
SEEDS = (42, 43, 44)


def read(path):
    return json.loads(path.read_text())


def checked_result(directory):
    if not (directory/'PASSED').is_file():
        raise RuntimeError(f'Incomplete analysis at {directory}')
    return read(directory/'summary.json')


def capped_attempts(records):
    return fmean(trial['attempts'] if trial['success'] else row['budget']
                 for row in records for trial in row['rollouts'])


def unforced(root, core, recipes=RECIPES):
    response = {}
    for recipe in recipes:
        destination = root/f'free-{recipe}'
        stats = checked_result(destination)
        config = read(destination/'config.json')
        assert config['suites']==core['held_out_suites']
        with (destination/'per_graph.jsonl').open() as handle:
            raw=[json.loads(line) for line in handle]
        assert len(raw)==7*256
        assert len({(r['policy'],r['depth'],r['graph_seed']) for r in raw})==len(raw)
        response[recipe]={}
        for suite in config['suites']:
            depth=str(suite['depth'])
            by_policy=stats[depth]
            baseline_rows=[r for r in raw if str(r['depth'])==depth and r['policy']=='starting']
            baseline_cost=[capped_attempts([row]) for row in baseline_rows]
            for label,entry in by_policy.items():
                records=[r for r in raw if str(r['depth'])==depth and r['policy']==label]
                assert [r['graph_seed'] for r in records]==suite['seeds']
                assert all(len(r['rollouts'])==config['rollout_replicates'] for r in records)
                trials=[trial for row in records for trial in row['rollouts']]
                assert sum(trial['success'] for trial in trials)==entry['successes']
                assert len(trials)==entry['attempts']==1024
                assert all(e['moves']+e['invalid']+e['stopped']==e['attempts']<=suite['budget']
                           for e in trials)
                assert all(e['success'] or e['stopped'] or e['attempts']==suite['budget']
                           for e in trials)
                entry['mean_capped_attempts']=capped_attempts(records)
                if label!='starting':
                    delta=[capped_attempts([row])-before
                           for row,before in zip(records,baseline_cost,strict=True)]
                    entry['paired_vs_starting']['capped_attempts']=paired_interval(
                        delta,981_600+suite['depth'])
                entry['stop_rate']=entry['stops']/entry['attempts']
                entry['success_with_backtracking']=entry['successes']-entry['success_without_backtracking']
            averaged = {}
            for mode in MODES:
                policies=[by_policy[f'{mode}_{seed}'] for seed in SEEDS]
                means={key:fmean(p[key] for p in policies) for key in (
                    'success_rate','backtracking_rate','valid_action_rate','mean_capped_attempts','stop_rate')}
                successes=sum(p['successes'] for p in policies)
                means['pooled_moves_given_success']=(
                    sum(p['successes']*p['mean_moves_given_success'] for p in policies if p['successes'])
                    /successes if successes else None)
                means['successes']=successes
                means['success_with_backtracking']=sum(p['success_with_backtracking'] for p in policies)
                means['attempts']=sum(p['attempts'] for p in policies)
                averaged[mode]=means
            response[recipe][depth]=dict(per_seed=by_policy, training_seed_means=averaged)
    return response


def gradients(root):
    data=checked_result(root/'alignment')
    assert set(data)==set(map(str,SEEDS))
    summary={}
    for seed, checkpoints in data.items():
        summary[seed]={}
        for phase,entry in checkpoints.items():
            rows=entry['trajectory_projections']
            assert rows and len(entry['target_graphs'])==16
            values={}
            for label in rows[0]['projections']:
                signed=[r['projections'][label]['weighted_dot'] for r in rows]
                cosines=[r['projections'][label]['cosine'] for r in rows]
                assert all(isfinite(x) for x in signed+cosines)
                values[label]=dict(group_dot=sum(signed),
                                   positive=sum(x>0 for x in signed),
                                   negative=sum(x<0 for x in signed),
                                   median_absolute_cosine=median(map(abs,cosines)),
                                   success_or_failure=entry['summary'][label])
            summary[seed][phase]=dict(group=entry['group'],n=len(rows),targets=values)
    return summary


def training_counts(path, subset=None):
    records=[json.loads(line) for line in (path/'metrics.jsonl').open()]
    trajectories=[r for r in records if r['event']=='trajectories']
    groups=[r for r in records if r['event']=='group']
    assert len(groups)==len(trajectories)==12
    for group,steps in zip(groups,trajectories,strict=True):
        assert len(steps['episodes'])==48
        if group['mode']!='standard':
            assert all(not steps['episodes'][index]['backward'] for index in steps['retained'])
        if subset is not None:
            episodes=[SimpleNamespace(**record) for record in steps['episodes']]
            retained, weights, status=advantages(episodes, masked=True)
            assert retained==steps['retained']
            assert all(isclose(a,b,abs_tol=1e-12)
                       for a,b in zip(weights,steps['advantages'],strict=True))
            selected=steps['selected_loss_terms']
            expected=select_update_terms(episodes,retained,weights,subset)[0] if status=='active' else []
            assert selected==expected
            assert all(steps['episodes'][i]['success']==(subset=='success') for i in selected)
            assert set(selected).issubset(steps['retained'])
            assert len(selected)==group['contributing']
    return dict(retained=sum(group['retained'] for group in groups),
                contributing=sum(group['contributing'] for group in groups),
                active_groups=sum(group['status']=='active' for group in groups))


def subsets(root):
    anchor=root/'subsets'
    observed=checked_result(anchor/'stop-diagnostic')
    sample=checked_result(anchor/'return-eval')
    details={label:training_counts(anchor/f'masked-{label}',subset=label)
             for label in ('success','failure')}
    return dict(exact=observed,sampled=sample,training=details)


def paired_interval(values, seed):
    rng=Random(seed)
    samples=sorted(fmean(rng.choices(values,k=len(values))) for _ in range(10_000))
    return dict(change=fmean(values), graph_bootstrap_95=[samples[250],samples[9749]])


def sft_ablation(root):
    summaries={}
    raw={}
    for label in ('targets-on','targets-off'):
        anchor=root/label
        sft=checked_result(anchor/'prep')
        assert sft['backward_loss']==(label=='targets-on')
        exact=checked_result(anchor/'stop-diagnostic')
        sampled=checked_result(anchor/'return-eval')
        training={mode:training_counts(anchor/mode) for mode in MODES}
        summaries[label]=dict(sft=sft, exact=exact,sampled=sampled,training=training)
        rows=[json.loads(line) for line in (anchor/'stop-diagnostic/per_graph.jsonl').open()]
        raw[label]={(row['depth'],row['seed']):row['policies'] for row in rows}
        assert len(raw[label])==256
    comparison={}
    on,off=[summaries[label]['sft'] for label in ('targets-on','targets-off')]
    for key in ('base','seed','graph_seed_start','learning_rate','sft_graphs','steps',
                'batch_size','data_sha256','schedule_sha256','sampled_target_slots'):
        assert on[key]==off[key]
    assert off['supervised_target_slots']['backward']==0<on['supervised_target_slots']['backward']
    for target in ('forward','stop'):
        assert on['supervised_target_slots'][target]==off['supervised_target_slots'][target]
    assert raw['targets-on'].keys()==raw['targets-off'].keys()
    for depth in (3,6):
        comparison[depth]={}
        for arm in MODES:
            comparison[depth][arm]={}
            for metric in ('total_change','choice_change_at_baseline_stop'):
                diffs=[raw['targets-on'][key][arm][metric]-raw['targets-off'][key][arm][metric]
                       for key in raw['targets-on'] if key[0]==depth]
                comparison[depth][arm][metric]=paired_interval(diffs,982_000+depth)
    return dict(conditions=summaries, paired_difference_in_grpo_change=comparison)


def stop_order_sensitivity(core):
    result={}
    for recipe,pairs in core['recipes'].items():
        result[recipe]={}
        for depth in ('3','6'):
            result[recipe][depth]={}
            for mode in MODES:
                selected=[pair['exact_summary'][depth] for pair in pairs.values()]
                result[recipe][depth][mode]=dict(
                    primary_stop_component=fmean(s[mode]['stop_change_at_trained_choices']['mean']
                                                 for s in selected),
                    alternate_stop_component=fmean(s[mode]['baseline_choices']['returned']
                                                   -s['starting']['actual']['returned'] for s in selected))
                for s in selected:
                    assert isclose(s[mode]['actual']['returned']-s['starting']['actual']['returned'],
                                   s[mode]['total_change']['mean'],abs_tol=1e-12)
    return result


def write_unforced_table(path, data):
    names={'prompt':'Prompt only','shortest':'Shortest-path SFT','retrace':'Retracing SFT'}
    lines=[
        r'\begin{table}[htbp]',
        r'\centering',
        r'\caption{Unforced search on matched graphs. One starting policy received 1,024 episodes per depth. Each GRPO column pools 3,072 episodes from three training seeds. Moves are executed edge traversals per successful episode. No estimate is available where no episode succeeded.}',
        r'\small',
        r'\begin{tabular}{llrrrrrr}',
        r'\toprule',
        r'& & \multicolumn{3}{c}{Goal success (\%)} & \multicolumn{3}{c}{Moves per success} \\',
        r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
        r'Starting policy & Depth & Start & Standard & Masked & Start & Standard & Masked \\',
        r'\midrule',
    ]
    for recipe in RECIPES:
        for depth in ('3','6'):
            entry=data[recipe][depth]
            baseline=entry['per_seed']['starting']
            arms=[entry['training_seed_means'][mode] for mode in MODES]
            success=[baseline['success_rate']]+[arm['success_rate'] for arm in arms]
            lengths=[baseline['mean_moves_given_success']]+[arm['pooled_moves_given_success'] for arm in arms]
            cells=[names[recipe],depth]+[f'{100*p:.2f}' for p in success]
            cells += [f'{value:.2f}' if value is not None else '---' for value in lengths]
            lines.append(' & '.join(cells)+r' \\')
    lines.extend((r'\bottomrule',r'\end{tabular}',r'\label{tab:unforced}',r'\end{table}'))
    path.write_text('\n'.join(lines)+'\n')


def run(args):
    core=read(args.core)
    result=dict(unforced=unforced(args.root,core),gradient_alignment=gradients(args.root),
                reward_subsets=subsets(args.root),sft_ablation=sft_ablation(args.root),
                stop_order_sensitivity=stop_order_sensitivity(core))
    path=args.root/'combined-summary.json'
    with path.open('w') as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
        handle.write('\n')
    if args.tex_output is not None:
        write_unforced_table(args.tex_output,result['unforced'])
    print(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('runs/remaining-analyses'))
    parser.add_argument('--core',type=Path,default=Path('runs/matched-protocol-summary.json'))
    parser.add_argument('--tex-output',type=Path)
    run(parser.parse_args())
