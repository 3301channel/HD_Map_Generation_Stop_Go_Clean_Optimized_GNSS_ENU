"""Bounded repair searches, measured by the unchanged registration collector."""
from contextlib import closing
import copy
import json
from pathlib import Path


def add_arguments(parser):
    import argparse
    parser.add_argument('--auto-connectivity', action=argparse.BooleanOptionalAction, default=True,
                        help='bounded extra searches for deficient candidate graph units; all quality gates remain enforced')
    parser.add_argument('--auto-connectivity-max-pairs', type=int, default=64)
    parser.add_argument('--auto-connectivity-rounds', type=int, default=2)


def validate_arguments(args):
    if not 1 <= args.auto_connectivity_max_pairs <= 256:
        raise ValueError('auto-connectivity-max-pairs must be between 1 and 256')
    if not 1 <= args.auto_connectivity_rounds <= 4:
        raise ValueError('auto-connectivity-rounds must be between 1 and 4')


def accepted_records(rows):
    result = []
    for row in rows:
        metrics = row['metrics']
        candidates = metrics.get('_accepted_hypotheses', [])
        if not candidates and metrics.get('accepted') and not metrics.get('rejection_reasons'):
            candidates = [metrics]
        result.extend(dict(target=row['target'], source=row['source'], kind=row['kind'], metrics=m)
                      for m in candidates)
    return result


def repair_connectivity(reg, nodes, cache, motion_priors, labels, args, state, rows, collector):
    from auto_connectivity import plan_connectivity_repairs
    from candidate_recovery import merge_retry
    from checkpoint_collection import collect_checkpointed
    from joint_registration import pair_random_seed, _json_safe
    if not getattr(args, 'auto_connectivity', False):
        return rows
    validate_arguments(args)
    attempted = set()
    incremental = state['joint_selection'].get('incremental_candidate_cache')
    eligible = (set(range(incremental['old_station_count'], len(nodes)))
                if incremental else None)
    planning_options = {'eligible_nodes': eligible} if eligible is not None else {}
    remaining = args.auto_connectivity_max_pairs
    audit = dict(schema_version=1, status='checking', quality_thresholds_changed=False,
                 maximum_pairs=remaining, maximum_rounds=args.auto_connectivity_rounds,
                 searches_completed=0, rounds=[], graph_acceptance_still_required=True)
    if eligible is not None:
        audit.update(search_scope='new_station_incident_pairs', eligible_node_indices=sorted(eligible))
    state['joint_selection']['auto_connectivity'] = audit
    output = getattr(args, 'output_dir', None)
    root_checkpoint = getattr(args, 'candidate_checkpoint_dir', None)
    if root_checkpoint is None and output is not None:
        root_checkpoint = Path(output)/'candidate_checkpoint'

    def persist():
        if output is not None:
            path = Path(output)/'auto_connectivity.json'
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(_json_safe(audit), indent=2, allow_nan=False)+'\n')
            temporary.replace(path)

    try:
        for round_index in range(args.auto_connectivity_rounds):
            limit = min(remaining, (args.auto_connectivity_max_pairs+args.auto_connectivity_rounds-1)//args.auto_connectivity_rounds)
            plan = plan_connectivity_repairs(nodes, rows, args, max_pairs=limit,
                retry_height_yaw_candidates=max(96, args.height_yaw_candidates),
                attempted_pairs=attempted, neighbor_window=2, **planning_options)
            entries = plan['pairs']
            if len(entries) > limit:
                raise ValueError('automatic repair plan exceeds the remaining pair budget')
            round_audit = dict(round=round_index+1, plan=plan, completed=0)
            audit['rounds'].append(round_audit); persist()
            if not entries:
                break
            runtime_args = copy.copy(args)
            runtime_args.candidate_checkpoint_dir = (Path(root_checkpoint)/'auto_connectivity'/f'round_{round_index+1}'
                                                     if root_checkpoint is not None else None)
            resume = getattr(args, 'resume_candidate_checkpoint', None)
            prior_round = Path(resume)/'auto_connectivity'/f'round_{round_index+1}' if resume else None
            runtime_args.resume_candidate_checkpoint = prior_round if prior_round and prior_round.exists() else None
            schedule, tasks = [], []
            for item in entries:
                key = item['target'], item['source']
                if not (type(key[0]) is int and type(key[1]) is int and 0 <= key[0] < key[1] < len(nodes)):
                    raise ValueError('invalid automatic repair pair indices')
                if eligible is not None and not (set(key) & eligible):
                    raise ValueError('incremental repair must involve a new station')
                if key in attempted:
                    raise ValueError('automatic repair scheduled a pair twice')
                attempted.add(key)
                target, source = nodes[key[0]], nodes[key[1]]
                similarity = reg.descriptor_similarity(cache.descriptor(target.cloud), cache.descriptor(source.cloud))
                schedule.append((target, source, 'auto_connectivity', similarity))
                tasks.append(dict(target=str(target.cloud), source=str(source.cloud), similarity=similarity,
                    motion_prior=motion_priors.get((labels[key[0]], labels[key[1]])),
                    seed=pair_random_seed(getattr(args,'random_seed',0), labels[key[0]], labels[key[1]]),
                    height_yaw_candidates=item['height_yaw_candidates']))
            positions = {(row['target'],row['source']):i for i,row in enumerate(rows)}
            phase_state = {'joint_selection':{}}
            round_audit['checkpoint'] = phase_state['joint_selection']
            print(f'auto connectivity round {round_index+1}: measuring {len(tasks)} extra pairs; quality gates unchanged', flush=True)
            with closing(collect_checkpointed(reg, cache, runtime_args, nodes, schedule, tasks, labels, phase_state, collector)) as results:
                for ordinal, measured in enumerate(results):
                    if ordinal >= len(entries):
                        raise ValueError('automatic repair collector returned excess results')
                    item = entries[ordinal]
                    key = measured['target'], measured['source']
                    if key != (item['target'], item['source']):
                        raise ValueError('automatic repair result order differs from plan')
                    if key in positions:
                        previous = rows[positions[key]]
                        previous['metrics'] = merge_retry(reg, previous['metrics'], measured['metrics'], args, item)
                    else:
                        measured['metrics'] = dict(measured['metrics'], recovery_search=item)
                        positions[key] = len(rows); rows.append(measured)
                    target, source = nodes[key[0]], nodes[key[1]]
                    state['attempts'].append(reg.attempt_record(target, source, 'auto_connectivity',
                        dict(measured['metrics'], accepted=False, selection_status='pending_joint_selection',
                             rejection_reasons=['not_selected_by_joint_graph'])))
                    round_audit['completed'] += 1; audit['searches_completed'] += 1
                    remaining -= 1; persist()
                    print(f'auto connectivity {audit["searches_completed"]}/{args.auto_connectivity_max_pairs}: '
                          f'{labels[key[0]]} <- {labels[key[1]]}', flush=True)
            if round_audit['completed'] != len(entries):
                raise ValueError('automatic repair collector returned incomplete results')
            if not remaining:
                break
        final = plan_connectivity_repairs(nodes, rows, args, max_pairs=1,
            retry_height_yaw_candidates=max(96,args.height_yaw_candidates), attempted_pairs=attempted, neighbor_window=2, **planning_options)
        audit.update(status='search_complete', final_diagnosis=final,
                     budget_exhausted=remaining == 0, final_pair_count=len(rows))
        persist()
        return rows
    except BaseException as error:
        audit.update(status='failed', error=str(error)); persist()
        raise
