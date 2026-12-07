"""Resolve retained pair alternatives against paths not containing that pair.

Path consistency is internal evidence only. It cannot certify geometric truth.
Resolved ambiguous edges never become evidence for resolving other ambiguities.
"""
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation


def transform_error(left, right):
    delta = np.linalg.inv(left) @ right
    return (float(np.linalg.norm(delta[:3, 3])),
            float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude())))


def independent_paths(edges, target, source, max_hops=6, max_paths=2):
    excluded_pair = frozenset((target, source))
    adjacency = {}
    for index, edge in enumerate(edges):
        if (frozenset((edge.target, edge.source)) == excluded_pair or
                edge.kind.endswith('_cycle_resolved') or
                getattr(edge, 'hypothesis', '') == 'pose_graph_initial'):
            continue
        adjacency.setdefault(edge.target, []).append((edge.source, edge.transform, index))
        adjacency.setdefault(edge.source, []).append((edge.target, np.linalg.inv(edge.transform), index))
    paths, banned = [], set()
    for _ in range(max_paths):
        queue = deque([(target, np.eye(4), [], [target])])
        visited = {target}
        found = None
        while queue:
            current, transform, used, nodes = queue.popleft()
            if current == source:
                found = {'transform': transform, 'edge_indices': used, 'nodes': nodes}
                break
            if len(used) >= max_hops:
                continue
            for neighbour, relative, edge_index in adjacency.get(current, []):
                if edge_index not in banned and neighbour not in visited:
                    visited.add(neighbour)
                    queue.append((neighbour, transform @ relative, used + [edge_index], nodes + [neighbour]))
        if found is None:
            break
        paths.append(found)
        banned.update(found['edge_indices'])
    return paths


def resolve_hypotheses(hypotheses, edges, target, source, translation_limit, rotation_limit):
    paths = independent_paths(edges, target, source)
    evidence = [{'nodes': path['nodes'], 'edge_indices': path['edge_indices'],
                 'transform': path['transform'].tolist()} for path in paths]
    if not paths:
        return None, evidence
    matching = []
    for candidate in hypotheses:
        if not candidate.get('accepted') or candidate.get('rejection_reasons'):
            continue
        errors = [transform_error(candidate['transform'], path['transform']) for path in paths]
        if all(t <= translation_limit and r <= rotation_limit for t, r in errors):
            matching.append(candidate)
    # Refuse disagreement, no matching candidate, and unresolved alternatives.
    if len(matching) != 1:
        return None, evidence
    result = dict(matching[0], cycle_resolution_paths=evidence,
                  selection_status='resolved_by_alternate_path')
    return result, evidence


def gate_unique_candidate(metrics, edges, target, source, translation_limit, rotation_limit):
    """A unique geometric match is not exempt from existing path evidence.

    Two global methods may converge to the same repeated-structure alias. A
    contradictory nonsequential measurement must not poison an already formed
    geometric chain. No path means no additional constraint, and a conflicting
    path never supplies a replacement transform. Path drift can conservatively
    reject a true loop; this check is internal consistency, not ground truth.
    """
    if not metrics.get('accepted') or metrics.get('rejection_reasons'):
        return metrics
    paths = independent_paths(edges, target, source)
    if not paths:
        return metrics
    errors = [transform_error(metrics['transform'], path['transform']) for path in paths]
    evidence = [dict(nodes=path['nodes'], edge_indices=path['edge_indices'],
                     translation_error_m=error[0], rotation_error_deg=error[1])
                for path, error in zip(paths, errors)]
    result = dict(metrics, independent_path_check=evidence)
    if not all(t <= translation_limit and r <= rotation_limit for t, r in errors):
        result.update(accepted=False,
                      rejection_reasons=[*metrics['rejection_reasons'], 'independent_path_conflict'],
                      selection_status='unique_candidate_path_conflict')
    return result


def retain_cycle_evidence(edges, translation_limit, rotation_limit):
    """Remove resolved edges whose independent support did not survive pruning.

    Retained resolved edges cannot support each other, so this is a single pass
    over the same surviving base measurements, not an iterative self-validation.
    """
    kept, rejected = [], []
    for edge in edges:
        if not edge.kind.endswith('_cycle_resolved'):
            kept.append(edge)
            continue
        paths = independent_paths(edges, edge.target, edge.source)
        errors = [transform_error(edge.transform, path['transform']) for path in paths]
        if paths and all(t <= translation_limit and r <= rotation_limit for t, r in errors):
            kept.append(edge)
        else:
            rejected.append(edge)
    return kept, rejected
