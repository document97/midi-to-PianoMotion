"""Segment-parallel planning with exact sequential stitching.

Run on equal-performance cores (performer.cores: the big cores of a hybrid CPU). The score is cut into
``workers * segments_per_worker`` segments of equal note count (work is close
to proportional to notes), each planned from a free state after a warm-up
span and on through a look-ahead span (its last notes are fingered for what follows them, as the sequential
search does). The stitcher replays segment decisions in order from the true state;
where a decision is infeasible at a seam, a short sequential beam search from
the true state repairs it. The result is one consistent plan; parallelism
never weakens a constraint.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import time

from .search import Planner, initial_state

_WORKER = {}


def _init_worker(factory, factory_args, planner_kwargs):
    score, instrument = factory(*factory_args)
    _WORKER['planner'] = Planner(score, instrument, **planner_kwargs)


def _plan_segment(bounds):
    first, warm_first, last, ahead = bounds
    planner = _WORKER['planner']
    best = planner.run(planner.score.groups[warm_first:ahead])[0]
    return [d for d in best.decisions() if first <= d.group < last]


def _group_work(g):
    """Heuristic chord-complexity weight for load-balanced segment partitioning."""
    k = len(g.notes)
    return 1 + k * k


def segment_bounds(groups, count, warm_seconds):
    """(first, warm_first, last, ahead) group ranges with balanced chord-complexity work: decisions are kept for
    first..last, searched from warm_first to ahead (``warm_seconds`` on either side)."""
    total = sum(_group_work(g) for g in groups)
    cuts, running, target = [0], 0, total / count
    for i, g in enumerate(groups):
        running += _group_work(g)
        if running >= target * len(cuts) and i + 1 < len(groups) and len(cuts) < count:
            cuts.append(i + 1)
    cuts.append(len(groups))
    bounds = []
    for first, last in zip(cuts, cuts[1:]):
        warm = first
        while warm > 0 and groups[warm - 1].start > groups[first].start - warm_seconds:
            warm -= 1
        ahead = last
        while ahead < len(groups) and groups[ahead].start < groups[last - 1].start + warm_seconds:
            ahead += 1
        bounds.append((first, warm, last, ahead))
    return bounds


def stitch(planner, decisions, repair_groups=24):
    """Replay decisions from the true state; repair infeasible stretches."""
    groups = planner.score.groups
    state, index, repairs = planner.initial_state(), 0, []
    while index < len(groups):
        successors = planner.expand(state, groups[index], forced=decisions[index].assignment)
        if successors:
            state = min(successors, key=lambda s: s.cost)
            index += 1
            continue
        stop = min(len(groups), index + repair_groups)
        state = planner.run(groups[index:stop], state)[0]
        repairs.append((groups[index].start, groups[stop - 1].start))
        for d in state.decisions():
            if index <= d.group < stop:
                decisions[d.group] = d
        index = stop
    return state, repairs


def plan_parallel(factory, factory_args, planner_kwargs=None, workers=8,
                  segments_per_worker=2, warm_seconds=4.):
    planner_kwargs = planner_kwargs or {}
    started = time.perf_counter()
    score, instrument = factory(*factory_args)
    planner = Planner(score, instrument, **planner_kwargs)
    if not score.groups:
        return dict(state=planner.initial_state(), planner=planner, segments=0, workers=1,
                    search_seconds=0., total_seconds=0., repairs=[])
    dur = max(0., score.groups[-1].start - score.groups[0].start)
    # Scale segment count (~8s/segment) so all workers stay saturated with dynamic LPT scheduling
    count = max(1, min(workers * segments_per_worker, int(dur / 8.0)))
    if count <= 1 or workers <= 1:
        state = planner.run(score.groups)[0]
        elapsed = time.perf_counter() - started
        return dict(state=state, planner=planner, segments=1, workers=1,
                    search_seconds=elapsed, total_seconds=elapsed, repairs=[])
    use_workers = min(workers, count)
    bounds = segment_bounds(score.groups, count, warm_seconds)
    # Submit heaviest segments first (LPT scheduling) to minimize tail straggler idle time
    order = sorted(
        range(len(bounds)),
        key=lambda i: sum(_group_work(g) for g in score.groups[bounds[i][1]:bounds[i][3]]),
        reverse=True,
    )
    decisions = [None] * len(score.groups)
    with ProcessPoolExecutor(use_workers, initializer=_init_worker,
                             initargs=(factory, factory_args, planner_kwargs)) as pool:
        futs = [pool.submit(_plan_segment, bounds[i]) for i in order]
        for fut in as_completed(futs):
            for d in fut.result():
                decisions[d.group] = d
    searched = time.perf_counter() - started
    state, repairs = stitch(planner, decisions)
    return dict(state=state, planner=planner, segments=len(bounds), workers=use_workers,
                search_seconds=searched, total_seconds=time.perf_counter() - started, repairs=repairs)


def plan_serial(factory, factory_args, planner_kwargs=None):
    started = time.perf_counter()
    score, instrument = factory(*factory_args)
    planner = Planner(score, instrument, **(planner_kwargs or {}))
    state = planner.run(score.groups)[0]
    elapsed = time.perf_counter() - started
    return dict(state=state, planner=planner, segments=1, workers=1,
                search_seconds=elapsed, total_seconds=elapsed, repairs=[])
