"""CPU budget allocation. No model evaluation or patient data."""
from fractions import Fraction
from itertools import product
import numpy as np

TOTAL = 67416196
BUDGETS = (20, 30, 40, 50)
BLOCKS = ('decoder4.conv_block', 'decoder5.conv_block', 'encoder4.layer', 'encoder5.layer')
KEYS = tuple(f'{block}.conv{i}.conv' for block in BLOCKS for i in (1, 2))
FIXED = {k: {'encoder5.layer.conv1.conv': 96, 'encoder5.layer.conv2.conv': 112}.get(k)
         for k in KEYS}


def bounds(b):
    return (TOTAL*b + 99)//100, TOTAL*(2*b+1)//200


def options(cin, cout, eigenvalues):
    """Index 0 is the intact convolution. Other indices are positive ranks."""
    values = np.asarray(eigenvalues, dtype=np.float64)
    if values.shape != (cout,) or not np.isfinite(values).all() or (np.diff(values) > 0).any():
        raise ValueError('invalid spectrum')
    if values[-1] < -1e-9 * max(0, values[0]):
        raise ValueError('negative covariance eigenvalue')
    tail = np.cumsum(np.maximum(0, values)[::-1])[::-1]
    if tail[0] > 0:
        tail = tail / tail[0]
    full, unit = 27*cin*cout, 27*cin+cout
    largest = (full-1)//unit
    reductions = full - np.arange(largest+1, dtype=np.int64)*unit
    reductions[0] = 0
    tail[0] = 0
    return reductions, tail[:largest+1]


def greedy(opts, lower, upper):
    """Minimize incremental loss per parameter saved, with a final integer repair."""
    keys = sorted(opts)
    if lower > upper or lower < 0 or sum(int(s.max()) for s, _ in opts.values()) < lower:
        raise ValueError('unreachable budget')
    indices = dict.fromkeys(keys, 0)
    trace, saved = [], 0
    while saved < lower:
        best = None
        for k in keys:
            savings, losses = opts[k]
            cur = indices[k]
            stop = cur if cur else len(savings)
            ds = savings[1:stop]-savings[cur]
            feasible = np.flatnonzero((ds > 0) & (ds <= upper-saved))
            if not feasible.size:
                continue
            # Reverse order so that exact ties within the layer prefer larger ranks.
            candidates = feasible[::-1]+1
            rate = (losses[candidates]-losses[cur])/(savings[candidates]-savings[cur])
            j = int(rate.argmin())
            proposal = (float(rate[j]), k, -int(candidates[j]))
            if best is None or proposal < best:
                best = proposal
        if best is None:
            raise ValueError(f'no feasible step at {saved} saved')
        score, k, minus_r = best
        proposed = r = -minus_r
        cur = indices[k]
        savings, losses = opts[k]
        offset = saved-int(savings[cur])
        if offset+savings[r] >= lower:
            r = int(np.flatnonzero(offset+savings >= lower)[-1])
        gain = int(savings[r]-savings[cur])
        saved += gain
        assert gain > 0 and saved <= upper
        trace.append(dict(step=len(trace)+1, layer=k, old=cur, proposed=proposed, rank=r,
                          proposed_rate=score, added_error=float(losses[r]-losses[cur]),
                          gain=gain, saved=saved, remaining=lower-saved))
        indices[k] = r
    return dict(ranks={k: r or None for k, r in indices.items()}, saved=saved,
                parameters=TOTAL-saved, reduction_pct=100*saved/TOTAL,
                loss={k: float(opts[k][1][r]) for k, r in indices.items()}), trace


def prune_plan(shapes, orders, target, lower, upper):
    """One hidden channel removes a first-layer filter and a second-layer input."""
    rules = []
    for block in BLOCKS:
        (i, h), (h2, o) = (shapes[block+f'.conv{j}.conv'] for j in (1, 2))
        assert h == h2 and sorted(orders[block]) == list(range(h))
        rules.append((h, 27*(i+o)))
    fraction = Fraction(target, sum(h*c for h, c in rules))
    choices = []
    for h, c in rules:
        ideal = h*fraction
        n = ideal.numerator//ideal.denominator
        choices.append(sorted({min(h-1,n), min(h-1,n+int(ideal > n))}))
    candidates = []
    for cut in product(*choices):
        saved = sum(n*c for n, (_, c) in zip(cut, rules))
        if lower <= saved <= upper:
            drift = sum(abs(Fraction(n,h)-fraction) for n,(h,_) in zip(cut,rules))
            candidates.append((abs(saved-target), drift, cut, saved))
    if not candidates:
        raise ValueError('no budget-matched integer pruning plan')
    gap, _, cut, saved = min(candidates)
    return dict(parameters=TOTAL-saved, saved=saved, reduction_pct=100*saved/TOTAL,
                gap_parameters=gap, target_fraction=float(fraction),
                removed=dict(zip(BLOCKS,cut)),
                keep={k: sorted(orders[k][n:]) for k,n in zip(BLOCKS,cut)})


def feasibility(opts, shapes):
    """Bound the largest step along a constructive path from O to rank 1."""
    path = {}
    for k, (savings, _) in opts.items():
        path[k] = dict(max_saving=int(savings[1]), largest_rank=len(savings)-1,
                       largest_step=int(np.diff(np.sort(savings)).max()))
    cap = sum(v['max_saving'] for v in path.values())
    step = max(v['largest_step'] for v in path.values())
    channel_cap = sum((shapes[k+'.conv1.conv'][1]-1)*27*(
        shapes[k+'.conv1.conv'][0]+shapes[k+'.conv2.conv'][1]) for k in BLOCKS)
    for b in BUDGETS:
        lo, hi = bounds(b)
        assert min(cap,channel_cap) >= lo and step <= hi-lo+1
    return dict(layers=path, max_lowrank=cap, max_pruned=channel_cap, max_step=step)
