"""Independent CPU check of bound(a, b, c) on the raw 0..1 Dice scale.

Run with python -B hwh_dice_check.py beside dice_bound.py. Output goes to stdout.
Exhaustive validation uses all subsets, including empty sets and ground-truth
points outside both predictions. Larger cases use exact integer optimization
with no floating-point roots or continuous relaxation.
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random


SEED = 42
VOLUME = 240 * 240 * 155
ATOL = 2e-14


def exhaustive(n):
    """For each ordered (A, B), enumerate every G. Factorial scales all Dice to integers."""
    masks = range(1 << n)
    size = [bin(x).count("1") for x in masks]
    scale = math.factorial(2 * n)
    dice = [[scale if not (a or g) else 2 * size[a & g] * scale // (size[a] + size[g])
             for g in masks] for a in masks]
    for a in masks:
        for b in masks:
            value = max(u - v for u, v in zip(dice[a], dice[b]))
            yield (size[a], size[b], size[a & b]), Fraction(value, scale)


def exact(a, b, c):
    """Independent exact discrete maximization by comparing neighboring fractions.

    For nonempty predictions, adding A-only and removing B-only voxels
    improves the objective. For b<=a the value cannot exceed the A-only
    contribution with all other voxels excluded. For b>a adding outside
    voxels never helps. Search G=(A minus B) plus z intersection voxels.

    Writing x=a-c and m=b+x, the forward difference divided by two is
    a/[(a+x+z)(a+x+z+1)] - m/[(m+z)(m+z+1)]. It is nonpositive if b<=a.
    Otherwise the ratio of the positive terms decreases with z. Binary
    search therefore finds a global optimizer including endpoint ties.
    """
    if not a or not b:
        return Fraction(int(a != b)), 'empty'
    x = a - c

    def value(z):
        g = x + z
        return Fraction(2 * g, a + g) - Fraction(2 * z, b + g)

    lo, hi = 0, c
    while lo < hi:
        mid = (lo + hi) // 2
        if value(mid + 1) > value(mid):
            lo = mid + 1
        else:
            hi = mid
    kind = 'left' if lo == 0 else ('right' if lo == c else 'interior')
    return value(lo), kind


def large_cases():
    rng = random.Random(SEED)
    for n in (VOLUME, 2**31 - 1, 10**12):
        for a, b, c in [(n, 0, 0), (0, n, 0), (n, n, n), (n-1, n, n-1),
                        (n, n-1, n-1), (n-1, n-1, n-2), (n//2, n//2, 0),
                        (n-7, n-4, n-8), (n-5, n-3, n-6), (1, n, 1)]:
            yield a, b, c
        for i in range(1600):
            if i % 2 == 0:
                # Arbitrary sizes and feasible overlap, including disjoint sets.
                a, b = rng.randrange(n+1), rng.randrange(n+1)
                c = rng.randint(max(0, a+b-n), min(a, b))
            else:
                # Almost identical masks with relatively few changed voxels.
                c = rng.randint(n//3, n-2000)
                a, b = c + rng.randrange(1001), c + rng.randrange(1001)
            yield a, b, c
            yield b, a, c


def audit(bound):
    max_error = 0.0
    worst = None

    def compare(counts, expected):
        nonlocal max_error, worst
        actual = float(bound(*counts))
        error = abs(actual - float(expected))
        if not (0 <= actual <= 1 and error <= ATOL):
            raise AssertionError((counts, actual, expected, error))
        if error > max_error:
            max_error, worst = error, counts

    pairs = triples = 0
    references = {}
    for n in range(8):
        for counts, expected in exhaustive(n):
            pairs += 1
            triples += 1 << n
            if counts not in references:
                references[counts] = exact(*counts)[0]
            if references[counts] != expected:
                raise AssertionError((counts, expected, references[counts]))
            compare(counts, expected)
    kinds = Counter()
    for counts in large_cases():
        expected, kind = exact(*counts)
        kinds[kind] += 1
        compare(counts, expected)
    return dict(verified=True, seed=SEED, absolute_tolerance=ATOL, max_abs_error=max_error,
                max_abs_error_at=worst, universe_sizes=list(range(8)), ordered_prediction_pairs=pairs,
                exhaustive_ordered_triples=triples, unique_small_count_tuples=len(references),
                large_checks=sum(kinds.values()), large_optima=dict(kinds))


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'
    from dice_bound import bound
    result = audit(bound)
    for file in [Path(__file__), Path(__file__).with_name('dice_bound.py')]:
        result[file.name + '_sha256'] = sha256(file.read_bytes()).hexdigest()
    print(json.dumps(result, indent=2))
