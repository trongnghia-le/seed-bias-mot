"""
code/seedbias/followup.py
─────────────────────────
Analyses of PROTOCOL.md A11 on existing tracks and results: item 1, power of
the human seed-swap study when the fix probability grows with episode length;
item 2, H2 with p_fp = 0 for GT_S (stored grid cells) and for the null.

    python -m code.seedbias.followup power
    python -m code.seedbias.followup h2
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.special import expit

from code.annotation_sim.simulate import Reviewer, prepare, simulate
from code.seedbias import analysis as AN
from code.seedbias import power as P
from code.seedbias.experiment import CELLS, N_SEEDS, REF, SLICE, FastIdentity, Unit, _null_scores, _rng, load_units
from code.seedbias.sensitivity import SEEDS, SYSTEMS, episode_boxes
from code.utils.files import git_state

BETAS = (0, 0.5, 1)
NU = [q * (1 - q) / P.Q_SD ** 2 - 1 for q in P.QS]
SECONDS = dict(low=dict(gt_ids=20, episodes=20, missed_runs=15, fp_runs=4),
               high=dict(gt_ids=60, episodes=60, missed_runs=45, fp_runs=10))
NO_FP = [CELLS.index({**CELLS[c], 'p_fp': 0}) for c in SLICE]
NO_FP_A0 = [CELLS.index({**CELLS[c], 'a': 0}) for c in NO_FP]


# ── item 1 ───────────────────────────────────────────────────────────────

def clips(unit, u, length):
    """The clips of power._clip_pool: same generator, same start frames."""
    n = min(length * P.FPS, unit.n_frames)
    rng = np.random.default_rng([10, u, length])
    for _ in range(P.N_STARTS):
        f0 = int(rng.integers(1, unit.n_frames - n + 2))
        yield Unit(unit.seq, unit.cls, n, P.crop(unit.gt, f0, n), {t: P.crop(unit.tracks[t], f0, n) for t in P.SEEDS})


def _episodes(args):
    unit, u, length = args
    out = [[], []]
    for clip in clips(unit, u, length):
        for i, seed in enumerate(P.SEEDS):
            out[i].append(episode_boxes(prepare(clip.tracks[seed], clip.gt)))
    return [np.concatenate(x) for x in out]


def alpha_table(n, beta):
    """(mean q over episodes, α), increasing: np.interp(q, *table) solves mean expit(α + β log2 n) = q."""
    alphas = np.arange(-30, 15, 0.02)
    size, count = np.unique(n, return_counts=True)
    return expit(alphas[:, None] + beta * np.log2(size)) @ (count / count.sum()), alphas


def _pool(args):
    """As power._clip_pool for the reviewers whose q varies: counts[start, β, q, draw, seed, 3]."""
    unit, u, length, tables = args
    counts = np.zeros((P.N_STARTS, len(BETAS), len(P.QS), P.N_DRAWS, 2, 3))
    sizes = np.zeros((P.N_STARTS, 2))
    for s, clip in enumerate(clips(unit, u, length)):
        sizes[s] = [len(clip.tracks[t]) for t in P.SEEDS]
        for i, seed in enumerate(P.SEEDS):
            prep = prepare(clip.tracks[seed], clip.gt)
            fast = FastIdentity(clip, prep.gt, prep.seed)
            size = np.log2(np.maximum(episode_boxes(prep), 1))
            for b, beta in enumerate(BETAS):
                for c, q in enumerate(P.QS):
                    for d in range(P.N_DRAWS):
                        r = np.random.default_rng([11, u, length, s, i, len(P.QS) + c, d])
                        q_d = r.beta(q * NU[c], (1 - q) * NU[c])
                        if beta:
                            q_d = expit(np.interp(q_d, *tables[i][b]) + beta * size)
                        # simulate() compares one uniform draw per episode with q, so q may be an array here
                        out, _, origin = simulate(prep, SimpleNamespace(r=0.75, p_fp=0.1, q=q_d, a=1.0), r,
                                                  with_origin=True)
                        res = fast.idtp(out[:, 1].astype(int), origin)
                        counts[s, b, c, d, i] = res[seed], res[P.SEEDS[1 - i]], len(out)
    return counts, sizes


def _case(args):
    counts, sizes, k, c, length = args
    return P.power_case(counts[:, :, None], sizes, k, 0, (length, k, len(P.QS) + c))


def hours(work, k, level):
    """Hours per annotator: K clips, half of them with each seed."""
    return k / 3600 * float(np.mean([sum(w[a] * s for a, s in SECONDS[level].items()) for w in work.values()]))


def choose(rows):
    ok = {}
    for r in rows:
        if r['q'] == 0.75 and r['beta'] > 0:
            ok.setdefault((r['L'], r['K']), []).append(r)
    good = [v[0] for v in ok.values() if all(r['power'] >= 0.8 for r in v)]
    if any((r['L'], r['K']) == (20, 20) for r in good):
        return dict(L=20, K=20)
    good = [r for r in good if r['hours_high'] <= 40]
    return {x: min(good, key=lambda r: r['boxes_total'])[x] for x in ('L', 'K')} if good else None


def power(a, ex):
    old = json.loads(Path('results/power_seed_swap.json').read_text(encoding='utf-8'))
    was = {(r['L'], r['K'], r['q']): r for r in old['cases'] if r['q_varies']}
    units = load_units(a.tracks, 'dancetrack', P.SEEDS)
    rows = []
    for length in P.LENGTHS:
        eps = list(ex.map(_episodes, [(x, u, length) for u, x in enumerate(units)]))
        tables = [[alpha_table(np.concatenate([e[i] for e in eps]), b) for b in BETAS] for i in (0, 1)]
        pool = list(ex.map(_pool, [(x, u, length, tables) for u, x in enumerate(units)]))
        counts, sizes = (np.stack(x) for x in zip(*pool))              # counts[seq, start, β, q, draw, seed, 3]
        keys = [(b, c, k) for b in range(len(BETAS)) for c in range(len(P.QS)) for k in P.KS]
        work = old['work_per_clip'][str(length)]
        for (b, c, k), res in zip(keys, ex.map(_case, [(counts[:, :, b, c], sizes, k, c, length) for b, c, k in keys])):
            ref = was[length, k, P.QS[c]]
            if BETAS[b] == 0 and any(res[x] != ref[x] for x in res):
                raise RuntimeError(f'β = 0 does not reproduce A10 item 3 at L={length}, K={k}, q={P.QS[c]}')
            rows.append(dict(L=length, K=k, q=P.QS[c], beta=BETAS[b], **res, boxes_total=ref['boxes_total'],
                             **{f'hours_{x}': hours(work, k, x) for x in SECONDS}))
        print(f'L={length}s done', flush=True)
    return dict(delta=AN.DELTA, seconds=SECONDS, chosen=choose(rows), cases=rows)


# ── item 2 ───────────────────────────────────────────────────────────────

def _null(args):
    unit, a, u = args
    prep = prepare(unit.tracks[SEEDS[a]], unit.gt)
    fast = FastIdentity(unit, prep.gt, None)
    out = dict(idtp=np.zeros((len(SLICE), N_SEEDS, len(SYSTEMS)), int), ngt=np.zeros((len(SLICE), N_SEEDS), int),
               req=np.zeros((len(SLICE), N_SEEDS, 3), int), skip=np.zeros((len(SLICE), N_SEEDS, 3), int),
               sim=np.zeros((len(SLICE), N_SEEDS), int))
    for j, c in enumerate(NO_FP):
        for k in range(N_SEEDS):
            gt_s, st = simulate(prep, Reviewer(**CELLS[c]), _rng(k, a, u))
            out['sim'][j, k] = len(gt_s)
            out['idtp'][j, k], out['ngt'][j, k], out['req'][j, k], out['skip'][j, k] = _null_scores(
                prep, unit, fast, st, SYSTEMS, _rng(k, a, u, 1))
    return out


def h2(a, ex):
    result = {}
    for dataset in ('mot17', 'dancetrack', 'fasttrack'):
        units = load_units(a.tracks, dataset, SYSTEMS)
        old = np.load(a.stored / dataset / 'arrays.npz')
        with_gt = np.flatnonzero(old['ngt_true'] > 0)
        jobs = sorted([(s, u) for s in range(len(SEEDS)) for u in with_gt], key=lambda j: -len(units[j[1]].gt))
        done = dict(zip(jobs, ex.map(_null, [(units[u], s, u) for s, u in jobs])))
        stack = lambda key: np.stack([np.stack([done[s, u][key] for u in with_gt], -1) for s in range(len(SEEDS))])
        if not np.array_equal(stack('sim'), old['ngt'][:, NO_FP][..., with_gt]):
            raise RuntimeError(f'{dataset}: the draws do not match the stored p_fp = 0 cells')
        res = {k: old[k][..., with_gt] for k in ('idtp', 'ngt', 'idtp_true', 'ngt_true', 'ntr')}
        res.update({f'null_{k}': stack(k) for k in ('idtp', 'ngt', 'req', 'skip')})
        group = np.unique(old['seq_of_unit'][with_gt], return_inverse=True)[1].reshape(-1)
        result[dataset] = AN.h2(res, AN.Pooled(res, group), NO_FP_A0, NO_FP, [CELLS[c] for c in NO_FP],
                                SLICE.index(REF), SEEDS)
        print(dataset, 'done', flush=True)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['power', 'h2'])
    ap.add_argument('--tracks', type=Path, default=Path('data/processed/tracks'))
    ap.add_argument('--stored', type=Path, default=Path('data/processed/seed_bias'))
    ap.add_argument('--workers', type=int, default=5)
    a = ap.parse_args(argv)
    git = git_state()
    with ProcessPoolExecutor(a.workers) as ex:
        out = dict(git=git, **(power if a.what == 'power' else h2)(a, ex))
    Path(f'results/a11_{a.what}.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
