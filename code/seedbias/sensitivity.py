"""
code/seedbias/sensitivity.py
────────────────────────────
Sensitivity analyses of PROTOCOL.md A10 on existing tracks and results:
item 6, H2 against a null model that also reproduces false positives carrying
a real track's label; item 7, H1 with a reviewer whose fix probability depends
on episode length, or who sometimes assigns a wrong label when fixing.

    python -m code.seedbias.sensitivity --out results/sensitivity_a10.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from code.annotation_sim.simulate import Reviewer, prepare, simulate
from code.seedbias import analysis as AN
from code.seedbias.experiment import (CELLS, N_SEEDS, OTHER, REF, SHARED, SLICE, THETA_REF, TRACKERS, FastIdentity,
                                      _rng, load_units)
from code.seedbias.null_model import null_gt
from code.utils.files import git_state

SYSTEMS = [f'{d}/{t}' for d in (SHARED, OTHER) for t in TRACKERS]
SEEDS = SYSTEMS[:4]
CASES = [(0, 0), (0.5, 0), (1, 0), (0, 0.05), (0, 0.1)]            # (β, e)
TIME_TRIES, SPACE_TRIES, HORIZON = 100, 1000, 30


# ── item 6 ───────────────────────────────────────────────────────────────

def kept_fp_runs(prep, out, origin):
    """[(length, carries the label of a matched or added box)] per kept FP run of one GT_S draw."""
    run_of = np.full(len(prep.seed), -1)
    for i, run in enumerate(prep.fp_runs):
        run_of[run] = i
    fp = np.zeros(len(out), dtype=bool)
    seed_geo = origin[:, 0] == 0
    fp[seed_geo] = prep.m[origin[seed_geo, 1]] < 0
    real = np.unique(out[~fp, 1])
    runs = run_of[origin[fp, 1]]
    ids, first, n = np.unique(runs, return_index=True, return_counts=True)
    return list(zip(n.tolist(), np.isin(out[fp, 1][first], real).tolist()))


class FpPlacer:
    """Places FP runs as moved copies of GT segments that coincide with no GT_true box."""

    def __init__(self, gt, n_frames):
        self.gt, self.n_frames = gt, n_frames
        self.order = np.lexsort((gt[:, 0], gt[:, 1]))
        self.track = gt[self.order, 1]
        cnt = np.bincount(gt[:, 0].astype(int), minlength=n_frames + 1)
        self.by_frame = np.full((n_frames + 1, cnt.max(), 4), np.nan)
        o = np.argsort(gt[:, 0], kind='stable')
        f = gt[o, 0].astype(int)
        self.by_frame[f, np.arange(len(o)) - np.concatenate([[0], np.cumsum(cnt)])[f]] = gt[o, 2:6]
        self.lo, self.hi = gt[:, 2:4].min(0), gt[:, 4:6].max(0)

    def hits_gt(self, rows):
        g = self.by_frame[rows[:, 0].astype(int)]
        b = rows[:, None, 2:6]
        wh = np.minimum(b[..., 2:], g[..., 2:]) - np.maximum(b[..., :2], g[..., :2])
        inter = np.clip(wh, 0, None).prod(-1)
        area = lambda x: (x[..., 2:] - x[..., :2]).prod(-1)
        with np.errstate(invalid='ignore'):
            return bool((inter >= 0.5 * (area(b) + area(g) - inter)).any())

    def place(self, n, rng):
        starts = np.flatnonzero(self.track[:len(self.track) - n + 1] == self.track[n - 1:])
        if not len(starts):
            return None
        for i in range(TIME_TRIES + SPACE_TRIES):
            s = starts[rng.integers(len(starts))]
            rows = self.gt[self.order[s:s + n]].copy()
            lo, hi = int(1 - rows[0, 0]), int(self.n_frames - rows[-1, 0])
            if i < TIME_TRIES:
                if hi - lo < 1:
                    continue
                d = int(rng.integers(lo, hi))
                d += d >= 0                                          # uniform over [lo, hi] without 0
            else:
                d = int(rng.integers(lo, hi + 1))
                off = rng.uniform(self.lo - rows[:, 2:4].min(0), self.hi - rows[:, 4:6].max(0))
                rows[:, 2:4] += off
                rows[:, 4:6] += off
            rows[:, 0] += d
            if not self.hits_gt(rows):
                return rows
        return None


def corrected_null(prep, n_frames, st, fp_runs, placer, rng):
    """null_gt() for missed and identity errors, then FP runs with the label type they have in GT_S.
    Returns labels per GT row, extra FP rows, requested/skipped boxes [fn, id, fp, fp on a real track]."""
    pairs = list(st['unfixed_pairs']) + [[n, 0] for n in st['fn_fresh_lengths']]
    labels, _, counts = null_gt(prep.gt, n_frames, st['missed_lengths'], pairs, [], rng)
    req = [counts['fn']['requested'], counts['id']['requested'], 0, 0]
    skip = [counts['fn']['skipped'], counts['id']['skipped'], 0, 0]
    occupied = {}
    for lab, f in zip(labels.tolist(), prep.gt[:, 0].tolist()):
        if lab >= 0:
            occupied.setdefault(lab, set()).add(f)
    real = sorted(occupied)
    fresh = (max(real) if real else 0) + len(prep.gt) + 1
    extra = []
    for n, on_track in sorted(fp_runs, reverse=True):
        req[2] += n
        req[3] += n * on_track
        rows = placer.place(n, rng)
        if rows is None:
            skip[2] += n
            skip[3] += n * on_track
            continue
        frames = set(rows[:, 0].tolist())
        free = [lab for lab in real if occupied[lab].isdisjoint(frames)] if on_track else []
        if free:
            lab = free[rng.integers(len(free))]
            occupied[lab] |= frames
        else:
            lab, fresh = fresh, fresh + 1
            skip[3] += n * on_track                                  # placed, but not on a real track
        rows[:, 1] = lab
        extra.append(rows)
    return labels, (np.concatenate(extra) if extra else np.empty((0, 6))), req, skip


# ── item 7 ───────────────────────────────────────────────────────────────

def episode_boxes(prep):
    return np.bincount(prep.tp_episode[prep.tp_episode >= 0], minlength=prep.n_episodes)


def solve_alpha(n, beta):
    """α with mean over episodes of expit(α + β log2 n) = 0.5."""
    if beta == 0 or not len(n):
        return 0.0
    return brentq(lambda a: expit(a + beta * np.log2(n)).mean() - 0.5, -60, 60)


def reviewed(prep, q, e, key):
    """prep whose gt_label already holds the reviewer's identity decisions, so that simulating it with
    q = 1 applies them. Uses the same episode draws as simulate() for the same key."""
    fixed = _rng(*key).random(prep.n_episodes) < q
    tp, ep = prep.tp, prep.tp_episode
    g_rows = prep.m[tp]
    gt_label = prep.gt_label.copy()
    unfixed = (ep >= 0) & ~np.append(fixed, True)[ep]
    gt_label[g_rows[unfixed]] = prep.seed_label[tp[unfixed]]
    if e == 0:
        return dataclasses.replace(prep, gt_label=gt_label)
    wrong = fixed & (_rng(*key, 2).random(prep.n_episodes) < e)
    fresh = prep.fresh_base
    gt, seed = prep.gt, prep.seed
    occupied = {}
    bad = (ep >= 0) & np.append(wrong, False)[ep]
    for row in g_rows[~bad]:
        occupied.setdefault(int(gt_label[row]), set()).add(gt[row, 0])
    rows_of = {g: np.flatnonzero(gt[:, 1] == g) for g in np.unique(gt[:, 1])} if bad.any() else {}
    centre = (gt[:, 2:4] + gt[:, 4:6]) / 2
    pairs = {}
    for t in np.flatnonzero(bad):
        pairs.setdefault((int(ep[t]), seed[tp[t], 1], gt[g_rows[t], 1]), []).append(g_rows[t])
    for (_, sid, gid), rows in sorted(pairs.items()):
        rows = np.array(rows)
        frames = set(gt[rows, 0].tolist())
        first = rows[np.argmin(gt[rows, 0])]
        own = {int(prep.gt_label[first]), int(prep.seed_label[np.flatnonzero(seed[:, 1] == sid)[0]])}
        best = None
        for g, other in rows_of.items():
            lab = int(prep.gt_label[other[0]])
            if g == gid or lab in own or not occupied.get(lab, set()).isdisjoint(frames):
                continue
            gap = np.abs(gt[other, 0] - gt[first, 0])
            near = other[np.argmin(gap)]
            if gap.min() <= HORIZON:
                dist = float(np.hypot(*(centre[near] - centre[first])))
                best = min(best, (dist, lab)) if best else (dist, lab)
        if best:
            lab = best[1]
        else:
            lab, fresh = fresh, fresh + 1
        gt_label[rows] = lab
        occupied.setdefault(lab, set()).update(frames)
    return dataclasses.replace(prep, gt_label=gt_label, fresh_base=fresh)


# ── runs ─────────────────────────────────────────────────────────────────

def _sizes(args):
    unit, a = args
    return episode_boxes(prepare(unit.tracks[SEEDS[a]], unit.gt))


def _unit(args):
    unit, a, u, alphas = args
    prep = prepare(unit.tracks[SEEDS[a]], unit.gt)
    null = dict(idtp=np.zeros((len(SLICE), N_SEEDS, len(SYSTEMS)), int), ngt=np.zeros((len(SLICE), N_SEEDS), int),
                req=np.zeros((len(SLICE), N_SEEDS, 4), int), skip=np.zeros((len(SLICE), N_SEEDS, 4), int))
    if len(prep.gt):
        fast_gt, placer = FastIdentity(unit, prep.gt, None), FpPlacer(prep.gt, unit.n_frames)
        for j, c in enumerate(SLICE):
            for k in range(N_SEEDS):
                out, st, origin = simulate(prep, Reviewer(**CELLS[c]), _rng(k, a, u), with_origin=True)
                labels, extra, req, skip = corrected_null(prep, unit.n_frames, st, kept_fp_runs(prep, out, origin),
                                                          placer, _rng(k, a, u, 1))
                keep = labels >= 0
                res = fast_gt.idtp(labels[keep], np.column_stack([np.ones(keep.sum(), int), np.flatnonzero(keep)]), extra)
                null['idtp'][j, k] = [res[s] for s in SYSTEMS]
                null['ngt'][j, k], null['req'][j, k], null['skip'][j, k] = keep.sum() + len(extra), req, skip
    small = dataclasses.replace(unit, tracks={s: unit.tracks[s] for s in SEEDS})
    fast = FastIdentity(small, prep.gt, prep.seed)
    n = np.maximum(episode_boxes(prep), 1)
    rev = dict(idtp=np.zeros((len(CASES), N_SEEDS, len(SEEDS)), int), ngt=np.zeros((len(CASES), N_SEEDS), int))
    for c, (beta, e) in enumerate(CASES):
        q = expit(alphas[beta] + beta * np.log2(n))
        for k in range(N_SEEDS):
            out, _, origin = simulate(reviewed(prep, q, e, (k, a, u)), Reviewer(**{**THETA_REF, 'q': 1}),
                                      _rng(k, a, u), with_origin=True)
            res = fast.idtp(out[:, 1].astype(int), origin)
            rev['idtp'][c, k], rev['ngt'][c, k] = [res[s] for s in SEEDS], len(out)
    return null, rev


def run(dataset, tracks, stored, ex):
    units = load_units(tracks, dataset, SYSTEMS)
    old = np.load(stored / dataset / 'arrays.npz')
    n_a, n_u = len(SEEDS), len(units)
    jobs = [(a, u) for a in range(n_a) for u in range(n_u)]
    sizes = dict(zip(jobs, ex.map(_sizes, [(units[u], a) for a, u in jobs])))
    alphas = [{b: solve_alpha(np.concatenate([sizes[a, u] for u in range(n_u)]), b) for b in {c[0] for c in CASES}}
              for a in range(n_a)]
    jobs.sort(key=lambda j: -len(units[j[1]].gt))                    # largest first: even load at the end
    done = dict(zip(jobs, ex.map(_unit, [(units[u], a, u, alphas[a]) for a, u in jobs])))
    stack = lambda i, key: np.stack([np.stack([done[a, u][i][key] for u in range(n_u)], -1) for a in range(n_a)])

    rev = dict(idtp=stack(1, 'idtp'), ngt=stack(1, 'ngt'), idtp_true=old['idtp_true'][:4], ngt_true=old['ngt_true'],
               ntr=old['ntr'][:4])
    if not (np.array_equal(rev['idtp'][:, 0], old['idtp'][:, REF][:, :, :4])
            and np.array_equal(rev['ngt'][:, 0], old['ngt'][:, REF])):
        raise RuntimeError(f'{dataset}: β = 0, e = 0 does not reproduce the stored H1 counts (A10 item 7)')
    seq = old['seq_of_unit']
    h1 = AN.h1(rev, AN.Pooled(rev, seq), range(4), range(4), [], [dict(beta=b, e=e) for b, e in CASES])

    with_gt = np.flatnonzero(old['ngt_true'] > 0)
    req, skip = stack(0, 'req'), stack(0, 'skip')
    res = {k: old[k][..., with_gt] for k in ('idtp', 'ngt', 'idtp_true', 'ngt_true', 'ntr')}
    res.update(null_idtp=stack(0, 'idtp')[..., with_gt], null_ngt=stack(0, 'ngt')[..., with_gt],
               null_req=req[:, :, :, :3][..., with_gt], null_skip=skip[:, :, :, :3][..., with_gt])
    a0 = [CELLS.index({**CELLS[c], 'a': 0}) for c in SLICE]
    h2 = AN.h2(res, AN.Pooled(res, np.unique(seq[with_gt], return_inverse=True)[1].reshape(-1)), a0, SLICE,
               [CELLS[c] for c in SLICE], SLICE.index(REF), SEEDS)
    for j, row in enumerate(h2):
        r, s = (x[:, j][..., with_gt].sum((0, 1, 3)) for x in (req, skip))
        row['requested_boxes'], row['unplaced_boxes'] = r.tolist(), s.tolist()      # fn, id, fp, fp on a real track
    return dict(h1_reviewer=[{k: r[k] for k in ('cell', 'sa_same_detector')} for r in h1], h2_corrected_null=h2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracks', type=Path, default=Path('data/processed/tracks'))
    ap.add_argument('--stored', type=Path, default=Path('data/processed/seed_bias'))
    ap.add_argument('--out', type=Path, default=Path('results/sensitivity_a10.json'))
    ap.add_argument('--datasets', nargs='+', default=['mot17', 'dancetrack', 'fasttrack'])
    ap.add_argument('--workers', type=int, default=11)
    args = ap.parse_args(argv)
    out = dict(git=git_state(), cases=CASES)
    with ProcessPoolExecutor(args.workers) as ex:
        for d in args.datasets:
            out[d] = run(d, args.tracks, args.stored, ex)
            args.out.write_text(json.dumps(out, indent=1), encoding='utf-8')
            print(d, 'done', flush=True)


if __name__ == '__main__':
    main()
