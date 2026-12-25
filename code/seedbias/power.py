"""
code/seedbias/power.py
──────────────────────
Sample size of the human seed-swap study (PROTOCOL.md A10 item 3): power of
"BCa lower bound of S > δ" and the review work per clip, on existing tracks.

    python -m code.seedbias.power --out results/power_seed_swap.json

S(A, B) = ½{[M(A;G_A) − M(B;G_A)] + [M(B;G_B) − M(A;G_B)]}, M = IDF1 pooled over
clips. A pool of random clips × reviewer draws is simulated once per case and
the repetitions sample from it.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from code.annotation_sim.simulate import Reviewer, prepare, simulate
from code.seedbias.analysis import DELTA, _bca, idf1
from code.seedbias.experiment import FastIdentity, Unit, load_units
from code.utils.files import git_state

SEEDS = ('yolo11x/bytetrack', 'yolo11x/botsort')
LENGTHS, KS, QS = (10, 20, 30), (8, 12, 16, 20, 25), (0.5, 0.75, 0.9)
Q_SD = 0.15
N_STARTS, N_DRAWS, N_REPS, N_BOOT = 20, 10, 500, 2000
FPS = 20


def crop(x, f0, n):
    x = x[(x[:, 0] >= f0) & (x[:, 0] < f0 + n)].copy()
    x[:, 0] -= f0 - 1
    return x


def _clip_pool(args):
    """One sequence, one length → counts[start, q case, draw, seed, (idtp_own, idtp_other, ngt)],
    sizes[start, seed] (tracker boxes), work[start, seed, 5]."""
    unit, u, length = args
    n = min(length * FPS, unit.n_frames)
    rng = np.random.default_rng([10, u, length])
    counts = np.zeros((N_STARTS, 2 * len(QS), N_DRAWS, 2, 3))
    sizes, work = np.zeros((N_STARTS, 2)), np.zeros((N_STARTS, 2, 5))
    for s in range(N_STARTS):
        f0 = int(rng.integers(1, unit.n_frames - n + 2))
        clip = Unit(unit.seq, unit.cls, n, crop(unit.gt, f0, n), {t: crop(unit.tracks[t], f0, n) for t in SEEDS})
        sizes[s] = [len(clip.tracks[t]) for t in SEEDS]
        for i, seed in enumerate(SEEDS):
            prep = prepare(clip.tracks[seed], clip.gt)
            fast = FastIdentity(clip, prep.gt, prep.seed)
            work[s, i] = [len(prep.seed), len(prep.fn_runs), len(prep.fp_runs), prep.n_episodes,
                          len(np.unique(prep.gt[:, 1]))]
            for c in range(2 * len(QS)):
                q = QS[c % len(QS)]
                for d in range(N_DRAWS):
                    r = np.random.default_rng([11, u, length, s, i, c, d])
                    if c >= len(QS):
                        nu = q * (1 - q) / Q_SD ** 2 - 1
                        q_d = r.beta(q * nu, (1 - q) * nu)
                    else:
                        q_d = q
                    out, _, origin = simulate(prep, Reviewer(0.75, 0.1, q_d, 1.0), r, with_origin=True)
                    res = fast.idtp(out[:, 1].astype(int), origin)
                    counts[s, c, d, i] = res[seed], res[SEEDS[1 - i]], len(out)
    return counts, sizes, work


def contrast(cnt, siz, w):
    """cnt[K, 2, 3], siz[K, 2], w[K, W] → S[W]."""
    p = np.einsum('kij,kw->ijw', cnt, w)
    n = siz.T @ w
    own = [idf1(p[i, 0], p[i, 2], n[i]) for i in (0, 1)]
    other = [idf1(p[i, 1], p[i, 2], n[1 - i]) for i in (0, 1)]
    return 0.5 * ((own[0] - other[0]) + (own[1] - other[1]))


def weights(k, n_boot, rng):
    """Columns: point, bootstrap within the two assignment groups, leave-one-clip-out."""
    h = k // 2
    boot = np.vstack([rng.multinomial(m, np.full(m, 1 / m), n_boot).T for m in (h, k - h)])
    return np.hstack([np.ones((k, 1)), boot, 1 - np.eye(k)])


def power_case(counts, sizes, k, c, key):
    """counts[seq, start, case, draw, seed, 3]; one repetition = k sequences, one start each, one draw per seed."""
    rng = np.random.default_rng([12, *key])
    s, lo, hi = np.zeros(N_REPS), np.zeros(N_REPS), np.zeros(N_REPS)
    for rep in range(N_REPS):
        seqs = rng.permutation(len(counts))[:k]
        st = rng.integers(N_STARTS, size=k)
        dr = rng.integers(N_DRAWS, size=(k, 2))
        cnt = np.stack([counts[seqs, st, c, dr[:, i], i] for i in (0, 1)], 1)
        v = contrast(cnt, sizes[seqs, st], weights(k, N_BOOT, rng))
        s[rep] = v[0]
        lo[rep], hi[rep] = _bca(v[0], v[1:1 + N_BOOT], v[1 + N_BOOT:])
    return dict(power=float((lo > DELTA).mean()), below=float((hi < DELTA).mean()), S_mean=float(s.mean()),
                S_sd=float(s.std()), ci_width=float((hi - lo).mean()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracks', default='data/processed/tracks')
    ap.add_argument('--out', default='results/power_seed_swap.json')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args(argv)
    units = load_units(Path(a.tracks), 'dancetrack', SEEDS)
    rows, work = [], {}
    with ProcessPoolExecutor(a.workers) as ex:
        for length in LENGTHS:
            pool = list(ex.map(_clip_pool, [(unit, u, length) for u, unit in enumerate(units)]))
            counts, sizes, w = (np.stack(x) for x in zip(*pool))
            names = ('boxes', 'missed_runs', 'fp_runs', 'episodes', 'gt_ids')
            work[length] = {t: dict(zip(names, w[:, :, i].mean((0, 1)).round(1).tolist()))
                            for i, t in enumerate(SEEDS)}
            for k in KS:
                for c in range(2 * len(QS)):
                    rows.append(dict(L=length, K=k, q=QS[c % len(QS)], q_varies=c >= len(QS),
                                     **power_case(counts, sizes, k, c, (length, k, c))))
            print(f'L={length}s done', flush=True)
    for r in rows:
        r['boxes_total'] = r['K'] * sum(work[r['L']][t]['boxes'] for t in SEEDS)
    ok = [r for r in rows if r['q_varies'] and r['q'] == 0.75 and r['power'] >= 0.8]
    best = min(ok, key=lambda r: r['boxes_total']) if ok else None
    Path(a.out).write_text(json.dumps(dict(git=git_state(), seeds=SEEDS, delta=DELTA, chosen=best, work_per_clip=work,
                                           cases=rows), indent=1), encoding='utf-8')
    print('chosen:', best)


if __name__ == '__main__':
    main()
