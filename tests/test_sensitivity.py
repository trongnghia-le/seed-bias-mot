import numpy as np

from code.annotation_sim import Reviewer, prepare, simulate
from code.annotation_sim.simulate import iou_matrix
from code.seedbias import sensitivity as S
from tests.test_experiment import T, make_unit


def test_reviewed_with_constant_q_equals_simulate():
    rng = np.random.default_rng(1)
    for k in range(20):
        u = make_unit(rng)
        prep = prepare(u.tracks['c'], u.gt)
        a, _ = simulate(prep, Reviewer(0.75, 0.3, 0.5), S._rng(k, 0, 0))
        b, _ = simulate(S.reviewed(prep, np.full(prep.n_episodes, 0.5), 0, (k, 0, 0)), Reviewer(0.75, 0.3, 1),
                        S._rng(k, 0, 0))
        assert np.array_equal(a, b)


def test_wrong_fixes_never_give_the_right_or_the_seed_label():
    rng = np.random.default_rng(2)
    changed = 0
    for k in range(40):
        u = make_unit(rng)
        prep = prepare(u.tracks['c'], u.gt)
        new = S.reviewed(prep, np.ones(prep.n_episodes), 1.0, (k, 0, 0))
        err = np.flatnonzero(prep.tp_episode >= 0)
        rows = prep.m[prep.tp[err]]
        assert (new.gt_label[rows] != prep.gt_label[rows]).all()
        assert (new.gt_label[rows] != prep.seed_label[prep.tp[err]]).all()
        simulate(new, Reviewer(0.75, 0.3, 1), S._rng(k, 0, 0))              # raises on duplicate (frame, id)
        changed += len(err)
    assert changed > 0


def test_alpha_keeps_the_mean_fix_rate():
    n = np.array([1, 1, 2, 5, 40, 300])
    for beta in (0.5, 1):
        q = S.expit(S.solve_alpha(n, beta) + beta * np.log2(n))
        assert np.isclose(q.mean(), 0.5) and (np.diff(q) >= 0).all()


def test_corrected_null_counts_labels_and_overlap():
    rng = np.random.default_rng(4)
    on_track = 0
    for k in range(30):
        u = make_unit(rng)
        seed = np.concatenate([u.tracks['a'], [[f, 2, 700, 700, 730, 740] for f in range(1, T + 1)
                                               if not (u.tracks['a'][:, :2] == [f, 2]).all(1).any()]])
        prep = prepare(seed, u.gt)
        out, st, origin = simulate(prep, Reviewer(0.5, 0.9, 0.5), S._rng(k), with_origin=True)
        runs = S.kept_fp_runs(prep, out, origin)
        assert sorted(n for n, _ in runs) == sorted(st['kept_fp_lengths'])
        labels, extra, req, skip = S.corrected_null(prep, T, st, runs, S.FpPlacer(prep.gt, T), S._rng(k, 1))
        assert len(extra) == req[2] - skip[2]
        real = set(labels[labels >= 0].tolist())
        assert sum(x in real for x in extra[:, 1].tolist()) == req[3] - skip[3]
        rows = np.concatenate([np.column_stack([prep.gt[labels >= 0, 0], labels[labels >= 0]]), extra[:, :2]])
        assert len(np.unique(rows, axis=0)) == len(rows)
        for r in extra:
            assert (iou_matrix(r[None, 2:6], prep.gt[prep.gt[:, 0] == r[0], 2:6]) < 0.5).all()
        on_track += req[3]
    assert on_track > 0
