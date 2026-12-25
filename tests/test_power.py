import numpy as np

from code.annotation_sim import Reviewer, prepare, simulate
from code.seedbias import power as P
from tests.test_experiment import make_unit


def test_contrast_is_half_the_sum_of_both_self_seed_advantages():
    rng = np.random.default_rng(3)
    cnt, siz = np.zeros((4, 2, 3)), np.zeros((4, 2))
    true = np.zeros((4, 2))
    ngt = np.zeros(4)
    for k in range(4):
        u = make_unit(rng)
        names = ('a', 'b')
        siz[k] = [len(u.tracks[t]) for t in names]
        fast0 = P.FastIdentity(u, prepare(u.tracks['a'], u.gt).gt, None)
        g = prepare(u.tracks['a'], u.gt).gt
        base = fast0.idtp(g[:, 1].astype(int), np.column_stack([np.ones(len(g), int), np.arange(len(g))]))
        true[k], ngt[k] = [base[t] for t in names], len(g)
        for i, t in enumerate(names):
            prep = prepare(u.tracks[t], u.gt)
            out, _, origin = simulate(prep, Reviewer(0.75, 0.1, 0.5, 1.0), rng, with_origin=True)
            res = P.FastIdentity(u, prep.gt, prep.seed).idtp(out[:, 1].astype(int), origin)
            cnt[k, i] = res[t], res[names[1 - i]], len(out)
    m = lambda tp, n, tr: 2 * tp.sum() / (n.sum() + tr.sum())
    gap = m(true[:, 0], ngt, siz[:, 0]) - m(true[:, 1], ngt, siz[:, 1])
    lead = [m(cnt[:, i, 0], cnt[:, i, 2], siz[:, i]) - m(cnt[:, i, 1], cnt[:, i, 2], siz[:, 1 - i]) for i in (0, 1)]
    sa = (lead[0] - gap) + (lead[1] + gap)
    assert np.isclose(P.contrast(cnt, siz, np.ones((4, 1)))[0], sa / 2)


def test_bootstrap_keeps_assignment_groups_and_crop_renumbers_frames():
    w = P.weights(9, 50, np.random.default_rng(0))
    assert w.shape == (9, 1 + 50 + 9)
    assert (w[:4, 1:51].sum(0) == 4).all() and (w[4:, 1:51].sum(0) == 5).all()
    x = np.array([[f, 1, 0, 0, 1, 1] for f in range(1, 11)], float)
    assert P.crop(x, 4, 3)[:, 0].tolist() == [1, 2, 3]
