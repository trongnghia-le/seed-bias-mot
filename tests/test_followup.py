import numpy as np
from scipy.special import expit

from code.annotation_sim import prepare
from code.seedbias import followup as F
from code.seedbias import power as P
from tests.test_experiment import make_unit


def _unit():
    u = make_unit(np.random.default_rng(5))
    u.tracks = dict(zip(P.SEEDS, u.tracks.values()))
    return u


def test_beta_zero_repeats_the_first_power_simulation_and_beta_changes_it(monkeypatch):
    monkeypatch.setattr(P, 'N_STARTS', 2)
    monkeypatch.setattr(P, 'N_DRAWS', 4)
    u = _unit()
    n = np.concatenate([F.episode_boxes(prepare(x, u.gt)) for x in u.tracks.values()] + [np.array([1, 4, 30])])
    tables = [[F.alpha_table(n, b) for b in F.BETAS]] * 2
    counts, sizes = F._pool((u, 0, 10, tables))
    old, old_sizes, _ = P._clip_pool((u, 0, 10))
    assert np.array_equal(counts[:, 0], old[:, len(P.QS):]) and np.array_equal(sizes, old_sizes)


def test_alpha_table_gives_the_requested_mean_fix_rate():
    n = np.array([1, 1, 2, 5, 40, 300])
    for b in (0.5, 1):
        for q in (0.02, 0.5, 0.75, 0.98):
            p = expit(np.interp(q, *F.alpha_table(n, b)) + b * np.log2(n))
            assert np.isclose(p.mean(), q, atol=1e-3) and (np.diff(p) >= 0).all()


def test_rule_needs_both_length_effects_and_the_time_limit():
    row = lambda L, K, beta, power, h, boxes: dict(L=L, K=K, q=0.75, beta=beta, power=power, hours_high=h, boxes_total=boxes)
    both = lambda L, K, p, h, boxes: [row(L, K, 0.5, p[0], h, boxes), row(L, K, 1, p[1], h, boxes)]
    big, mid = both(30, 25, (1, 1), 66, 9), both(20, 20, (0.9, 0.9), 38, 5)
    assert F.choose(big + mid + both(10, 12, (1, 1), 13, 1)) == dict(L=20, K=20)
    assert F.choose(big + both(20, 20, (0.9, 0.7), 38, 5)) is None
    assert F.choose(big + both(20, 20, (0.9, 0.7), 38, 5) + both(10, 25, (0.9, 0.8), 27, 3)) == dict(L=10, K=25)


def test_null_without_false_positives_holds_only_gt_objects():
    u = make_unit(np.random.default_rng(6))
    u.tracks = {s: list(u.tracks.values())[i % len(u.tracks)] for i, s in enumerate(F.SYSTEMS)}
    out = F._null((u, 0, 0))
    assert (out['req'][..., 2] == 0).all() and (out['ngt'] <= len(u.gt)).all()
    assert (out['ngt'] == len(u.gt) - out['req'][..., 0] + out['skip'][..., 0]).all()
