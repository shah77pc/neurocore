"""Checks that each rule does what the corrected spec says. Run: python -m pytest -q test_core.py"""
import numpy as np
from core import Cortex, present
from dendrites import BranchNeuron


def _net(**kw):
    return Cortex(n_in=2, n_exc=1, n_out=1, T=40, seed=0, **kw)


def _present(c, raster, learn_e=True, use_out=False, elig=None):
    p = c.p
    elig = np.zeros((1, 1)) if elig is None else elig
    return present(raster, c.We, c.theta, c.Wo, c.theta_o, elig, learn_e, use_out, 0.0,
                   p["beta_e"], p["th_e"], p["ref_e"], p["theta_plus"], p["w_ei"], p["th_i"],
                   p["w_ie"], p["v_floor"], p["tau_pre"], p["tau_post"], p["nu_pre"], p["nu_post"],
                   p["w_max"], p["beta_o"], p["th_o"], p["w_oo"], p["a_plus_o"], p["a_minus_o"],
                   p["theta_plus_o"])


def test_stdp_pre_before_post_potentiates():
    # input 0 drives the neuron hard; input 1 spikes 3 ms BEFORE the post spike -> potentiate
    c = _net(th_e=1.0, theta_plus=0.0)
    c.We[:] = np.array([[1.05], [0.1]])   # just over threshold: one clean spike, no burst
    r = np.zeros((40, 2), np.uint8)
    r[10, 1] = 1
    r[13, 0] = 1
    w0 = c.We[1, 0]
    cnt, _ = _present(c, r)
    assert cnt[0] == 1 and c.We[1, 0] > w0


def test_stdp_post_before_pre_depresses():
    c = _net(th_e=1.0, theta_plus=0.0, nu_pre=1e-2)
    c.We[:] = np.array([[1.05], [0.1]])   # just over threshold: one clean spike, no burst
    r = np.zeros((40, 2), np.uint8)
    r[10, 0] = 1                # post fires at 10
    r[13, 1] = 1                # input 1 arrives 3 ms later -> depress
    w0 = c.We[1, 0]
    _present(c, r)
    assert c.We[1, 0] < w0


def test_homeostasis_raises_threshold_of_active_neuron():
    c = _net(th_e=1.0)
    c.We[:] = 5.0
    r = np.ones((40, 2), np.uint8)
    cnt, _ = _present(c, r)
    assert cnt[0] > 0 and np.isclose(c.theta[0], cnt[0] * c.p["theta_plus"])


def test_lateral_inhibition_sparsifies():
    rng = np.random.default_rng(1)
    r = (rng.random((150, 784)) < 0.05).astype(np.uint8)
    active = []
    for w_ie in (0.0, 40.0):
        c = Cortex(n_exc=50, seed=0, w_ie=w_ie)
        cnt, _ = _present(c, r, learn_e=False)
        active.append((cnt > 0).sum())
    assert active[1] < active[0]


def test_synaptic_scaling_keeps_column_sums():
    c = Cortex(n_exc=20, seed=0)
    img = np.random.default_rng(0).integers(0, 256, (28, 28))
    for _ in range(5):
        c.learn_features(img)
    assert np.allclose(c.We.sum(0), c.p["col_sum"], rtol=1e-3)


def test_reward_learning_changes_only_with_rpe():
    # identical stimulus + choice; only the reward prediction error differs
    img = np.random.default_rng(0).integers(0, 256, (28, 28))
    deltas = []
    for rbar in (1.0, 0.0):            # reward fully expected (DA=0) vs surprising (DA=+1)
        c = Cortex(n_exc=30, seed=0)
        c._choose = lambda oc: 0       # force the correct action -> r = 1
        c.rbar, c.p["rbar_tau"] = rbar, 1e12
        w0 = c.Wo.copy()
        _, r, da = c.learn_reward(img, 0)
        deltas.append((da, np.abs(c.Wo - w0).sum()))
    assert deltas[0] == (0.0, 0.0)
    assert deltas[1][0] == 1.0 and deltas[1][1] > 0


def test_dendritic_clustering_beats_point_neuron():
    # synapses 0,1 on branch 0; 2,3 on branch 1
    n = BranchNeuron(branch_of=[0, 0, 1, 1], W=[1, 1, 1, 1], th_branch=1.5, slope=0.1)
    clustered = n.soma([1, 1, 0, 0])
    split = n.soma([1, 0, 1, 0])
    assert clustered > 0.9 and split < 0.1   # a point neuron sees sum=2 in both cases
