"""neurocore: a spiking cortex model that learns with local rules only.

Circuit (per stimulus presentation, dt = 1 ms):

    Poisson input (784)  --STDP-->  E layer (LIF, adaptive threshold)
                                       |  1:1 drive          ^
                                       v                     | lateral inhibition
                                    I layer (LIF)  ----------+  (every I hits every E except its partner)
    E layer  --reward-modulated STDP (eligibility x dopamine)-->  output layer (LIF, mutual inhibition)

Corrections to the original spec that this file implements:
  * Dopamine gates plasticity:  dW = eta * DA * eligibility,  DA = reward - expected reward.
    It does NOT scale transmission.
  * Acetylcholine scales input gain (attention / signal-to-noise).
  * Norepinephrine = exploration noise injected into the output layer.
  * Inhibition (explicit I population) + homeostasis (adaptive thresholds, synaptic scaling)
    keep STDP from running away.
"""
import math
import numpy as np
from numba import njit


@njit(cache=True)
def present(raster, We, theta, Wo, theta_o, elig, learn_e, use_out, ne_sigma,
            beta_e, th_e, ref_e, theta_plus, w_ei, th_i, w_ie, v_floor,
            tau_pre, tau_post, nu_pre, nu_post, w_max,
            beta_o, th_o, w_oo, a_plus_o, a_minus_o, theta_plus_o):
    """Simulate one stimulus. raster: (T, n_in) uint8 input spikes.
    Mutates We/theta (if learn_e), elig/theta_o (if use_out). Returns (E counts, output counts)."""
    T, n_in = raster.shape
    N = We.shape[1]
    K = Wo.shape[1]
    d_pre = math.exp(-1.0 / tau_pre)
    d_post = math.exp(-1.0 / tau_post)

    v = np.zeros(N); vi = np.zeros(N); vo = np.zeros(K)
    ref = np.zeros(N, np.int32)
    xpre = np.zeros(n_in); xe = np.zeros(N); xo = np.zeros(K)
    s_i = np.zeros(N); n_i = 0.0          # inhibitory spikes from previous step (1 ms delay)
    s_o = np.zeros(K); n_o = 0.0          # output spikes from previous step
    I = np.zeros(N)
    in_sp = np.empty(n_in, np.int32)
    e_sp = np.empty(N, np.int32)
    o_sp = np.empty(K, np.int32)
    counts = np.zeros(N, np.int32)
    ocounts = np.zeros(K, np.int32)

    for t in range(T):
        # ---- input spikes ----
        ns = 0
        for i in range(n_in):
            xpre[i] *= d_pre
            if raster[t, i]:
                in_sp[ns] = i
                ns += 1

        # ---- excitatory layer: V(t+1) = beta V(t) + W.X(t) - inhibition, reset by subtraction ----
        for j in range(N):
            I[j] = 0.0
        for k in range(ns):
            row = in_sp[k]
            for j in range(N):
                I[j] += We[row, j]
        ne = 0
        for j in range(N):
            xe[j] *= d_post
            if ref[j] > 0:
                ref[j] -= 1
                continue
            v[j] = beta_e * v[j] + I[j] - w_ie * (n_i - s_i[j])
            if v[j] < v_floor:
                v[j] = v_floor
            thr = th_e + theta[j]
            if v[j] >= thr:
                v[j] -= thr
                ref[j] = ref_e
                e_sp[ne] = j
                ne += 1
                counts[j] += 1
                if learn_e:
                    theta[j] += theta_plus          # homeostasis: busy neurons get harder to fire

        # ---- STDP on input->E (soft-bounded, trace based) ----
        if learn_e:
            # pre spike after post spike -> depression  (dW = -A- exp(dt/tau-))
            for k in range(ns):
                row = in_sp[k]
                for j in range(N):
                    if xe[j] > 1e-4:
                        We[row, j] -= nu_pre * xe[j] * We[row, j]
            # post spike after pre spike -> potentiation (dW = A+ exp(-dt/tau+))
            for k in range(ne):
                j = e_sp[k]
                for i in range(n_in):
                    if xpre[i] > 1e-4:
                        We[i, j] += nu_post * xpre[i] * (w_max - We[i, j])
        for k in range(ns):
            xpre[in_sp[k]] = 1.0

        # ---- eligibility: E spike after output spike -> negative ----
        if use_out:
            for k in range(ne):
                j = e_sp[k]
                for kk in range(K):
                    elig[j, kk] -= a_minus_o * xo[kk]
        for k in range(ne):
            xe[e_sp[k]] = 1.0

        # ---- inhibitory layer: each I driven 1:1 by its E partner ----
        n_i = 0.0
        for j in range(N):
            s_i[j] = 0.0
            vi[j] = 0.5 * vi[j]
        for k in range(ne):
            vi[e_sp[k]] += w_ei
        for j in range(N):
            if vi[j] >= th_i:
                vi[j] = 0.0
                s_i[j] = 1.0
                n_i += 1.0

        # ---- output layer (reward-learned readout) ----
        if use_out:
            no = 0
            for kk in range(K):
                xo[kk] *= d_post
                cur = 0.0
                for k in range(ne):
                    cur += Wo[e_sp[k], kk]
                vo[kk] = beta_o * vo[kk] + cur - w_oo * (n_o - s_o[kk]) + ne_sigma * np.random.randn()
                if vo[kk] < v_floor:
                    vo[kk] = v_floor
                thr = th_o + theta_o[kk]
                if vo[kk] >= thr:
                    vo[kk] -= thr
                    o_sp[no] = kk
                    no += 1
                    ocounts[kk] += 1
                    theta_o[kk] += theta_plus_o
            n_o = 0.0
            for kk in range(K):
                s_o[kk] = 0.0
            for k in range(no):
                kk = o_sp[k]
                # E spike before output spike -> positive eligibility
                for j in range(N):
                    if xe[j] > 1e-4:
                        elig[j, kk] += a_plus_o * xe[j]
                xo[kk] = 1.0
                s_o[kk] = 1.0
                n_o += 1.0

    return counts, ocounts


class Cortex:
    def __init__(self, n_in=784, n_exc=400, n_out=10, T=150, seed=0, **kw):
        self.rng = np.random.default_rng(seed)
        np.random.seed(seed)
        self.n_in, self.N, self.K, self.T = n_in, n_exc, n_out, T
        p = dict(
            max_rate=64.0,              # Hz at full pixel
            beta_e=math.exp(-1 / 100.0),
            th_e=20.0, ref_e=5, theta_plus=0.1, tau_theta=1e7,
            w_ei=2.0, th_i=1.0, w_ie=40.0, v_floor=-20.0,
            tau_pre=20.0, tau_post=20.0, nu_pre=1e-4, nu_post=3e-2, w_max=1.0,
            col_sum=78.0,               # synaptic scaling target per E neuron
            min_spikes=5, ach_step=0.5, ach_max_tries=6,
            beta_o=math.exp(-1 / 50.0), th_o=1.0, w_oo=10.0,
            a_plus_o=1.0, a_minus_o=1.0, theta_plus_o=0.001, tau_theta_o=2e5,
            eta_o=5e-2, wo_max=2.0, wo_init=(0.5, 1.0), ne_sigma=0.1, rbar_tau=50.0,
        )
        p.update(kw)
        self.p = p
        self.We = self.rng.uniform(0.0, 0.3, (n_in, n_exc))
        self.scale_synapses()
        self.theta = np.zeros(n_exc)
        self.Wo = self.rng.uniform(*p["wo_init"], (n_exc, n_out))
        self.theta_o = np.zeros(n_out)
        self.rbar = 0.1
        self.da_trace = []

    # -- homeostasis: each E neuron keeps a fixed total input weight --
    def scale_synapses(self):
        s = self.We.sum(0, keepdims=True)
        self.We *= self.p["col_sum"] / np.maximum(s, 1e-9)
        np.clip(self.We, 0.0, self.p["w_max"], out=self.We)

    def raster(self, img, ach):
        rate = img.reshape(-1) / 255.0 * self.p["max_rate"] * ach
        return (self.rng.random((self.T, self.n_in)) < rate * 1e-3).astype(np.uint8)

    def _run(self, img, learn_e, use_out, elig, ne_sigma):
        p = self.p
        ach = 1.0
        for _ in range(p["ach_max_tries"]):
            r = self.raster(img, ach)
            c, oc = present(r, self.We, self.theta, self.Wo, self.theta_o, elig,
                            learn_e, use_out, ne_sigma,
                            p["beta_e"], p["th_e"], p["ref_e"], p["theta_plus"], p["w_ei"], p["th_i"],
                            p["w_ie"], p["v_floor"], p["tau_pre"], p["tau_post"], p["nu_pre"],
                            p["nu_post"], p["w_max"], p["beta_o"], p["th_o"], p["w_oo"],
                            p["a_plus_o"], p["a_minus_o"], p["theta_plus_o"])
            if learn_e:
                self.theta *= math.exp(-self.T / p["tau_theta"])
                self.scale_synapses()
            if use_out:
                self.theta_o *= math.exp(-self.T / p["tau_theta_o"])
            if c.sum() >= p["min_spikes"]:
                break
            ach += p["ach_step"]       # acetylcholine: too quiet -> raise input gain, look again
            if use_out:
                elig[:] = 0.0
        return c, oc, ach

    def learn_features(self, img):
        dummy = np.zeros((1, 1))
        c, _, ach = self._run(img, True, False, dummy, 0.0)
        return c, ach

    def respond(self, img):
        dummy = np.zeros((1, 1))
        c, _, _ = self._run(img, False, False, dummy, 0.0)
        return c

    def learn_reward(self, img, label):
        """Reward-modulated STDP: dWo = eta * DA * eligibility, DA = r - expected r."""
        elig = np.zeros((self.N, self.K))
        c, oc, _ = self._run(img, False, True, elig, self.p["ne_sigma"])
        choice = self._choose(oc)
        r = 1.0 if choice == label else 0.0
        da = r - self.rbar
        self.rbar += (r - self.rbar) / self.p["rbar_tau"]
        self.Wo += self.p["eta_o"] * da * elig
        np.clip(self.Wo, 0.0, self.p["wo_max"], out=self.Wo)
        return choice, r, da

    def predict(self, img):
        elig = np.zeros((self.N, self.K))
        # readout without learning: eligibility computed but discarded; no exploration noise
        theta_o = self.theta_o.copy()
        _, oc, _ = self._run(img, False, True, elig, 0.0)
        self.theta_o[:] = theta_o
        return self._choose(oc), oc

    def _choose(self, oc):
        m = oc.max()
        if m == 0:
            return int(self.rng.integers(self.K))
        idx = np.flatnonzero(oc == m)
        return int(idx[self.rng.integers(len(idx))])

    def save(self, path):
        np.savez(path, We=self.We, theta=self.theta, Wo=self.Wo, theta_o=self.theta_o,
                 rbar=self.rbar, p=np.array([repr(self.p)]))

    def load(self, path):
        d = np.load(path, allow_pickle=False)
        self.We, self.theta, self.Wo, self.theta_o = d["We"], d["theta"], d["Wo"], d["theta_o"]
        self.rbar = float(d["rbar"])


def assign_labels(counts, labels, K=10):
    """Diagnostic only (Diehl & Cook 2015): each E neuron -> class it responds to most."""
    N = counts.shape[1]
    resp = np.zeros((K, N))
    for k in range(K):
        m = labels == k
        if m.any():
            resp[k] = counts[m].mean(0)
    return resp.argmax(0)


def vote(counts, assign, K=10):
    out = np.zeros((counts.shape[0], K))
    for k in range(K):
        m = assign == k
        if m.any():
            out[:, k] = counts[:, m].mean(1)
    return out.argmax(1)
