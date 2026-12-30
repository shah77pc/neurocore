"""Full run: unsupervised STDP features -> reward-only readout -> test. JSON-lines log, one event per line.

    python train.py --n_exc 400 --feat_epochs 2 --reward_epochs 2
"""
import argparse, json, os, time
import numpy as np
from core import Cortex, assign_labels, vote

ap = argparse.ArgumentParser()
ap.add_argument("--n_exc", type=int, default=400)
ap.add_argument("--feat_epochs", type=int, default=2)
ap.add_argument("--reward_epochs", type=int, default=2)
ap.add_argument("--n_train", type=int, default=60000)
ap.add_argument("--n_test", type=int, default=10000)
ap.add_argument("--log_every", type=int, default=5000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M%S"))
a = ap.parse_args()

os.makedirs("logs", exist_ok=True); os.makedirs("checkpoints", exist_ok=True)
log_path = f"logs/run_{a.tag}.jsonl"
logf = open(log_path, "a")
t0 = time.time()


def log(**ev):
    ev["t"] = round(time.time() - t0, 1)
    logf.write(json.dumps(ev) + "\n"); logf.flush()
    print(json.dumps(ev), flush=True)


d = np.load("data/mnist.npz")
X, y = d["x_train"][:a.n_train], d["y_train"][:a.n_train]
Xt, yt = d["x_test"][:a.n_test], d["y_test"][:a.n_test]
c = Cortex(n_exc=a.n_exc, seed=a.seed)
log(event="start", args=vars(a), params={k: v for k, v in c.p.items()})
rng = np.random.default_rng(a.seed)


def evaluate(phase, epoch):
    # diagnostic: label-assignment on the frozen feature layer (uses labels; NOT how the model decides)
    n_assign = min(10000, len(X))
    C = np.array([c.respond(X[i]) for i in range(n_assign)])
    assign = assign_labels(C, y[:n_assign])
    Ct = np.array([c.respond(Xt[i]) for i in range(len(Xt))])
    ev = dict(event="eval", phase=phase, epoch=epoch,
              assign_acc=float((vote(Ct, assign) == yt).mean()),
              classes=np.bincount(assign, minlength=10).tolist(),
              test_spk=float(Ct.sum(1).mean()), test_silent=float((Ct.sum(1) == 0).mean()))
    if phase == "reward":
        preds, silent = [], 0
        for i in range(len(Xt)):
            p_, oc = c.predict(Xt[i]); preds.append(p_); silent += oc.sum() == 0
        preds = np.array(preds)
        ev["readout_acc"] = float((preds == yt).mean())
        ev["readout_silent"] = silent / len(Xt)
        ev["per_class"] = [float((preds[yt == k] == k).mean()) for k in range(10)]
    log(**ev)


for ep in range(a.feat_epochs):
    order = rng.permutation(len(X)); sp, act, ach = [], [], []
    for n, i in enumerate(order, 1):
        cnt, g = c.learn_features(X[i]); sp.append(cnt.sum()); act.append((cnt > 0).sum()); ach.append(g)
        if n % a.log_every == 0:
            log(event="feat", epoch=ep, seen=n, spk=float(np.mean(sp)), active=float(np.mean(act)),
                ach=float(np.mean(ach)), theta_mean=float(c.theta.mean()), theta_max=float(c.theta.max()),
                w_max_frac=float((c.We > 0.9).mean()))
            sp, act, ach = [], [], []
    c.save(f"checkpoints/{a.tag}_feat{ep}.npz")
    evaluate("feat", ep)

for ep in range(a.reward_epochs):
    order = rng.permutation(len(X)); rs, das = [], []
    for n, i in enumerate(order, 1):
        _, r, da = c.learn_reward(X[i], y[i]); rs.append(r); das.append(da)
        if n % a.log_every == 0:
            log(event="reward", epoch=ep, seen=n, reward=float(np.mean(rs)), rbar=float(c.rbar),
                da_abs=float(np.mean(np.abs(das))), wo_mean=float(c.Wo.mean()),
                theta_o=[round(float(v), 3) for v in c.theta_o])
            rs, das = [], []
    c.save(f"checkpoints/{a.tag}_reward{ep}.npz")
    evaluate("reward", ep)

log(event="done")
