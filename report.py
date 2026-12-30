"""Summarise a run log.  python report.py [logs/run_X.jsonl]   (default: newest log)"""
import glob, json, os, sys

path = sys.argv[1] if len(sys.argv) > 1 else max(glob.glob("logs/run_*.jsonl"), key=os.path.getmtime)
evs = [json.loads(l) for l in open(path)]
print(path)
last = evs[-1]
print(f"status: {'DONE' if last['event'] == 'done' else 'running, last=' + last['event']}  elapsed {last['t']}s")
for e in evs:
    if e["event"] == "feat":
        print(f"  feat  ep{e['epoch']} {e['seen']:>6}  spk {e['spk']:.1f}  active {e['active']:.1f}  "
              f"ach {e['ach']:.2f}  theta {e['theta_mean']:.1f}/{e['theta_max']:.1f}")
    elif e["event"] == "reward":
        print(f"  rew   ep{e['epoch']} {e['seen']:>6}  reward {e['reward']:.3f}  |DA| {e['da_abs']:.3f}  Wo {e['wo_mean']:.3f}")
    elif e["event"] == "eval":
        s = f"EVAL {e['phase']} ep{e['epoch']}: features(assign) {e['assign_acc']:.4f}  silent {e['test_silent']:.3f}"
        if "readout_acc" in e:
            s += f"  | REWARD READOUT {e['readout_acc']:.4f}  silent {e['readout_silent']:.3f}"
        print(s)
