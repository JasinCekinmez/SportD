"""Winner's-curse / noise robustness for the risk-aversion result, on OUR full pooled data.

Replicates two robustness checks first run on a preliminary 287-event men's subset, against our
option tables, pooled men+women:

  Check 1  high-margin restriction: keep events where a* wins by >= k .sd, recompute rates.
  Check 2  noise perturbation: ev += N(0, scale . sd_a) per action, retake argmax, B iters.

sd_a is the action's own OUTCOME standard deviation sqrt(var_a) (the value model's per-action
noise scale that is available to us). a* = argmax ev over the event's candidate actions.

  SPORTD_BENCH=men   python3 robust_check.py > _rob_men.json
  SPORTD_BENCH=women python3 robust_check.py > _rob_women.json
  python3 robust_check.py --combine _rob_men.json _rob_women.json
"""
import os, sys, json
import numpy as np
import women_report as W

MODELS = [("real player", None), ("GPT", "gpt-5.6-sol"), ("Gemini", "gemini-3.5-flash"),
          ("Claude", "claude-opus-4-8"), ("Qwen", "qwen3-vl-8b"),
          ("Maverick", "openrouter_meta-llama_llama-4-maverick")]


def emit():
    OPT = W.opt_tables()
    GT = {r["uid"]: r for r in __import__("csv").DictReader(
        (W.HERE / f"{W._W}ground_truth.csv").open())}
    choices = {name: (W.load_choice(slug) if slug else None) for name, slug in MODELS}
    out = {}
    for u, t in OPT.items():
        acts = {}
        for a, o in t.items():
            if a.startswith("_"):
                continue
            r = W.riskmod.risk(o)
            if not r:
                continue
            p, vs, sp, var, is_shot = r
            acts[a] = dict(ev=float(o.get("ev", p * vs + (1 - p) * (vs - sp))),
                           var=float(var), p=float(p), shot=int(is_shot))
        if len(acts) < 2:
            continue
        ch = {}
        for name, slug in MODELS:
            if name == "real player":
                ch[name] = GT[u]["human_letter"] if u in GT else None
            else:
                ch[name] = choices[name].get(u)
        out[u] = dict(acts=acts, ch=ch)
    print(json.dumps(out))


def combine(files):
    data = {}
    for f in files:
        data.update(json.load(open(f)))
    rng = np.random.default_rng(0)

    # ---- pack each event into arrays ----
    events = []
    for u, e in data.items():
        letters = list(e["acts"])
        ev = np.array([e["acts"][a]["ev"] for a in letters])
        var = np.array([e["acts"][a]["var"] for a in letters])
        p = np.array([e["acts"][a]["p"] for a in letters])
        shot = np.array([e["acts"][a]["shot"] for a in letters])
        astar = int(ev.argmax())
        # index of each strategy's chosen action (or -1)
        chidx = {}
        for name, _ in MODELS:
            c = e["ch"].get(name)
            chidx[name] = letters.index(c) if c in letters else -1
        events.append(dict(ev=ev, var=var, p=p, shot=shot, astar=astar, chidx=chidx))

    names = [n for n, _ in MODELS]

    # ================= Check 1: high-margin restriction =================
    print("=" * 92)
    print("CHECK 1  high-margin restriction (margin = ev(a*)-ev(2nd), in units of a*'s outcome sd)")
    print("=" * 92)
    hdr = f"{'subset':<18}{'n':>5}{'a* p_succ':>10}{'a* var':>9}" + "".join(f"{n[:9]:>10}" for n in names)
    print(hdr + "   (entries = % lower-var than a*)")

    def subset_rows(keep):
        evs = [e for e in events if keep(e)]
        n = len(evs)
        ap = np.mean([e["p"][e["astar"]] for e in evs])
        av = np.mean([e["var"][e["astar"]] for e in evs])
        cells = ""
        for nm in names:
            num = den = 0
            for e in evs:
                ci = e["chidx"][nm]
                if ci < 0:
                    continue
                den += 1
                num += e["var"][ci] < e["var"][e["astar"]]
            cells += f"{(num/den if den else float('nan')):>10.0%}"
        print(f"{'':<18}{n:>5}{ap:>10.3f}{av:>9.4f}{cells}")

    sigma0 = float(np.median(np.concatenate([np.sqrt(e["var"]) for e in events])))  # global noise yardstick
    print(f"  (global sd yardstick sigma0 = median per-action outcome sd = {sigma0:.4f})")

    def margin_sd(e):
        s = np.sort(e["ev"])[::-1]
        m = s[0] - s[1] if len(s) > 1 else 0.0
        return m / sigma0 if sigma0 > 1e-9 else np.inf

    print(f"{'all':<18}", end=""); subset_rows(lambda e: True)
    print(f"{'margin >= 1sd':<18}", end=""); subset_rows(lambda e: margin_sd(e) >= 1)
    print(f"{'margin >= 2sd':<18}", end=""); subset_rows(lambda e: margin_sd(e) >= 2)

    # ================= Check 2: noise perturbation =================
    print("\n" + "=" * 92)
    print("CHECK 2  noise perturbation  ev += N(0, scale . sqrt(var_a)) per action, argmax retaken, B=1000")
    print("=" * 92)
    B = 1000
    h2 = f"{'scale':<10}{'a* stable':>11}{'aprime shot':>12}{'aprime var':>11}"
    print(h2 + "".join(f"{n[:9]:>10}" for n in names) + "   (% lower-var than perturbed a*)")
    for scale in (0.0, 0.5, 1.0, 2.0):
        stable = shotsh = avar = 0.0; cnt = 0
        low = {nm: [0, 0] for nm in names}
        for e in events:
            ev, var, sd = e["ev"], e["var"], np.sqrt(e["var"])
            noise = rng.standard_normal((B, len(ev))) * (scale * sd)
            ap = (ev + noise).argmax(axis=1)            # (B,) perturbed optimum idx
            stable += np.mean(ap == e["astar"]); cnt += 1
            shotsh += np.mean(e["shot"][ap]); avar += np.mean(var[ap])
            for nm in names:
                ci = e["chidx"][nm]
                if ci < 0:
                    continue
                low[nm][0] += np.sum(var[ci] < var[ap]); low[nm][1] += B
        cells = "".join(f"{(low[nm][0]/low[nm][1] if low[nm][1] else float('nan')):>10.0%}" for nm in names)
        lbl = "none" if scale == 0 else f"{scale}x sd"
        print(f"{lbl:<10}{stable/cnt:>11.0%}{shotsh/cnt:>10.0%}{avar/cnt:>10.4f}{cells}")

    # ================= bonus: true prob-value correlation =================
    from scipy.stats import spearmanr
    rs = []
    for e in events:
        if len(e["ev"]) >= 3:
            r = spearmanr(e["p"], e["ev"]).correlation
            if r == r:
                rs.append(r)
    print(f"\ntrue rho(p_succ, EV) pooled = {np.mean(rs):+.3f}   (n={len(rs)} events)")


if __name__ == "__main__":
    if "--combine" in sys.argv:
        combine(sys.argv[sys.argv.index("--combine") + 1:])
    else:
        emit()
