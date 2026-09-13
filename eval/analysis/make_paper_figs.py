"""Generate the paper's result figures (vector PDF) and dump all table numbers.

Outputs into eval/figures/ :
    headline.pdf   accuracy vs constant baselines, and accuracy ~ shoot-rate
    risk.pdf       outcome-variance ladder and shot-rate, a* vs human vs models
And prints/saves numbers.json with every value the LaTeX tables cite.

All numbers from the identity-free (anon) arm (the committed 726-event men's runs (map prompt), via
metrics.py / risk.py. The risk and progression figures need the broadcast media tree
(SPORTD_MEDIA) for per-event player positions; without it they are skipped, not emitted empty.
"""
from __future__ import annotations
from _paths import EVAL, FIG  # noqa: E402  (puts eval/ on sys.path, chdir to eval/)
import json, glob, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import math
from dataset import load_events
import metrics, risk as R
GT, EVS = metrics.load()
EV = {e.uid: e for e in load_events()}
HAVE_MEDIA = bool(EV)
if not HAVE_MEDIA:
    print("!! no broadcast media found (set SPORTD_MEDIA): risk.pdf and progression.pdf need it "
          "and are SKIPPED; paper_numbers.json will omit risk_rows / risk_paired / progression", flush=True)


def _tmpos(uid):
    e = EV.get(uid); d = {}
    if e:
        for r in e.players():
            if r["team"] == "T":
                try:
                    d[r["letter"]] = (float(r["x"]), float(r["y"]))
                except ValueError:
                    pass
    return d


def _goal(uid):
    return (105.0, 34.0) if GT[uid]["attack_dir"] == "left_to_right" else (0.0, 34.0)


def goal_gain(uid, L):
    """Metres the ball moves TOWARD the attacking goal on a pass to L (>0 = progressive).
    None for SHOOT / unknown letter."""
    if L in (None, "SHOOT"):
        return None
    tp = _tmpos(uid)
    if L not in tp:
        return None
    g = GT[uid]; ac = (float(g["actor_x"]), float(g["actor_y"])); gp = _goal(uid)
    return math.dist(ac, gp) - math.dist(tp[L], gp)

HERE = EVAL

MODELS = ["gemini-3.5-flash", "gpt-5.6-sol", "claude-opus-4-8"]
SHORT = {"gemini-3.5-flash": "Gemini-3.5", "gpt-5.6-sol": "GPT-5.6", "claude-opus-4-8": "Claude-4.8"}

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "figure.dpi": 150, "savefig.bbox": "tight"})
BLUE, GREEN, GOLD, RED = "#4C78A8", "#54A24B", "#B8860B", "#E45756"
# clean paper palette (no green/blue/black clash)
C_MODEL  = "#3B75AF"   # models: blue
C_HUMAN  = "#E1812C"   # real player: orange
C_OPT    = "#8172B3"   # optimal: purple
C_RANDOM = "#9A9A9A"   # random: grey
C_GEMINI, C_GPT, C_CLAUDE = "#3B75AF", "#4C9DA4", "#8172B3"   # blue / teal / purple


def anon(m, arm="anon"):
    rows = [json.load(open(p)) for p in glob.glob(f"results/{arm}_{m}_0.55s/events/*.json")]
    return [r for r in rows if not r.get("errored") and r["uid"] in GT]


def scored(m, arm="anon"):
    return [metrics.score_event(r["answer"], GT[r["uid"]], EVS[r["uid"]]) for r in anon(m, arm)]


N = {}
# ---------- headline numbers ----------
cov = [r["uid"] for r in anon(MODELS[0])]
# Baselines under the options rule (a choice is correct iff it is a highest-EV option), NOT the
# annotated a*: always-SHOOT = SHOOT is optimal; imitator = the real player's action is optimal
# (this is exactly the player's accuracy). Same rule the models are graded on.
def _correct(u, letter):
    ev = EVS[u]
    return (letter in ev) and (ev[letter] >= max(ev.values()) - 1e-12)
base_shoot = np.mean([_correct(u, "SHOOT") for u in cov])
base_imit = np.mean([_correct(u, GT[u]["human_letter"]) for u in cov])
# The player's regret under the same options rule (max option EV - EV of the player's action),
# NOT the key's Delta column: Delta is the annotated realized regret, which is 0 by construction
# on the 76 events where the player's choice was recorded as a* but is not the highest-EV option.
human_reg = np.mean([metrics.score_event(GT[u]["human_letter"], GT[u], EVS[u])["regret"] for u in cov])
N["n"] = len(cov)
N["base_shoot"] = base_shoot
N["base_imit"] = base_imit
N["human_regret"] = human_reg

def rank_pct(sc):
    """rho = rank/(K-1) in [0,1], 0=best. Pure ordinal, magnitude-free."""
    return np.array([s["rank"] / (s["n_options"] - 1) if s["n_options"] > 1 else 0.0
                     for s in sc])

THRESH = (10, 20, 30)   # top-X% rank thresholds to report

head = {}
for m in MODELS:
    sc = scored(m)
    rho = rank_pct(sc)
    head[m] = dict(acc=np.mean([s["correct"] for s in sc]),
                   skill=np.mean([s["skill"] for s in sc]),
                   regret=np.mean([s["regret"] for s in sc]),
                   top3=np.mean([s["top3"] for s in sc]),
                   shoot=np.mean([r["answer"] == "SHOOT" for r in anon(m)]),
                   n=len(sc),
                   wins=sum(s["beat_human"] for s in sc),
                   losses=sum(s["lost_to_human"] for s in sc),
                   **{f"top{X}pct": float(np.mean(rho <= X / 100)) for X in THRESH})
    head[m]["sign_p"] = metrics.sign_test(head[m]["wins"], head[m]["losses"])
N["head"] = head

# random & oracle baselines for the table
rng = np.random.default_rng(0)
rand_sc = []
for u in cov:
    for _ in range(50):
        rand_sc.append(metrics.score_event(rng.choice(sorted(EVS[u])), GT[u], EVS[u]))
N["rand"] = dict(acc=np.mean([s["correct"] for s in rand_sc]),
                 skill=np.mean([s["skill"] for s in rand_sc]),
                 regret=np.mean([s["regret"] for s in rand_sc]))
sh_sc = [metrics.score_event("SHOOT", GT[u], EVS[u]) for u in cov]
im_sc = [metrics.score_event(GT[u]["human_letter"], GT[u], EVS[u]) for u in cov]
N["always_shoot"] = dict(acc=np.mean([s["correct"] for s in sh_sc]),
                         skill=np.mean([s["skill"] for s in sh_sc]),
                         regret=np.mean([s["regret"] for s in sh_sc]))
N["imitate"] = dict(acc=np.mean([s["correct"] for s in im_sc]),
                    skill=np.mean([s["skill"] for s in im_sc]),
                    regret=np.mean([s["regret"] for s in im_sc]),
                    **{f"top{X}pct": float(np.mean(rank_pct(im_sc) <= X / 100)) for X in THRESH})
N["rand"].update({f"top{X}pct": float(np.mean(rank_pct(rand_sc) <= X / 100)) for X in THRESH})

# rank-percentile ACCURACY CURVE data: accuracy vs top-X% over the full sweep
XS = np.arange(0, 101, 5)
N["rankcurve"] = {"x": XS.tolist()}
for m in MODELS:
    N["rankcurve"][m] = [float(np.mean(rank_pct(scored(m)) <= x / 100)) for x in XS]
N["rankcurve"]["real player"] = [float(np.mean(rank_pct(im_sc) <= x / 100)) for x in XS]
N["rankcurve"]["random"] = [float(np.mean(rank_pct(rand_sc) <= x / 100)) for x in XS]

# ---------- lean: matches-human vs optimum + McNemar + imitation lift ----------
lean = {}
for m in MODELS:
    rows = anon(m); sc = scored(m)
    ph = np.mean([r["answer"] == GT[r["uid"]]["human_letter"] for r in rows])
    po = np.mean([r["answer"] == GT[r["uid"]]["astar_letter"] for r in rows])
    b = sum(1 for r in rows if r["answer"] == GT[r["uid"]]["human_letter"] and r["answer"] != GT[r["uid"]]["astar_letter"])
    c = sum(1 for r in rows if r["answer"] == GT[r["uid"]]["astar_letter"] and r["answer"] != GT[r["uid"]]["human_letter"])
    mcp = stats.binomtest(b, b + c, 0.5).pvalue if (b + c) else 1.0
    hi = [s for s in sc if s["stratum"] == "high_vaep" and not s["correct"] and s["human_is_pass"]]
    k = sum(s["agree_human"] for s in hi); nhi = len(hi)
    ch = np.mean([1 / max(s["n_options"] - 1, 1) for s in hi])
    liftp = stats.binomtest(k, nhi, ch, alternative="greater").pvalue
    lean[m] = dict(p_human=ph, p_astar=po, b=b, c=c, mcnemar_p=mcp,
                   lift=(k / nhi) / ch, lift_k=k, lift_n=nhi, lift_chance=ch, lift_p=liftp)
N["lean"] = lean

# ---------- risk ----------
if HAVE_MEDIA:
    OPT = R.load_option_tables()
    risk_rows = R.table(OPT)          # [name, n, p, vs, spread, var, shot]
    paired = R.paired_vs_astar(OPT)   # model -> (n, frac, med, p)
    N["risk_rows"] = risk_rows
    N["risk_paired"] = paired

# ---------- labeled-frame control (labeled -> anon), options rule, paired on common events ----------
addinfo = {}
for m in MODELS:
    ans_m = {r["uid"]: r["answer"] for r in anon(m, "labeled")}
    ans_a = {r["uid"]: r["answer"] for r in anon(m, "anon")}
    common = sorted(set(ans_m) & set(ans_a))
    if len(common) < 50:
        continue
    lk = np.mean([_correct(u, ans_m[u]) for u in common])
    cl = np.mean([_correct(u, ans_a[u]) for u in common])
    b = sum(1 for u in common if _correct(u, ans_m[u]) and not _correct(u, ans_a[u]))
    c = sum(1 for u in common if _correct(u, ans_a[u]) and not _correct(u, ans_m[u]))
    p = stats.binomtest(b, b + c, 0.5).pvalue if (b + c) else 1.0
    addinfo[m] = dict(n=len(common), leaked=lk, clean=cl, delta=lk - cl, mcnemar_p=p)
N["addinfo"] = addinfo

# ---------- per-stratum (imitate vs evaluate) ----------
strat = {}
for m in MODELS:
    sc = scored(m); d = {}
    for s in ("low_vaep", "medium_vaep", "high_vaep"):
        rs = [x for x in sc if x["stratum"] == s]
        d[s] = dict(acc=np.mean([x["correct"] for x in rs]),
                    agree=np.mean([x["agree_human"] for x in rs]), n=len(rs))
    strat[m] = d
N["strat"] = strat

# ================= FIGURE 1: headline (vs the human players and random) =================
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
accs = [head[m]["acc"] for m in MODELS]
regs = [head[m]["regret"] for m in MODELS]
rand_acc, rand_reg = N["rand"]["acc"], N["rand"]["regret"]
xs = np.arange(len(MODELS))

# (a) accuracy: models between random (floor) and the real player (bar to match)
ax[0].bar(xs, accs, color=BLUE, width=0.62, zorder=3)
ax[0].axhline(base_imit, color=GREEN, ls="--", lw=1.6, label=f"human player ({base_imit:.0%})")
ax[0].axhline(rand_acc, color="#888888", ls=":", lw=1.6, label=f"random ({rand_acc:.0%})")
ax[0].set_xticks(xs); ax[0].set_xticklabels([SHORT[m] for m in MODELS], fontsize=8)
ax[0].set_ylabel("accuracy (picks optimal)"); ax[0].set_ylim(0, 0.5)
ax[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax[0].legend(fontsize=7, loc="upper right"); ax[0].set_title("(a) below the human players", fontsize=9)

# (b) mean regret: models leave MORE value on the table than the real players (lower is better)
ax[1].bar(xs, regs, color=BLUE, width=0.62, zorder=3)
ax[1].axhline(human_reg, color=GREEN, ls="--", lw=1.6, label=f"real player ({human_reg:+.3f})")
ax[1].axhline(rand_reg, color="#888888", ls=":", lw=1.6, label=f"random ({rand_reg:+.3f})")
ax[1].set_xticks(xs); ax[1].set_xticklabels([SHORT[m] for m in MODELS], fontsize=8)
ax[1].set_ylabel("mean regret (VAEP left on table)")
ax[1].legend(fontsize=7, loc="upper left"); ax[1].set_title("(b) and leaves more value on the table", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "headline.pdf")); plt.close()

# ================= FIGURE 2: risk =================
if HAVE_MEDIA:
    names = [r[0] for r in risk_rows if r[0] not in ("grok-4.5",)]
    var = [r[5] for r in risk_rows if r[0] not in ("grok-4.5",)]
    shot = [r[6] for r in risk_rows if r[0] not in ("grok-4.5",)]
    disp = {"a* (optimal)": "optimal", "real player": "real player",
            "gemini-3.5-flash": "Gemini-3.5", "gpt-5.6-sol": "GPT-5.6", "claude-opus-4-8": "Claude-4.8"}
    lab = [disp.get(n, n) for n in names]
    col = [GREEN if n == "a* (optimal)" else "#333333" if n == "real player" else BLUE for n in names]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    yy = np.arange(len(lab))
    ax[0].barh(yy, var, color=col, zorder=3); ax[0].set_yticks(yy); ax[0].set_yticklabels(lab, fontsize=8)
    ax[0].invert_yaxis(); ax[0].set_xlabel("mean outcome variance (goal-value units)")
    ax[0].set_title("(a) models pick lower-variance actions", fontsize=9)
    ax[1].barh(yy, shot, color=col, zorder=3); ax[1].set_yticks(yy); ax[1].set_yticklabels(lab, fontsize=8)
    ax[1].invert_yaxis(); ax[1].set_xlabel("shot rate"); ax[1].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax[1].set_title("(b) ... and shoot far less", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "risk.pdf")); plt.close()

# ================= FIGURE: rank-percentile accuracy curve =================
# Credit if the chosen action is within the top-X% of the ranked action list (pure ordinal).
# Zoomed to X in [0,50] where the curves are most separated (they all converge to 1 at 100%).
fig, ax = plt.subplots(figsize=(5.4, 3.6))
XS = np.array(N["rankcurve"]["x"])
keep = XS <= 50
mcol = {"gemini-3.5-flash": C_GEMINI, "gpt-5.6-sol": C_GPT, "claude-opus-4-8": C_CLAUDE}
ax.plot(XS[keep], np.array(N["rankcurve"]["real player"])[keep], color=C_HUMAN, lw=2.4, ls="--",
        label="real player", zorder=5)
for m in MODELS:
    ax.plot(XS[keep], np.array(N["rankcurve"][m])[keep], color=mcol[m], lw=2.0, marker="o", ms=3.5,
            label=SHORT[m])
ax.plot(XS[keep], np.array(N["rankcurve"]["random"])[keep], color=C_RANDOM, lw=2.0, ls=":", label="random")
ax.set_xlabel("top-X% of the ranked action set")
ax.set_ylabel("accuracy (chosen action in top X%)")
ax.set_xlim(0, 50); ax.set_ylim(0.15, 0.80)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("the real player leads every model at every threshold", fontsize=8.5)
ax.legend(fontsize=7.5, loc="lower right")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "rankcurve.pdf")); plt.close()

# ================= progression: goal-ward gain of the chosen pass =================
if HAVE_MEDIA:
    def prog_stats(pick):
        gains, fwd = [], []
        for u in cov:
            gg = goal_gain(u, pick(u))
            if gg is None:
                continue
            gains.append(gg); fwd.append(gg > 0)
        return dict(mean_gain=float(np.mean(gains)), forward=float(np.mean(fwd)), n=len(gains))

    prog = {}
    for m in MODELS:
        ans = {r["uid"]: r["answer"] for r in anon(m)}
        prog[m] = prog_stats(lambda u, a=ans: a.get(u))
    prog["a*"] = prog_stats(lambda u: GT[u]["astar_letter"])
    prog["real player"] = prog_stats(lambda u: GT[u]["human_letter"])
    N["progression"] = prog

    # FIGURE 4: progression (mean goal-ward gain + forward-pass rate), a* vs human vs models
    order = ["a*", "real player", "claude-opus-4-8", "gemini-3.5-flash", "gpt-5.6-sol"]
    disp = {"a*": "optimal", "real player": "real player", "gemini-3.5-flash": "Gemini-3.5",
            "gpt-5.6-sol": "GPT-5.6", "claude-opus-4-8": "Claude-4.8"}
    col = [C_OPT if k == "a*" else C_HUMAN if k == "real player" else C_MODEL for k in order]
    gains = [prog[k]["mean_gain"] for k in order]
    fwd = [prog[k]["forward"] for k in order]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    yy = np.arange(len(order))
    ax[0].barh(yy, gains, color=col, zorder=3)
    ax[0].axvline(0, color="#999999", lw=0.9)
    ax[0].set_yticks(yy); ax[0].set_yticklabels([disp[k] for k in order], fontsize=8)
    ax[0].invert_yaxis(); ax[0].set_xlabel("mean goal-ward gain per pass (m)")
    ax[0].set_title("(a) the optimal pass advances the ball; models' barely do", fontsize=8.5)
    ax[1].barh(yy, fwd, color=col, zorder=3)
    ax[1].set_yticks(yy); ax[1].set_yticklabels([disp[k] for k in order], fontsize=8)
    ax[1].invert_yaxis(); ax[1].set_xlabel("share of passes that go forward")
    ax[1].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax[1].set_title("(b) ... and are far less often forward", fontsize=8.5)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "progression.pdf")); plt.close()

json.dump(N, open(os.path.join(HERE, "paper_numbers.json"), "w"), indent=2, default=float)
print(f"wrote figures to {os.path.relpath(FIG, HERE)}/ and paper_numbers.json")
print(f"n={N['n']}  always-SHOOT acc={base_shoot:.1%}  imitate acc={base_imit:.1%}")
for m in MODELS:
    h = head[m]; L = lean[m]
    print(f"  {SHORT[m]:<12} acc={h['acc']:.1%} skill={h['skill']:+.3f} shoot={h['shoot']:.1%} "
          f"| P(hum)={L['p_human']:.1%} P(a*)={L['p_astar']:.1%} McN p={L['mcnemar_p']:.1e} "
          f"lift={L['lift']:.2f} p={L['lift_p']:.1e}")
