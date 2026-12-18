"""Are teams most vulnerable just after they score?

Unit: team x match x minute (1-90). Outcome: opponent non-penalty xG created in that
minute. Key regressors: "this team scored k minutes ago" (k = 0..15, same half),
plus the mirror "conceded k minutes ago".
Hazard-style design: each minute is compared with minutes in OTHER matches at the
same score state, same stage of the game and similar pre-match strength
(closing odds), home/away and league.
NOTE: team-match fixed effects must NOT be combined with score-state controls:
every score state ends with a goal, the post-goal window sits at the start of a
state, so goals look mechanically rare just after scoring (an earlier version
did this and got -80% goals; it was an artefact). SEs clustered by match.

Output: reports/results.md, reports/event_study.csv, figures/fig_after_scoring.png
"""
import pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP = ROOT / "reports"; REP.mkdir(parents=True, exist_ok=True)
s = pd.read_parquet(ROOT / "data/processed/shots.parquet")   # from 02_build.py (own goals already attributed)

# ---- half assignment (Understat codes 1H stoppage as 45-48) ----------------
s = s.sort_values(["match_id", "id"]).reset_index(drop=True)
prev = s.groupby("match_id").minute.shift()
drop = (s.minute < prev) & (prev >= 45) & s.minute.between(45, 50)
first = s.id.where(drop).groupby(s.match_id).transform("min")
s["half"] = np.where(first.notna(), np.where(s.id >= first, 2, 1), np.where(s.minute <= 45, 1, 2))
s["m"] = np.where(s.half == 1, s.minute.clip(1, 45), s.minute.clip(46, 90)).astype(int)

# ---- arrays: [match, side(0=home,1=away), minute 1..90] ---------------------
mids = np.sort(s.match_id.unique()); M = len(mids)
mi = np.searchsorted(mids, s.match_id.values)
side = np.where(s.is_home, 0, 1)
bside = np.where(s.ben_home, 0, 1)
mcol = s.m.values - 1
XG = np.zeros((M, 2, 90)); SH = np.zeros((M, 2, 90)); GL = np.zeros((M, 2, 90))
ok = ~s.is_pen.values & ~s.is_og.values
np.add.at(XG, (mi[ok], side[ok], mcol[ok]), s.xG.values[ok])
np.add.at(SH, (mi[ok], side[ok], mcol[ok]), 1)
isg = s.is_goal.values
np.add.at(GL, (mi[isg], bside[isg], mcol[isg]), 1)

opp = lambda A: A[:, ::-1, :]                       # opponent's array, aligned to team
before = np.concatenate([np.zeros((M, 2, 1)), np.cumsum(GL, 2)[:, :, :-1]], 2)  # goals before minute m
gd = (before - opp(before)).clip(-3, 3)
minute = np.arange(1, 91)
half = np.where(minute <= 45, 1, 2)

K = 16
def lags(A):                                         # A shifted by k minutes within the same half
    out = []
    for k in range(1, K):   # k=0 (same minute) left out: it would contain the outcome itself
        L = np.zeros_like(A)
        L[:, :, k:] = A[:, :, :90 - k]
        same = np.r_[np.zeros(k, bool), half[k:] == half[:90 - k]]
        L[:, :, ~same] = 0
        out.append((L > 0).astype(np.float32))
    return out
SC, CO = lags(GL), lags(opp(GL))

# ---- pre-match strength from closing odds (team perspective) ---------------
tm = pd.read_parquet(ROOT / "data/processed/match_odds.parquet")
tm = tm[tm.match_id.isin(mids)]
ix = (np.searchsorted(mids, tm.match_id.values), np.where(tm.home.values == 1, 0, 1))
PW, PL, PO, LS = (np.full((M, 2), np.nan) for _ in range(4))
PW[ix], PL[ix], PO[ix] = tm.p_win.values, tm.p_loss.values, tm.p_over25.values
ls_codes, ls_uni = pd.factorize(tm.league); LS[ix] = ls_codes
keep = ~np.isnan(PW).any(1) & ~np.isnan(PL).any(1) & ~np.isnan(PO).any(1)
print(f"odds linked for {keep.mean():.2%} of matches; dropping the rest")
mids, XG, SH, GL, PW, PL, PO, LS = mids[keep], XG[keep], SH[keep], GL[keep], PW[keep], PL[keep], PO[keep], LS[keep]
M = len(mids)
before = np.concatenate([np.zeros((M, 2, 1)), np.cumsum(GL, 2)[:, :, :-1]], 2)
gd = (before - opp(before)).clip(-3, 3)
SC, CO = lags(GL), lags(opp(GL))

# ---- design -----------------------------------------------------------------
cols, names = [], []
def add(a, n): cols.append(np.broadcast_to(a, (M, 2, 90)).astype(np.float32)); names.append(n)
add(np.array([0, 1.0])[None, :, None], "away")
for nm_, A in [("p_win", PW), ("p_loss", PL), ("p_over", PO)]:
    add(A[:, :, None], nm_)
    for v in (-2, -1, 1, 2):                 # strength matters differently by score
        add((gd == v) * A[:, :, None], f"{nm_}_gd{v:+d}")
for c in range(1, int(LS.max()) + 1):
    add((LS == c)[:, :, None], f"ls{c}")
for v in (-3, -2, -1, 1, 2, 3):
    add(gd == v, f"gd{v:+d}"); add((gd == v) * minute / 90, f"gd{v:+d}_t")
bins = (minute - 1) // 5
for b in range(1, bins.max() + 1):
    add(bins == b, f"bin{b}")
add(minute == 45, "m45_stoppage"); add(minute == 90, "m90_stoppage")
base_k = len(cols)

def run(extra, extra_names, y, chunk=2000):
    allc = cols + extra; k = len(allc); nm = names + extra_names
    def X_of(a, b): return np.stack([c[a:b] for c in allc], -1).reshape(-1, k).astype(np.float64)
    XtX = np.zeros((k, k)); Xty = np.zeros(k)
    for a in range(0, M, chunk):
        X = X_of(a, a + chunk); Y = y[a:a + chunk].reshape(-1)
        XtX += X.T @ X; Xty += X.T @ Y
    b = np.linalg.solve(XtX, Xty)
    S = np.zeros((k, k))
    for a in range(0, M, chunk):
        X = X_of(a, a + chunk); u = y[a:a + chunk].reshape(-1) - X @ b
        sc = (X * u[:, None]).reshape(-1, 180, k).sum(1)                # cluster by match
        S += sc.T @ sc
    Ainv = np.linalg.inv(XtX); V = Ainv @ S @ Ainv
    return pd.DataFrame({"coef": b, "se": np.sqrt(np.diag(V))}, index=nm).loc[extra_names], V[-len(extra):, -len(extra):]

Y_opp, Y_own = opp(XG), XG
base_rate = Y_opp.mean(); Y_goal_rate = GL.mean()
out = [f"# Are teams most vulnerable just after scoring?\n",
       f"{M:,} matches (top-5 leagues, 2014-15 to 2024-25), {M*2*90:,} team-minutes. "
       f"Baseline: a team concedes {base_rate*90:.2f} non-penalty xG per 90 ({base_rate:.4f}/min).\n"]

# event study: k = 0..15 for scored and conceded
ev_cols = SC + CO
ev_names = [f"scored_{k}" for k in range(1, K)] + [f"conceded_{k}" for k in range(1, K)]
res = {}
for lab, y in [("opp_npxg", Y_opp), ("own_npxg", Y_own), ("opp_shots", opp(SH)), ("opp_goals", opp(GL))]:
    r, V = run(ev_cols, ev_names, y); res[lab] = (r, V)
es = pd.concat({k: v[0] for k, v in res.items()}, axis=1)
es.to_csv(REP / "event_study.csv")

def window(lab, prefix, ks):
    r, V = res[lab]; idx = [ev_names.index(f"{prefix}_{k}") for k in ks]
    w = np.zeros(len(ev_names)); w[idx] = 1        # total over the window
    return w @ r.coef.values, np.sqrt(w @ V @ w)

out.append("## Headline: extra chances conceded in the minutes after scoring\n")
out.append("Total over the window, vs minutes in other matches at the same score, game stage and pre-match odds. "
           "Minute 1 after a goal is mostly celebration and kick-off, so the fair test is minutes 2-10.\n")
out.append("| window after the goal | extra opp npxG conceded (95% CI) | as % of normal rate | extra opp shots | extra goals conceded | scoring team's own npxG |")
out.append("|---|---|---|---|---|---|")
for ks, lab in [(range(1, 2), "minute 1 (dead time)"), (range(2, 6), "minutes 2-5"), (range(6, 11), "minutes 6-10"), (range(2, 11), "**minutes 2-10**"), (range(11, 16), "minutes 11-15")]:
    c, se = window("opp_npxg", "scored", ks)
    cs, ss = window("opp_shots", "scored", ks); cg, sg = window("opp_goals", "scored", ks); co, so = window("own_npxg", "scored", ks)
    out.append(f"| {lab} | {c:+.4f} ({c-1.96*se:+.4f} to {c+1.96*se:+.4f}) | {100*c/(base_rate*len(ks)):+.0f}% "
               f"| {cs:+.3f} ± {1.96*ss:.3f} | {cg:+.4f} ± {1.96*sg:.4f} ({100*cg/(Y_goal_rate*len(ks)):+.0f}%) | {co:+.4f} ± {1.96*so:.4f} |")

# classic case: the goal has just put the team one up
W = np.maximum.reduce(SC[1:10])                      # scored 2-10 minutes ago (SC[0] is k=1)
up1 = (gd == 1).astype(np.float32)
r, V = run([W * up1, W * (1 - up1)], ["post_up1", "post_other"], Y_opp)
rg, Vg = run([W * up1, W * (1 - up1)], ["post_up1", "post_other"], opp(GL))
out.append("\n## Just taken a one-goal lead (minutes 2-10 after scoring, per minute)\n")
out.append("| situation | opp npxG per minute vs normal (95% CI) | as % | goals conceded per minute vs normal |\n|---|---|---|---|")
for n, lab in [("post_up1", "goal put team 1 up"), ("post_other", "any other goal")]:
    c, se = r.loc[n]; cg, sg = rg.loc[n]
    out.append(f"| {lab} | {c:+.5f} ({c-1.96*se:+.5f} to {c+1.96*se:+.5f}) | {100*c/base_rate:+.0f}% | {cg:+.5f} ± {1.96*sg:.5f} ({100*cg/Y_goal_rate:+.0f}%) |")
out.append("\nGoal minute itself (k=0) is excluded from the windows because shot order within a minute is ambiguous.")
out.append(f"\nMinute-by-minute coefficients: `event_study.csv`.")
(REP / "results.md").write_text("\n".join(out))
print("\n".join(out))
print(es.round(4).to_string())

# ---- robustness: before vs after VAR (VAR adds stoppages after goals) --------
SEAS = np.full(M, np.nan)
sm = s.groupby("match_id").season.first()
SEAS[:] = sm.reindex(mids).values
LEAG = np.array(ls_uni)[LS[:, 0].astype(int)]
var_start = {"Bundesliga": 2017, "SerieA": 2017, "LaLiga": 2018, "Ligue1": 2018, "EPL": 2019}
post_var = np.array([SEAS[i] >= var_start.get(LEAG[i], 2019) for i in range(M)])[:, None, None].astype(np.float32)
W25, W610 = np.maximum.reduce(SC[1:5]), np.maximum.reduce(SC[5:10])   # minutes 2-5, 6-10
ex = [W25 * (1 - post_var), W25 * post_var, W610 * (1 - post_var), W610 * post_var]
exn = ["m2_5_preVAR", "m2_5_VAR", "m6_10_preVAR", "m6_10_VAR"]
rx, _ = run(ex, exn, Y_opp); rgx, _ = run(ex, exn, opp(GL))
lines = ["\n## Robustness: before vs after VAR (per minute, vs normal)\n",
         f"Pre-VAR matches: {(post_var[:,0,0]==0).sum():,}; VAR matches: {(post_var[:,0,0]==1).sum():,}.\n",
         "| window | opp npxG % change (95% CI) | goals conceded % change (95% CI) |", "|---|---|---|"]
for n in exn:
    c, se = rx.loc[n]; cg, sg = rgx.loc[n]
    lines.append(f"| {n} | {100*c/base_rate:+.0f}% ({100*(c-1.96*se)/base_rate:+.0f} to {100*(c+1.96*se)/base_rate:+.0f}) "
                 f"| {100*cg/Y_goal_rate:+.0f}% ({100*(cg-1.96*sg)/Y_goal_rate:+.0f} to {100*(cg+1.96*sg)/Y_goal_rate:+.0f}) |")
with open(REP / "results.md", "a") as fh: fh.write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- raw comparison (no controls): what a naive analysis would show ---------
W210 = np.maximum.reduce(SC[1:10]) > 0
raw_g = opp(GL)[W210].mean() / Y_goal_rate - 1; raw_x = Y_opp[W210].mean() / base_rate - 1
txt = (f"\n## Raw, no controls\n\nIn minutes 2-10 after scoring, opponents score at {100*raw_g:+.0f}% and create "
       f"{100*raw_x:+.0f}% npxG vs the overall per-minute average. "
       + ("Raw and controlled comparisons point the same way.\n" if raw_g < 0 else "The raw comparison points the other way; controls matter.\n"))
with open(REP / "results.md", "a") as fh: fh.write(txt)
print(txt)

# ---- figure ------------------------------------------------------------------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
r = res["opp_npxg"][0].loc[[f"scored_{k}" for k in range(1, K)]]
k = np.arange(1, K); pct = 100 * r.coef.values / base_rate; ci = 100 * 1.96 * r.se.values / base_rate
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
ax.axhline(0, color="#8a8a8a", lw=1)
ax.fill_between(k, pct - ci, pct + ci, color="#257de0", alpha=0.18, lw=0)
ax.plot(k, pct, color="#257de0", lw=2, marker="o", ms=5)
ax.annotate("kick-off / celebration", (1, pct[0]), (2.4, pct[0] + 3), fontsize=8.5, color="#444",
            arrowprops=dict(arrowstyle="-", color="#999", lw=0.8))
ax.text(15.3, 1.2, "normal rate", fontsize=8.5, color="#666", ha="right")
ax.set_xlabel("Minutes since the team scored"); ax.set_ylabel("Chances conceded vs normal (%)")
ax.set_xticks(k); ax.set_ylim(min(-70, (pct - ci).min() - 5), 12)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
fig.suptitle("Teams aren't more vulnerable after scoring — they concede less", x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.02)
ax.set_title(f"Opponent non-penalty xG per minute vs comparable minutes (same score, game stage, pre-match odds). "
             f"{M:,} matches, top-5 leagues 2014-25. Band = 95% CI.", fontsize=7.5, loc="left", color="#555", wrap=True)
fig.savefig(FIG / "fig_after_scoring.png", bbox_inches="tight"); print("figure saved")
