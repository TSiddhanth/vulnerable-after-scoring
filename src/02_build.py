"""Build shot and match-odds tables.

Understat (shots, xG) and football-data.co.uk (closing odds) share no IDs. Matches are linked by
league + date (+/-1 day) + final score + team-name similarity, then a majority-vote team-name map
learned from the confident links ('Wolves' vs 'Wolverhampton') is used to relink on names + date.

Outputs (data/processed/):
  shots.parquet       one row per shot, with the side that benefits from goals (own goals flipped)
  match_odds.parquet  one row per team per match: p_win, p_loss, p_over25 (bookmaker margin removed)
"""
from difflib import SequenceMatcher
from pathlib import Path
import re
import unicodedata
import warnings

import numpy as np
import pandas as pd
import rdata

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
LEAGUES = {"epl": ("EPL", "E0"), "la_liga": ("LaLiga", "SP1"), "bundesliga": ("Bundesliga", "D1"),
           "serie_a": ("SerieA", "I1"), "ligue_1": ("Ligue1", "F1")}
SEASONS = range(2014, 2025)  # 2014/15 .. 2024/25 (complete Understat seasons)


def _fix_text(x):
    if not isinstance(x, str):
        return x
    try:
        return x.encode("latin1").decode("utf8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return x


def load_understat() -> pd.DataFrame:
    frames = []
    for f, (lab, _) in LEAGUES.items():
        # strings mix UTF-8 and Latin-1: read as Latin-1 (never fails), then repair UTF-8
        d = pd.DataFrame(rdata.read_rds(RAW / "understat" / f"{f}.rds", default_encoding="latin1",
                                        force_default_encoding=True))
        for c in ("home_team", "away_team", "player"):
            d[c] = d[c].astype(object).map(_fix_text)
        d["league"] = lab
        frames.append(d)
    s = pd.concat(frames, ignore_index=True)
    for c in ["id", "minute", "xG", "match_id", "home_goals", "away_goals", "season"]:
        s[c] = pd.to_numeric(s[c])
    s = s[s.season.isin(SEASONS)].copy()
    s["date"] = pd.to_datetime(s["date"]).dt.normalize()
    # 2014-2021 files store the side in `h_a`; 2022+ files leave it empty and use `home_away`
    side = s["h_a"].astype(object).where(s["h_a"].notna(), s.get("home_away"))
    s["is_home"] = side.astype(str).eq("h")
    assert s.groupby("season").is_home.mean().between(0.45, 0.6).all(), "home/away flag looks broken"
    s["is_goal"] = s["result"].isin(["Goal", "OwnGoal"])
    s["is_pen"] = s["situation"].eq("Penalty")
    s["is_og"] = s["result"].eq("OwnGoal")
    return s.sort_values(["match_id", "id"]).reset_index(drop=True)


def load_footballdata() -> pd.DataFrame:
    frames = []
    for lab, code in LEAGUES.values():
        for p in sorted((RAW / "footballdata").glob(f"{code}_*.csv")):
            d = pd.read_csv(p, encoding="latin-1", on_bad_lines="skip").dropna(subset=["HomeTeam"])
            d["league"] = lab
            frames.append(d)
    fd = pd.concat(frames, ignore_index=True)
    fd["date"] = pd.to_datetime(fd["Date"], dayfirst=True)

    def first(cols):  # first available bookmaker column, row-wise
        out = pd.Series(np.nan, index=fd.index)
        for c in cols:
            if c in fd:
                out = out.fillna(pd.to_numeric(fd[c], errors="coerce"))
        return out

    oh, od, oa = (first([f"PSC{x}", f"PS{x}", f"Avg{x}", f"BbAv{x}", f"B365{x}"]) for x in "HDA")
    inv = 1 / oh + 1 / od + 1 / oa  # remove bookmaker margin by normalising
    fd["p_home"], fd["p_away"] = 1 / oh / inv, 1 / oa / inv
    over = first(["PC>2.5", "P>2.5", "Avg>2.5", "BbAv>2.5", "B365>2.5"])
    under = first(["PC<2.5", "P<2.5", "Avg<2.5", "BbAv<2.5", "B365<2.5"])
    fd["p_over25"] = (1 / over) / (1 / over + 1 / under)
    keep = ["league", "date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "p_home", "p_away", "p_over25"]
    return fd[keep].rename(columns={"HomeTeam": "home", "AwayTeam": "away", "FTHG": "hg", "FTAG": "ag"})


STOP = {"fc", "cf", "afc", "ac", "as", "ssc", "sc", "sv", "vfb", "vfl", "tsg", "fsv", "club", "football", "calcio",
        "de", "us", "rc", "ogc", "sd", "ud", "cd", "rcd", "ca", "1", "1899", "1846", "1904", "1909", "04", "05", "e", "v"}


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return " ".join(t for t in re.split(r"[^a-z0-9]+", s) if t and t not in STOP)


def sim(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    r = SequenceMatcher(None, a, b).ratio()
    if a in b or b in a:
        r = max(r, 0.9)
    if set(a.split()) & set(b.split()):
        r = max(r, 0.75)
    return r


def link(left: pd.DataFrame, right: pd.DataFrame, lid: str, rid: str) -> pd.DataFrame:
    cols = ["league", "date", "home", "away", "hg", "ag"]
    m = left[cols + [lid]].merge(right[cols + [rid]], on=["league", "hg", "ag"], suffixes=("_l", "_r"))
    m = m[(m.date_l - m.date_r).abs() <= pd.Timedelta(days=1)].copy()
    m["s"] = [sim(a, b) + sim(c, d) for a, b, c, d in zip(m.home_l, m.home_r, m.away_l, m.away_r)]
    p1 = m.sort_values("s", ascending=False)
    p1 = p1[p1.s >= 1.0].drop_duplicates(lid).drop_duplicates(rid)
    names = pd.concat([p1[["league", "home_l", "home_r"]].set_axis(["league", "l", "r"], axis=1),
                       p1[["league", "away_l", "away_r"]].set_axis(["league", "l", "r"], axis=1)])
    nmap = names.groupby(["league", "l"]).r.agg(lambda x: x.value_counts().index[0])
    L = left[["league", "date", "home", "away", lid]].copy()
    L["home"] = [nmap.get((lg, h)) for lg, h in zip(L.league, L.home)]
    L["away"] = [nmap.get((lg, a)) for lg, a in zip(L.league, L.away)]
    m2 = L.merge(right[["league", "date", "home", "away", rid]], on=["league", "home", "away"], suffixes=("_l", "_r"))
    m2 = m2[(m2.date_l - m2.date_r).abs() <= pd.Timedelta(days=1)]
    out = m2[[lid, rid]].drop_duplicates(lid).drop_duplicates(rid)
    print(f"linked {len(out)}/{len(left)} matches to odds ({len(out) / len(left):.1%})")
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    s = load_understat()
    # own goals: pick the attribution that reproduces the official final score
    g, final = s[s.is_goal], s.groupby("match_id").home_goals.first()
    def agree(flip):
        side = np.where(g.is_og & flip, ~g.is_home, g.is_home)
        return (pd.Series(side, index=g.index).groupby(g.match_id).sum().reindex(final.index, fill_value=0) == final).mean()
    flip = agree(True) > agree(False)
    s["ben_home"] = np.where(s.is_og & flip, ~s.is_home, s.is_home)
    print(f"goals reproduce official home score in {max(agree(True), agree(False)):.2%} of matches")
    s[["match_id", "id", "league", "season", "minute", "xG", "is_home", "ben_home", "is_goal", "is_pen", "is_og",
       "home_team", "away_team"]].to_parquet(OUT / "shots.parquet", index=False)

    um = s.groupby("match_id").agg(league=("league", "first"), season=("season", "first"), date=("date", "first"),
                                   home=("home_team", "first"), away=("away_team", "first"),
                                   hg=("home_goals", "first"), ag=("away_goals", "first")).reset_index()
    fd = load_footballdata().reset_index().rename(columns={"index": "fd_id"})
    um = um.merge(link(um, fd, "match_id", "fd_id"), on="match_id").merge(
        fd[["fd_id", "p_home", "p_away", "p_over25"]], on="fd_id")
    rows = []
    for home in (1, 0):
        rows.append(pd.DataFrame({"match_id": um.match_id, "home": home, "league": um.league, "season": um.season,
                                  "p_win": um.p_home if home else um.p_away,
                                  "p_loss": um.p_away if home else um.p_home, "p_over25": um.p_over25}))
    pd.concat(rows).to_parquet(OUT / "match_odds.parquet", index=False)
    print(f"wrote {len(s):,} shots, {um.match_id.nunique():,} matches with odds")
