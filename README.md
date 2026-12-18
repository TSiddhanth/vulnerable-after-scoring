# Are teams most vulnerable just after they score?

Commentators say it every weekend. This project tests it on 19,821 matches from Europe's top five leagues, 2014-15 to 2024-25, using shot-level xG from Understat.

**Answer: no, it's the opposite.** In minutes 2–10 after scoring, a team concedes **8% less chance quality** (non-penalty xG) and **9% fewer goals** than in comparable minutes. Comparable means:
- the same score;
- the same stage of the game;
- similar pre-match odds;
- the same venue (home or away) and league.

The dip is largest straight after the goal (−13% in minutes 2–5) and fades to normal by about minute 15.

![chart](figures/fig_after_scoring.png)

| minutes after scoring | opponent chance quality (npxG) vs normal | goals conceded vs normal |
|---|---|---|
| 1 (celebration / kick-off) | −65% | −68% |
| 2–5 | −13% | −15% |
| 6–10 | −5% | −5% |
| 11–15 | −3% | −3% |

## Checks

- **Not VAR stoppages.** The minutes 2–5 effect is the same in pre-VAR seasons (−12% npxG, −10% goals) as in VAR seasons (−10%, −14%).
- **Not a "taking the lead" story.** Goals that put a team 1 up show the same pattern (−6% npxG, −11% goals) as any other goal.
- **The raw data agrees.** With no controls at all, opponents score 11% less often in minutes 2–10 after a goal.
- **The scoring team doesn't sit back.** Its own chance creation is normal after scoring. The team that just conceded is the one that goes quiet.

## Method notes

- **Unit and comparison.** The unit is a team in a given minute of a match. Each one is compared with minutes in other matches that match on score, game stage, pre-match odds, venue and league. Standard errors are clustered by match.
- **The goal minute itself is left out.** Shot order within a minute is ambiguous, and a "scored this minute" dummy would contain the outcome itself.
- **A trap to avoid.** Match fixed effects cannot be combined with score-state controls. Every score state ends in a goal, and the post-goal window always sits at the start of a state, so goals look mechanically rare after scoring. An earlier version of this analysis fell into that trap and got −80%.
- **First-half stoppage time.** Understat records it as minutes 45–48. Halves are separated by detecting where the minute count drops, and post-goal windows never cross half-time.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/01_download.py   # Understat + football-data.co.uk bulk files
.venv/bin/python src/02_build.py      # shots + linked pre-match odds
.venv/bin/python src/03_analysis.py   # -> reports/results.md, figures/fig_after_scoring.png
```


Full tables: [reports/results.md](reports/results.md). Minute-by-minute coefficients: [reports/event_study.csv](reports/event_study.csv).

## Data sources and terms
| Source | Used for | Terms |
|---|---|---|
| Understat shot xG via [worldfootballR_data](https://github.com/JaseZiv/worldfootballR_data) | Shot minutes, xG | © Understat; research use; raw data not redistributed here |
| [football-data.co.uk](https://www.football-data.co.uk) | Closing betting odds | Free CSVs |

Matches are linked across the two sources by league, date, score and fuzzy team names (99.97% linked). Raw and processed data are git-ignored; the pipeline rebuilds them in a few minutes. Code is MIT-licensed.
