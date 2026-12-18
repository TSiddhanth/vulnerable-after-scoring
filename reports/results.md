# Are teams most vulnerable just after scoring?

19,821 matches (top-5 leagues, 2014-15 to 2024-25), 3,567,780 team-minutes. Baseline: a team concedes 1.29 non-penalty xG per 90 (0.0143/min).

## Headline: extra chances conceded in the minutes after scoring

Total over the window, vs minutes in other matches at the same score, game stage and pre-match odds. Minute 1 after a goal is mostly celebration and kick-off, so the fair test is minutes 2-10.

| window after the goal | extra opp npxG conceded (95% CI) | as % of normal rate | extra opp shots | extra goals conceded | scoring team's own npxG |
|---|---|---|---|---|---|
| minute 1 (dead time) | -0.0093 (-0.0097 to -0.0089) | -65% | -0.096 ± 0.002 | -0.0104 ± 0.0007 (-68%) | -0.0122 ± 0.0004 |
| minutes 2-5 | -0.0077 (-0.0089 to -0.0064) | -13% | -0.066 ± 0.008 | -0.0093 ± 0.0023 (-15%) | -0.0004 ± 0.0016 |
| minutes 6-10 | -0.0033 (-0.0048 to -0.0017) | -5% | -0.043 ± 0.009 | -0.0038 ± 0.0028 (-5%) | +0.0027 ± 0.0018 |
| **minutes 2-10** | -0.0109 (-0.0131 to -0.0088) | -8% | -0.108 ± 0.013 | -0.0131 ± 0.0038 (-9%) | +0.0024 ± 0.0025 |
| minutes 11-15 | -0.0023 (-0.0040 to -0.0007) | -3% | -0.027 ± 0.010 | -0.0027 ± 0.0030 (-3%) | +0.0012 ± 0.0019 |

## Just taken a one-goal lead (minutes 2-10 after scoring, per minute)

| situation | opp npxG per minute vs normal (95% CI) | as % | goals conceded per minute vs normal |
|---|---|---|---|
| goal put team 1 up | -0.00093 (-0.00130 to -0.00056) | -6% | -0.00167 ± 0.00067 (-11%) |
| any other goal | -0.00102 (-0.00136 to -0.00069) | -7% | -0.00093 ± 0.00060 (-6%) |

Goal minute itself (k=0) is excluded from the windows because shot order within a minute is ambiguous.

Minute-by-minute coefficients: `event_study.csv`.
## Robustness: before vs after VAR (per minute, vs normal)

Pre-VAR matches: 6,995; VAR matches: 12,826.

| window | opp npxG % change (95% CI) | goals conceded % change (95% CI) |
|---|---|---|
| m2_5_preVAR | -12% (-16 to -9) | -10% (-16 to -4) |
| m2_5_VAR | -10% (-13 to -8) | -14% (-19 to -10) |
| m6_10_preVAR | -4% (-8 to -1) | +5% (-1 to +11) |
| m6_10_VAR | -2% (-5 to +0) | -8% (-12 to -4) |

## Raw, no controls

In minutes 2-10 after scoring, opponents score at -11% and create -12% npxG vs the overall per-minute average. Raw and controlled comparisons point the same way.
