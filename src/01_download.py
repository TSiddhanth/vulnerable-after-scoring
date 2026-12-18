"""Download raw data from published bulk sources (no scraping). Re-running skips existing files.

- Understat shot-level xG: worldfootballR_data GitHub release `understat_shots` (.rds per league)
- football-data.co.uk: per-league-season CSVs (results and closing betting odds)
"""
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

UNDERSTAT = ["epl", "la_liga", "bundesliga", "serie_a", "ligue_1"]
UNDERSTAT_URL = "https://github.com/JaseZiv/worldfootballR_data/releases/download/understat_shots/{}_shot_data.rds"
FD_LEAGUES = ["E0", "SP1", "D1", "I1", "F1"]
FD_SEASONS = [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(2014, 2025)]  # 1415 .. 2425
FD_URL = "https://www.football-data.co.uk/mmz4281/{}/{}.csv"


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "research-pipeline"}) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    print("downloaded", dest.relative_to(ROOT))


if __name__ == "__main__":
    for lg in UNDERSTAT:
        fetch(UNDERSTAT_URL.format(lg), RAW / "understat" / f"{lg}.rds")
    for s in FD_SEASONS:
        for lg in FD_LEAGUES:
            fetch(FD_URL.format(s, lg), RAW / "footballdata" / f"{lg}_{s}.csv")
