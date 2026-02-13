"""
NFL Power Rankings Grapher
- Parses your Samsung Notes-exported TXT (the format you shared)
- Builds a (week, team, rank) table
- Plots rank (Y) vs week (X) with one line per team
- Inverts Y so Rank 1 is at the top
- Optionally adds team logos at the *last week point* for each team (recommended)
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import matplotlib.pyplot as plt

# Optional logo support (safe fallback if not installed / download fails)
LOGOS_ENABLED = True
try:
    import requests
    from PIL import Image
    from io import BytesIO
    from matplotlib.offsetbox import OffsetImage, AnnotationBbox
except Exception:
    LOGOS_ENABLED = False


# -----------------------------
# 1) Week header parsing helpers
# -----------------------------
WEEK_WORD_TO_NUM: Dict[str, int] = {
    "ONE": 1, "TWO": 2, "THREE": 3, "FOUR": 4, "FIVE": 5, "SIX": 6,
    "SEVEN": 7, "EIGHT": 8, "NINE": 9, "TEN": 10, "ELEVEN": 11, "TWELVE": 12,
    "THIRTEEN": 13, "FOURTEEN": 14, "FIFTEEN": 15, "SIXTEEN": 16,
    "SEVENTEEN": 17, "EIGHTEEN": 18, "NINETEEN": 19, "TWENTY": 20,
}

WEEK_HEADER_RE = re.compile(r"^\s*Week\s+(.+?)\s*$", re.IGNORECASE)


def parse_week_header(line: str) -> int | None:
    """
    Accepts:
      - "Week One", "Week Ten", ...
      - "Week 1", "Week 10", ...
    Returns week number or None if not a week header.
    """
    m = WEEK_HEADER_RE.match(line)
    if not m:
        return None

    token = m.group(1).strip()

    # Numeric week?
    if token.isdigit():
        return int(token)

    # Word week (e.g., "One", "Seventeen", etc.)
    key = token.upper().replace("-", " ").strip()
    # Handle multi-word like "Twenty One" if you ever add it:
    parts = key.split()
    if len(parts) == 1:
        return WEEK_WORD_TO_NUM.get(parts[0])
    if len(parts) == 2 and parts[0] == "TWENTY":
        base = WEEK_WORD_TO_NUM.get(parts[0], 0)
        add = WEEK_WORD_TO_NUM.get(parts[1], 0)
        return base + add if base and add else None

    return None


# -----------------------------
# 2) Ranking line parsing
# -----------------------------
RANK_LINE_RE = re.compile(r"^\s*(\d{1,2})\.\s*(.+?)\s*$")


def parse_rank_line(line: str) -> Tuple[int, str] | None:
    """
    Parses lines like:
      "5. Chiefs(-3)"
      "1. Eagles"
    Returns (rank, team_name) or None if not a ranking line.
    """
    m = RANK_LINE_RE.match(line)
    if not m:
        return None

    rank = int(m.group(1))
    rest = m.group(2).strip()

    # Remove movement parentheses if present: "Chiefs(-3)" -> "Chiefs"
    team = rest.split("(")[0].strip()

    return rank, team


# -----------------------------
# 3) Logos (optional)
# -----------------------------
# ESPN logo CDN pattern (commonly used). If ESPN ever changes URLs, you can swap this.
# Example: https://a.espncdn.com/i/teamlogos/nfl/500/chi.png
TEAM_TO_ABBR: Dict[str, str] = {
    "Cardinals": "ari",
    "Falcons": "atl",
    "Ravens": "bal",
    "Bills": "buf",
    "Panthers": "car",
    "Bears": "chi",
    "Bengals": "cin",
    "Browns": "cle",
    "Cowboys": "dal",
    "Broncos": "den",
    "Lions": "det",
    "Packers": "gb",
    "Texans": "hou",
    "Colts": "ind",
    "Jaguars": "jax",
    "Chiefs": "kc",
    "Chargers": "lac",
    "Rams": "lar",
    "Raiders": "lv",
    "Dolphins": "mia",
    "Vikings": "min",
    "Patriots": "ne",
    "Saints": "no",
    "Giants": "nyg",
    "Jets": "nyj",
    "Eagles": "phi",
    "Steelers": "pit",
    "49ers": "sf",
    "Seahawks": "sea",
    "Buccaneers": "tb",
    "Titans": "ten",
    "Commanders": "wsh",
}

def logo_url_for_team(team: str) -> str | None:
    abbr = TEAM_TO_ABBR.get(team)
    if not abbr:
        return None
    return f"https://a.espncdn.com/i/teamlogos/nfl/500/{abbr}.png"


def fetch_logo_image(team: str, cache_dir: Path) -> Image.Image | None:
    """
    Downloads (and caches) a team logo. Returns PIL Image or None.
    """
    if not LOGOS_ENABLED:
        return None

    url = logo_url_for_team(team)
    if not url:
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{TEAM_TO_ABBR[team]}.png"

    try:
        if cache_path.exists():
            return Image.open(cache_path).convert("RGBA")

        r = requests.get(url, timeout=10)
        r.raise_for_status()
        img = Image.open(BytesIO(r.content)).convert("RGBA")
        img.save(cache_path)
        return img
    except Exception:
        return None


# -----------------------------
# 4) Main parsing + plotting
# -----------------------------
@dataclass
class ParsedData:
    df: pd.DataFrame  # columns: week, team, rank


def parse_power_rankings_txt(txt_path: Path) -> ParsedData:
    lines = txt_path.read_text(encoding="utf-8", errors="replace").splitlines()

    current_week: int | None = None
    rows: List[Dict[str, object]] = []

    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        week = parse_week_header(line)
        if week is not None:
            current_week = week
            continue

        parsed = parse_rank_line(line)
        if parsed and current_week is not None:
            rank, team = parsed
            rows.append({"week": current_week, "team": team, "rank": rank})

    if not rows:
        raise ValueError("No rankings found. Check the TXT format and headers.")

    df = pd.DataFrame(rows)

    # Basic validation
    # Expect 32 teams per week (NFL) — warn (don’t hard fail) if not.
    counts = df.groupby("week")["team"].count().sort_index()
    bad_weeks = counts[counts != 32]
    if not bad_weeks.empty:
        print("WARNING: Some weeks do not have 32 entries:")
        print(bad_weeks.to_string())

    return ParsedData(df=df)



def plot_rankings(
    df: pd.DataFrame,
    title: str = "NFL Power Rankings (Your Weekly List)",
    add_logos: bool = True,
    logos_at: str = "end",  # "end" (recommended) or "all" (very busy)
    save_path: Path | None = None,
) -> None:
    # Pivot to matrix: index=week, columns=team, values=rank
    pivot = df.pivot_table(index="week", columns="team", values="rank", aggfunc="min")
    pivot = pivot.sort_index()

    weeks = pivot.index.tolist()
    teams = list(pivot.columns)

    fig, ax = plt.subplots(figsize=(14, 9))

    # Plot one line per team
    for team in teams:
        y = pivot[team].values
        ax.plot(weeks, y, linewidth=1)

    ax.set_title(title)
    ax.set_xlabel("Week")
    ax.set_ylabel("Rank (1 = best)")
    ax.set_xticks(weeks)
    ax.set_yticks(range(1, 33))
    ax.set_ylim(32.5, 0.5)  # invert y-axis (Rank 1 at top)
    ax.grid(True, linewidth=0.5, alpha=0.4)

    # Optional: add logos
    if add_logos and LOGOS_ENABLED:
        cache_dir = Path(".logo_cache")

        if logos_at.lower() == "end":
            # Add one logo at each team’s last available week point
            for team in teams:
                # Find last non-NaN point
                series = pivot[team].dropna()
                if series.empty:
                    continue
                x_last = int(series.index.max())
                y_last = float(series.loc[x_last])

                img = fetch_logo_image(team, cache_dir)
                if img is None:
                    continue
                
                zoom = 0.0095 if team == "Jets" else 0.06
                oi = OffsetImage(img, zoom=zoom)  # tweak zoom as you like
                ab = AnnotationBbox(oi, (x_last, y_last), frameon=False, box_alignment=(0.5, 0.5))
                ax.add_artist(ab)

        elif logos_at.lower() == "all":
            # Adds logos at every point (VERY busy with 32 teams x 19 weeks)
            for team in teams:
                img = fetch_logo_image(team, cache_dir)
                if img is None:
                    continue
                oi = OffsetImage(img, zoom=0.05)
                for week, rank in pivot[team].dropna().items():
                    ab = AnnotationBbox(oi, (int(week), float(rank)), frameon=False)
                    ax.add_artist(ab)

    # Legend with 32 teams is usually too big; prefer logos/end labels.
    # If you really want the legend, uncomment:
    # ax.legend(teams, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300)
        print(f"Saved chart to: {save_path}")

    plt.show()


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python nfl_power_rankings_plot.py <path_to_txt> [output_png_path_optional]")
        sys.exit(1)

    txt_path = Path(sys.argv[1]).expanduser().resolve()
    out_path = Path(sys.argv[2]).expanduser().resolve() if len(sys.argv) >= 3 else None

    parsed = parse_power_rankings_txt(txt_path)

    # Flip this to False if you don’t want any logo downloading/caching
    add_logos = True

    plot_rankings(
        parsed.df,
        title="NFL Power Rankings (Weekly)",
        add_logos=add_logos,
        logos_at="end",      # "end" recommended
        save_path=out_path,  # e.g., "rankings.png"
    )


if __name__ == "__main__":
    main()
