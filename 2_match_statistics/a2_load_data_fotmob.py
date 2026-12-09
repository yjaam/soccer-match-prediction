#!/usr/bin/env python3
"""Supplement big-5 match data with SoccerData/Football-Data statistics.

This script reads the existing FBref-style CSV, merges bulk match-level features
by date and team code, adds missing canonical goals/statistics columns, and
writes the downstream-ready CSV used directly by b_id_matches.py.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
import soccerdata as sd
from soccerdata._common import BaseRequestsReader

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
CHECKPOINT_DIR = PROJECT_DIR / "scraperfc_data" / "checkpoints"
MATCHES_JSON_DIR = PROJECT_DIR / "scraperfc_data" / "matches_json_fotmob"
CHECKPOINT_FILE = CHECKPOINT_DIR / "fotmob_match_scraping_checkpoint.json"
SEASON_STATUS_FILE = CHECKPOINT_DIR / "fotmob_season_scrape_status.json"
OUTPUT_PATH = PROJECT_DIR / "data" / "big5_matches.csv"

LEAGUES = {
    "England Premier League": 47,
    "France Ligue 1": 53,
    "Germany Bundesliga": 54,
    "Italy Serie A": 55,
    "Spain La Liga": 87,
}

SEASONS = [
    "2014-2015", "2015-2016", "2016-2017", "2017-2018",
    "2018-2019", "2019-2020", "2020-2021", "2021-2022",
    "2022-2023", "2023-2024", "2024-2025", "2025-2026",
    "2026-2027",
]

EXPECTED_MATCHES = {
    "England Premier League": 380,
    "France Ligue 1": 380,
    "Germany Bundesliga": 306,
    "Italy Serie A": 380,
    "Spain La Liga": 380,
}

SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from team_name_mapping_FINAL import resolve_team_name_fuzzy  # noqa: E402


SOCCERDATA_LEAGUES = {
    "England Premier League": "ENG-Premier League",
    "France Ligue 1": "FRA-Ligue 1",
    "Germany Bundesliga": "GER-Bundesliga",
    "Italy Serie A": "ITA-Serie A",
    "Spain La Liga": "ESP-La Liga",
}

SOCCERDATA_RENAME = {
    "FTHG": "Home_goals",
    "FTAG": "Away_goals",
    "HS": "Home_shots",
    "AS": "Away_shots",
    "HST": "Home_shots_on_target",
    "AST": "Away_shots_on_target",
    "HC": "Home_corners",
    "AC": "Away_corners",
    "HF": "Home_fouls",
    "AF": "Away_fouls",
    "HY": "Home_cards_yellow",
    "AY": "Away_cards_yellow",
    "HR": "Home_cards_red",
    "AR": "Away_cards_red",
}


def clean_value(value):
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, str):
        value = value.strip()
        if not value or value.lower() == "nan":
            return None
        if "%" in value:
            try:
                return float(value.replace("%", ""))
            except ValueError:
                pass
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    try:
        numeric = float(str(value).replace(",", ""))
        return numeric
    except (TypeError, ValueError):
        return value


def slug(value: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")
    return value or "unknown"


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def lanus_fotmob_get_fixtures(client, league_id: int, season: str):
    season_param = season.replace("/", "%2F")
    path = f"fixtures?id={league_id}&season={season_param}"
    return client.fotmob_request(path).json()


def lanus_fotmob_get_match_details(client, match_id: str):
    return client.request_match_details(match_id).json()


def iter_dicts(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from iter_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_dicts(child)


def find_nested_value(obj, keys: Iterable[str]):
    wanted = {key.lower() for key in keys}
    for item in iter_dicts(obj):
        for key, value in item.items():
            if str(key).lower() in wanted:
                return value
    return None


def nested_name(obj) -> str | None:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        for key in ("name", "shortName", "displayName", "longName"):
            if obj.get(key):
                return str(obj[key])
    return None


def extract_team_names(fixture: dict, details: dict | None = None) -> tuple[str | None, str | None]:
    home = away = None

    for key in ("home", "homeTeam", "home_team"):
        if key in fixture:
            home = nested_name(fixture[key]) or (str(fixture[key]) if not isinstance(fixture[key], (dict, list)) else None)
            if home:
                break

    for key in ("away", "awayTeam", "away_team"):
        if key in fixture:
            away = nested_name(fixture[key]) or (str(fixture[key]) if not isinstance(fixture[key], (dict, list)) else None)
            if away:
                break

    if (not home or not away) and details:
        header = details.get("header", {})
        teams = header.get("teams", []) if isinstance(header, dict) else []
        if isinstance(teams, list) and len(teams) >= 2:
            home = home or nested_name(teams[0])
            away = away or nested_name(teams[1])

    if not home:
        home = find_nested_value(fixture, ["home_name", "homename", "homeTeamName"])
    if not away:
        away = find_nested_value(fixture, ["away_name", "awayname", "awayTeamName"])

    return (str(home).strip() if home else None, str(away).strip() if away else None)


def extract_match_id(fixture: dict) -> str | None:
    for key in ("id", "matchId", "match_id"):
        if key in fixture and fixture[key] is not None:
            return str(fixture[key])
    value = find_nested_value(fixture, ["id", "matchId", "match_id"])
    return str(value) if value is not None else None


def extract_match_date(fixture: dict, details: dict | None = None) -> pd.Timestamp:
    candidates = []
    for key in ("status_utcTime", "utcTime", "startTimeUTC", "startTime"):
        if fixture.get(key):
            candidates.append(fixture[key])

    if details:
        for item in iter_dicts(details):
            for key, value in item.items():
                if str(key).lower() in {"utctime", "starttimeutc", "starttime", "time"}:
                    candidates.append(value)

    for value in candidates:
        parsed = pd.to_datetime(value, errors="coerce", utc=True)
        if pd.notna(parsed):
            return parsed.tz_convert(None)
    return pd.NaT


def extract_score(fixture: dict, details: dict | None = None) -> tuple[int | None, int | None]:
    def parse_pair(obj):
        if not isinstance(obj, dict):
            return None, None
        for home_key in ("homeScore", "home_score", "homeGoals", "home_goals"):
            for away_key in ("awayScore", "away_score", "awayGoals", "away_goals"):
                if obj.get(home_key) is not None and obj.get(away_key) is not None:
                    try:
                        return int(obj[home_key]), int(obj[away_key])
                    except (TypeError, ValueError):
                        pass

        score = obj.get("scoreStr") or obj.get("score") or obj.get("result")
        if isinstance(score, str):
            match = re.findall(r"\d+", score)
            if len(match) >= 2:
                return int(match[0]), int(match[1])
        return None, None

    for obj in (fixture, fixture.get("status"), details, details.get("header") if isinstance(details, dict) else None):
        home, away = parse_pair(obj)
        if home is not None:
            return home, away
    return None, None


def extract_fixtures(payload) -> list[dict]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]

    if isinstance(payload, dict):
        for key in ("matches", "allMatches", "fixtures"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
            if isinstance(value, dict):
                nested = extract_fixtures(value)
                if nested:
                    return nested

        candidates = []
        for item in payload.values():
            if isinstance(item, list):
                candidates.extend(item)
            elif isinstance(item, dict):
                nested = extract_fixtures(item)
                candidates.extend(nested)
        return [item for item in candidates if isinstance(item, dict)]

    return []


def flatten_primitive(value, prefix: str, output: dict, depth: int = 0, max_depth: int = 5):
    if depth > max_depth:
        return
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}_{slug(str(key))}" if prefix else slug(str(key))
            flatten_primitive(child, child_prefix, output, depth + 1, max_depth)
    elif isinstance(value, list):
        if all(isinstance(item, (str, int, float, bool, type(None))) for item in value):
            output[prefix] = json.dumps(value, ensure_ascii=False)
    elif value is not None:
        output[prefix] = clean_value(value)


def extract_match_stats(row: dict, details: dict) -> None:
    content = details.get("content", {}) if isinstance(details, dict) else {}
    stats_container = content.get("stats", {}) if isinstance(content, dict) else {}
    periods = stats_container.get("Periods", {}) if isinstance(stats_container, dict) else {}

    all_stats = periods.get("All", {}) if isinstance(periods, dict) else {}
    stat_groups = all_stats.get("stats", []) if isinstance(all_stats, dict) else []

    if not isinstance(stat_groups, list):
        stat_groups = []

    for group in stat_groups:
        if not isinstance(group, dict):
            continue
        title = str(group.get("title") or "unknown")
        values = group.get("stats")
        if not isinstance(values, list) or len(values) < 2:
            continue
        suffix = slug(title)
        row[f"Home_Fotmob_{suffix}"] = clean_value(values[0])
        row[f"Away_Fotmob_{suffix}"] = clean_value(values[1])

    if isinstance(periods, dict):
        for period_name, period_data in periods.items():
            groups = period_data.get("stats", []) if isinstance(period_data, dict) else []
            for group in groups if isinstance(groups, list) else []:
                if not isinstance(group, dict):
                    continue
                values = group.get("stats")
                if isinstance(values, list) and len(values) >= 2:
                    prefix = slug(str(period_name))
                    suffix = slug(str(group.get("title") or "unknown"))
                    row[f"Home_Fotmob_{prefix}_{suffix}"] = clean_value(values[0])
                    row[f"Away_Fotmob_{prefix}_{suffix}"] = clean_value(values[1])

    # Shot map aggregates and per-shot detail.
    shotmap = content.get("shotmap", {}) if isinstance(content, dict) else {}
    shots = shotmap.get("shots", []) if isinstance(shotmap, dict) else []
    if isinstance(shots, list):
        row["Fotmob_shots_count"] = len(shots)
        for side_key in ("home", "away"):
            side_shots = []
            for shot in shots:
                if isinstance(shot, dict):
                    team = str(shot.get("teamId") or shot.get("teamName") or "").lower()
                    if team == side_key:
                        side_shots.append(shot)

            if not side_shots:
                team_name = row.get("home_team") if side_key == "home" else row.get("away_team")
                if team_name:
                    for shot in shots:
                        if isinstance(shot, dict) and str(shot.get("teamName") or "").lower() == str(team_name).lower():
                            side_shots.append(shot)

            side = "Home" if side_key == "home" else "Away"
            row[f"{side}_Fotmob_shotmap_shots_count"] = len(side_shots)
            for metric in ("expectedGoals", "expectedGoalsOnTarget"):
                values = [clean_value(s.get(metric)) for s in side_shots if isinstance(s, dict) and s.get(metric) is not None]
                numeric = pd.to_numeric(pd.Series(values), errors="coerce")
                row[f"{side}_Fotmob_{slug(metric)}"] = float(numeric.sum()) if numeric.notna().any() else 0.0

        row["Fotmob_shots_json"] = json.dumps(shots, ensure_ascii=False)


def extract_details_row(details: dict) -> dict:
    flattened = {}
    flatten_primitive(details, "Fotmob", flattened)

    # Keep only scalar/list fields that can be meaningfully used in this pipeline.
    numeric_flat = {}
    for key, value in flattened.items():
        if key in {"Fotmob_shots_json"}:
            continue
        numeric_flat[key] = clean_value(value)
    return numeric_flat


def synthetic_url(match_id: str, home: str, away: str, date: pd.Timestamp) -> str:
    date_token = date.strftime("%B-%d-%Y") if pd.notna(date) else "Unknown-00-0000"
    slug_name = re.sub(r"[^A-Za-z0-9]+", "-", f"{home}-{away}").strip("-")
    return f"https://www.fotmob.com/matches/{slug_name}-{match_id}/{date_token}/"


def season_finished(season: str) -> bool:
    try:
        end_year = int(season.split("-")[1])
        return datetime.now() > datetime(end_year, 7, 1)
    except (ValueError, IndexError):
        return False


def extract_match_row(client, fixture: dict, league: str, season: str) -> dict:
    match_id = extract_match_id(fixture)
    if not match_id:
        return {}

    details = lanus_fotmob_get_match_details(client, match_id)
    home, away = extract_team_names(fixture, details)
    date = extract_match_date(fixture, details)

    row = {
        "league": league,
        "season": season,
        "url": synthetic_url(match_id, home or "Home", away or "Away", date),
        "match_id": match_id,
        "home_team": home,
        "away_team": away,
    }

    home_goals, away_goals = extract_score(fixture, details)
    row["Home_goals"] = home_goals
    row["Away_goals"] = away_goals

    extract_match_stats(row, details)

    # Add numeric scalar fields from the full FotMob payload. Nested dictionaries
    # are flattened, while nested lists remain JSON strings and are ignored by
    # numeric feature conversion downstream.
    details_flat = extract_details_row(details)
    for key, value in details_flat.items():
        numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.notna(numeric):
            row[key] = float(numeric)

    return row


def standard_session(self, headers=None):
    session = requests.Session()
    if headers:
        session.headers.update(headers)
    if self.proxy():
        session.proxies.update(self.proxy())
    return session


MONTH_PATTERN = re.compile(
    r"(January|February|March|April|May|June|July|August|September|October|November|December)-([0-9]{1,2})-([0-9]{4})",
    flags=re.IGNORECASE,
)


def extract_url_date(url_value) -> pd.Timestamp:
    if pd.isna(url_value):
        return pd.NaT
    match = MONTH_PATTERN.search(str(url_value))
    if not match:
        return pd.NaT
    return pd.to_datetime(match.group(0), format="%B-%d-%Y", errors="coerce")


def normalize_season(season) -> str:
    text = str(season)
    if re.fullmatch(r"\d{4}-\d{4}", text):
        return text
    if re.fullmatch(r"\d{4}/\d{4}", text):
        return text.replace("/", "-")
    match = re.fullmatch(r"(\d{2})(\d{2})", text)
    if match:
        start = int(match.group(1))
        end = int(match.group(2))
        start_year = 2000 + start
        end_year = 2000 + end
        return f"{start_year}-{end_year}"
    return text


def resolve_code(name):
    if pd.isna(name):
        return None
    code = resolve_team_name_fuzzy(str(name).strip())
    return str(code).strip().upper() if code else None


def add_match_key(frame: pd.DataFrame, date_column: str = "match_date") -> pd.Series:
    keys = []
    for _, row in frame.iterrows():
        date = row.get(date_column, pd.NaT)
        home_code = row.get("_home_code")
        away_code = row.get("_away_code")
        if pd.isna(date) or not home_code or not away_code:
            keys.append(None)
        else:
            date_text = pd.Timestamp(date).strftime("%Y%m%d")
            keys.append(f"{date_text}_{home_code}_{away_code}")
    return pd.Series(keys, index=frame.index)


def load_soccerdata_matches(leagues: list[str], seasons: list[str], limit: int | None = None) -> pd.DataFrame:
    BaseRequestsReader._init_session = standard_session

    soccer_leagues = [SOCCERDATA_LEAGUES[name] for name in leagues]
    soccer_seasons = [season.replace("-", "/") for season in seasons]

    match_history = sd.MatchHistory(leagues=soccer_leagues, seasons=soccer_seasons)
    raw = match_history.read_games()
    frame = raw.reset_index()

    available = ["league", "season", "date", "home_team", "away_team"] + [
        column for column in SOCCERDATA_RENAME if column in frame.columns
    ]
    frame = frame[available].copy()

    frame["season"] = frame["season"].map(normalize_season)
    frame["match_date"] = pd.to_datetime(frame["date"], errors="coerce")

    league_reverse = {value: key for key, value in SOCCERDATA_LEAGUES.items()}
    frame["league"] = frame["league"].map(league_reverse).fillna(frame["league"])

    for source, target in SOCCERDATA_RENAME.items():
        if source in frame.columns:
            frame[target] = pd.to_numeric(frame[source], errors="coerce")

    if limit is not None:
        frame = frame.groupby(["league", "season"], sort=False).head(limit).reset_index(drop=True)

    json_dir = PROJECT_DIR / "scraperfc_data" / "matches_json_soccerdata"
    json_dir.mkdir(parents=True, exist_ok=True)

    for _, row in frame.iterrows():
        home_code = resolve_code(row["home_team"])
        away_code = resolve_code(row["away_team"])
        date = row["match_date"]
        if pd.notna(date) and home_code and away_code:
            game_id = f"{date.strftime('%Y%m%d')}_{home_code}_{away_code}"
        else:
            game_id = f"bulk_{row.name}"
        (json_dir / f"{game_id}.json").write_text(
            json.dumps(row.to_dict(), ensure_ascii=False, default=str),
            encoding="utf-8",
        )

    return frame


def merge_existing_with_soccerdata(base: pd.DataFrame, bulk: pd.DataFrame) -> pd.DataFrame:
    base = base.copy()

    if "match_date" not in base.columns:
        base["match_date"] = base["url"].map(extract_url_date) if "url" in base else pd.NaT
    else:
        base["match_date"] = pd.to_datetime(base["match_date"], errors="coerce")

    base["_home_code"] = base["home_team"].map(resolve_code)
    base["_away_code"] = base["away_team"].map(resolve_code)
    base["_merge_key"] = add_match_key(base)

    bulk = bulk.copy()
    bulk["_home_code"] = bulk["home_team"].map(resolve_code)
    bulk["_away_code"] = bulk["away_team"].map(resolve_code)
    bulk["_merge_key"] = add_match_key(bulk)

    bulk_lookup = {
        key: row
        for key, row in bulk.dropna(subset=["_merge_key"]).set_index("_merge_key").iterrows()
    }

    for column in SOCCERDATA_RENAME.values():
        if column not in base.columns:
            base[column] = pd.NA

    for index, row in base.iterrows():
        bulk_row = bulk_lookup.get(row["_merge_key"])
        if bulk_row is None:
            continue
        for column in SOCCERDATA_RENAME.values():
            if pd.isna(base.at[index, column]) and column in bulk_row.index:
                base.at[index, column] = bulk_row[column]

    existing_keys = set(base["_merge_key"].dropna())
    bulk_only = bulk.loc[~bulk["_merge_key"].isin(existing_keys)].copy()

    if not bulk_only.empty:
        additions = []
        for _, row in bulk_only.iterrows():
            date = row["match_date"]
            home = row["home_team"]
            away = row["away_team"]
            date_token = date.strftime("%B-%d-%Y") if pd.notna(date) else "Unknown-00-0000"
            slug_name = re.sub(r"[^A-Za-z0-9]+", "-", f"{home}-{away}").strip("-")
            url = f"https://football-data.co.uk/matches/{slug_name}-{date_token}/"
            match_id = row["_merge_key"] or f"bulk_{len(additions)}"

            addition = {
                "league": row["league"],
                "season": row["season"],
                "url": url,
                "match_id": match_id,
                "home_team": home,
                "away_team": away,
            }
            for column in SOCCERDATA_RENAME.values():
                addition[column] = row.get(column)
            additions.append(addition)

        base = pd.concat([base, pd.DataFrame(additions)], ignore_index=True)

    drop_columns = {
        "match_date", "_home_code", "_away_code", "_merge_key", "date",
        *SOCCERDATA_RENAME.keys(),
    }
    base = base.drop(columns=[column for column in drop_columns if column in base.columns])

    for column in base.columns:
        if column not in {"league", "season", "url", "match_id", "home_team", "away_team"}:
            base[column] = pd.to_numeric(base[column], errors="coerce")

    return base.drop_duplicates(subset=["match_id"], keep="last")


def main_soccerdata() -> None:
    parser = argparse.ArgumentParser(description="Supplement FBref match data with Football-Data/SoccerData")
    parser.add_argument("--test", action="store_true", help="Load only EPL 2023-2024")
    parser.add_argument("--limit", type=int, default=None, help="Maximum bulk matches per league-season")
    args = parser.parse_args()

    test_mode = args.test
    leagues = ["England Premier League"] if test_mode else list(SOCCERDATA_LEAGUES)
    seasons = ["2023-2024"] if test_mode else [
        "2014-2015", "2015-2016", "2016-2017", "2017-2018",
        "2018-2019", "2019-2020", "2020-2021", "2021-2022",
        "2022-2023", "2023-2024", "2024-2025",
    ]

    output_path = PROJECT_DIR / "data" / ("big5_matches_TEST.csv" if test_mode else "big5_matches.csv")

    print("=" * 60)
    print("TEST MODE" if test_mode else "PRODUCTION MODE")

    bulk = load_soccerdata_matches(leagues, seasons, args.limit)
    print(f"Loaded {len(bulk)} SoccerData matches with {len(bulk.columns)} columns")

    base_path = PROJECT_DIR / "data" / ("big5_matches_TEST.csv" if test_mode else "big5_matches.csv")
    if test_mode:
        base_path = PROJECT_DIR / "data" / "big5_matches.csv"

    if base_path.exists():
        base = pd.read_csv(base_path, low_memory=False)
        if test_mode:
            base = base[(base["league"] == "England Premier League") & (base["season"] == "2023-2024")].copy()
    else:
        base = pd.DataFrame()

    combined = merge_existing_with_soccerdata(base, bulk)

    combined.to_csv(output_path, index=False)

    json_dir = PROJECT_DIR / "scraperfc_data" / "matches_json_soccerdata"
    json_dir.mkdir(parents=True, exist_ok=True)
    for _, row in combined.iterrows():
        match_id = str(row.get("match_id", ""))
        if not match_id:
            continue
        safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", match_id)
        (json_dir / f"{safe_id}.json").write_text(
            json.dumps(row.to_dict(), ensure_ascii=False, default=str),
            encoding="utf-8",
        )

    print("=" * 60)
    print(f"Total in file: {len(combined)}")
    print(f"Columns: {len(combined.columns)}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main_soccerdata()
