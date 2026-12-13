"""Read one player's statistics from a CSV file for the Predict page."""
from __future__ import annotations

import csv
import re
from pathlib import Path

import pandas as pd

from .models import position_name

TRUTH_COLUMNS = ("class", "position", "label", "role", "target")
POSITIONS = {"attacker": "Attacker", "forward": "Attacker", "att": "Attacker", "fw": "Attacker",
             "midfielder": "Midfielder", "mid": "Midfielder", "mf": "Midfielder",
             "defender": "Defender", "def": "Defender", "df": "Defender",
             "goalkeeper": "Goalkeeper", "gk": "Goalkeeper", "keeper": "Goalkeeper"}


def _key(name: object) -> str:
    """'Minutes/Match', 'minutes per match' and 'MINUTES_MATCH' all become 'minutesmatch'."""
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\bper\b", "", str(name).lower()))


def read_player(path: str | Path, features: list[str], aliases: dict[str, str]) -> tuple[dict[str, float], str | None, int]:
    """First player in the file: ({feature: value}, actual position or None, number of rows).

    Columns may use the dataset names ('Minutes/Match') or the form names ('Minutes'), in any case.
    Raises ValueError with a message for the user when the file cannot be used.
    """
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            head = handle.read(4096)
        try:
            sep = csv.Sniffer().sniff(head, delimiters=",;\t").delimiter
        except csv.Error:          # e.g. a single column: nothing to detect
            sep = ","
        table = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"Could not read the file: {exc}") from exc
    if table.empty:
        raise ValueError("The file has no player rows.")

    columns = {_key(c): c for c in table.columns}
    found, missing = {}, []
    for feature in features:
        column = columns.get(_key(feature)) or columns.get(_key(aliases.get(feature, feature)))
        if column is None:
            missing.append(feature)
        else:
            found[feature] = column
    if missing:
        raise ValueError("Missing column" + ("s" if len(missing) > 1 else "") + ": " + ", ".join(missing))

    row = table.iloc[0]
    values = {}
    for feature, column in found.items():
        try:
            values[feature] = float(str(row[column]).replace(",", "."))
        except ValueError:
            raise ValueError(f"{feature} is not a number: {row[column]!r}") from None

    truth = None
    truth_column = next((columns[k] for k in TRUTH_COLUMNS if k in columns), None)
    if truth_column is not None and pd.notna(row[truth_column]):
        text = position_name(row[truth_column])                 # dataset codes 0-3 -> names
        truth = POSITIONS.get(text.strip().lower(), text if text in POSITIONS.values() else None)
    return values, truth, len(table)
