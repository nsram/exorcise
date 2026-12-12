"""Terminal interface. Python and CLI calls share option validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ._version import __version__
from .itemanal import read_key
from .registry import DEFAULT_FLAG_MODE, FLAG_MODES, describe, methods
from .reports import items_report
from .screening import screen
from .serialization import to_jsonable


def _read_any(path: Path, id_column: str | None) -> pd.DataFrame:
    label = id_column or "id"
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix.lower() == ".json":
        df = pd.read_json(path, dtype={label: str})
    else:
        df = pd.read_csv(path, dtype={label: "string"})
    if id_column is not None and id_column not in df:
        raise ValueError(f"Missing ID column {label!r}")
    if label in df:
        if df[label].isna().any() or df[label].duplicated().any():
            raise ValueError("Respondent IDs must be unique and nonmissing")
        df = df.set_index(label)
    return df


def _parse_key(value):
    if value is None:
        return None
    if set(value) <= set("01, "):
        return [int(t) for t in value.replace(",", " ").split()]
    return read_key(value)


def _options(values):
    options = {}
    for entry in values:
        name, sep, value = entry.partition("=")
        name, value = name.strip(), value.strip()
        if not sep or not name or not value or name in options:
            raise ValueError(f"Expected unique name=value options, got {entry!r}")
        if name in {
            "group",
            "key",
            "items",
            "methods",
            "agree",
            "scale",
            "flag_mode",
            "flag_full_grid_identical",
            "df",
        }:
            raise ValueError(f"Use the dedicated argument for {name}")
        try:
            options[name] = json.loads(value)
        except json.JSONDecodeError:
            options[name] = value
    return options


def _parser():
    parser = argparse.ArgumentParser(
        prog="exorcise", description="Screen raw survey responses and analyze items."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("methods", help="list methods").add_argument(
        "name", nargs="?", help="describe one method"
    )
    for name, help_text in (("screen", "score respondents"), ("items-report", "analyze items")):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--data", type=Path, required=True, help="CSV, JSON or Parquet")
        cmd.add_argument(
            "--items", required=True, help="comma-separated names in questionnaire order"
        )
        code = cmd.add_mutually_exclusive_group()
        code.add_argument("--key", help="key file or 1,0,1 where 0 reverses an item")
        code.add_argument("--reverse", help="comma-separated names of items to reverse")
        cmd.add_argument("--scale", default="1,4", help="minimum,maximum (default 1,4)")
        cmd.add_argument("--id", help="unique respondent ID (uses id when present)")
        cmd.add_argument(
            "--out", type=Path, help="JSON file or CSV for screen (default stdout JSON)"
        )
        if name == "screen":
            cmd.add_argument("--methods", default="all", help="comma-separated names or all")
            cmd.add_argument("--group", help="group for profiles and Mahalanobis distances")
            cmd.add_argument("--agree", default="high", choices=["high", "low"])
            cmd.add_argument("--flag-mode", default=DEFAULT_FLAG_MODE, choices=FLAG_MODES)
            cmd.add_argument(
                "--cutoff", action="append", default=[], help="name=value, e.g. confidence=0.99"
            )
            cmd.add_argument(
                "--flag-full-grid-identical",
                action="store_true",
                help="include identical complete rows in ier run and variability flags",
            )
        else:
            cmd.add_argument(
                "--beta", action="store_true", help="include experimental information beta"
            )
            cmd.add_argument(
                "--no-matrix", action="store_true", help="with --beta, omit the information matrix"
            )
    return parser


def _run(a):
    if a.cmd == "methods":
        return describe(a.name) if a.name else methods()
    if a.out and a.out.resolve() == a.data.resolve():
        raise ValueError("Input and output paths must be different")
    df = _read_any(a.data, a.id)
    items = [t.strip() for t in a.items.split(",")]
    key = _parse_key(a.key)
    if a.reverse is not None:
        reverse = [t.strip() for t in a.reverse.split(",")]
        if len(set(reverse)) != len(reverse) or set(reverse) - set(items):
            raise ValueError("--reverse expects unique names from --items")
        key = [int(name not in reverse) for name in items]
    scale = tuple(float(v) for v in a.scale.split(","))
    if a.cmd == "items-report":
        return items_report(
            df, items, key, scale, include_beta=a.beta, return_information=not a.no_matrix
        )
    chosen = "all" if a.methods == "all" else [m.strip() for m in a.methods.split(",")]
    return screen(
        df,
        items,
        key,
        scale,
        methods=chosen,
        group=a.group,
        agree=a.agree,
        flag_mode=a.flag_mode,
        flag_full_grid_identical=a.flag_full_grid_identical,
        **_options(a.cutoff),
    )


def main(argv=None):
    """Run the command and return its process status."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        output = _run(args)
        path = getattr(args, "out", None)
        if path and path.suffix.lower() == ".csv" and args.cmd == "screen":
            output.to_csv(path)
        else:
            if path and path.suffix.lower() != ".json":
                raise ValueError("Expected a .json file. Only screen also supports .csv")
            text = json.dumps(to_jsonable(output), allow_nan=False, indent=2) + "\n"
            if path:
                path.write_text(text, encoding="utf-8")
            else:
                print(text, end="")
    except (ValueError, TypeError, KeyError, ImportError, OSError) as error:
        parser.error(str(error))
    return 0
