"""After a pull (from_srv01.sh), is every file a shift's records name here? Run here, on the records copied back.

    python3 tools/check_pull.py data/srv01/2027-01-10_mbrl

Reads every record (.json, .jsonl) in the shift's folder and lists each file they name that isn't here: any string
value ending in .json, .jsonl or .npz (a step's background, an episode's readings, a plan line's episode log, an undo
line's ledger), and the .npz beside each step and background record. A file in another shift's folder counts too (an
earlier background, say): pull that shift as well. Exits 1 if anything is missing. Standard library only (12-06).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SUFFIXES = (".json", ".jsonl", ".npz")


def local(path: str, data: Path) -> Path:
    """A path a record holds, under the copied-back data directory `data` (as tools/session_table.py reads it)."""
    path = Path(path)
    return data / path if not path.is_absolute() else data.joinpath(*path.parts[-2:])


def named(value) -> list[str]:
    """Every string in a record's JSON value that names a file."""
    if isinstance(value, str):
        return [value] if value.endswith(SUFFIXES) else []
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    return [name for v in items for name in named(v)]


def missing(folder: Path) -> tuple[int, list[str]]:
    """How many file names the shift's records hold, and those not here, each once with the first record naming it."""
    data, names, gone = folder.parent, set(), {}
    for f in sorted(p for p in folder.rglob("*") if p.suffix in (".json", ".jsonl")):
        for line in f.read_text().splitlines() if f.suffix == ".jsonl" else [f.read_text()]:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:            # a line being written when it was copied
                continue
            for name in named(record):
                names.add(name)
                if not local(name, data).exists() and str(f.relative_to(data)) not in gone.setdefault(name, []):
                    gone[name].append(str(f.relative_to(data)))
    for kind in ("steps", "backgrounds"):
        for f in sorted((folder / kind).glob("*.json")):
            npz = f.with_suffix(".npz")
            names.add(str(npz.relative_to(data)))
            if not npz.exists():
                gone.setdefault(str(npz.relative_to(data)), []).append("beside its record")
    lines = []
    for name, where in sorted(gone.items()):
        source = where[0] if where[0] == "beside its record" else f"named in {where[0]}"
        more = f" and {len(where) - 1} more" if len(where) > 1 else ""
        lines.append(f"{name}  ({source}{more})")
    return len(names), lines


def main() -> int:
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        print(__doc__)
        return 2
    folder = Path(sys.argv[1]).resolve()
    n, gone = missing(folder)
    print(f"{folder}: {n} files named, {len(gone)} missing here")
    for line in gone:
        print(f"  {line}")
    return 1 if gone else 0


if __name__ == "__main__":
    sys.exit(main())
