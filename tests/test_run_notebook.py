"""run_console_12_17.ipynb (Ryan 12-16): the 12-17 day as checklists, built from console.ipynb. Its code is the
console's (only comments may differ), apart from the cells it adds; it keeps every commented-out alternative of the
console cells it uses; and every policy it names ships in policies/."""
import ast
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ADDED = ("for d in [0, 0.5, 0, -0.5, 0, 1, 0, -1, 0]:",     # the laser-delay block (Ryan 12-16)
         "slicescan.out_of_beam()")                         # the jaws' check before LPS after the sextupole block


def code_cells(name: str) -> list[str]:
    return ["".join(c["source"]) for c in json.loads((REPO / name).read_text())["cells"] if c["cell_type"] == "code"]


def commented_code(source: str) -> set[str]:
    """The cell's whole-line comments that are code (commented-out alternatives)."""
    lines = set()
    for line in source.splitlines():
        text = line.strip()[1:].split("  #")[0].strip() if line.strip().startswith("#") else ""
        try:
            if text and "(" in text and ast.parse(text):
                lines.add(line.strip())
        except SyntaxError:
            pass
    return lines


def test_code_is_the_consoles():
    console = code_cells("console.ipynb")
    for cell in code_cells("run_console_12_17.ipynb"):
        if cell.lstrip().startswith(ADDED):
            continue
        same = [c for c in console if ast.dump(ast.parse(c)) == ast.dump(ast.parse(cell))
                and commented_code(c) <= set(line.strip() for line in cell.splitlines())]
        assert same, f"not a console.ipynb cell (or a commented-out alternative dropped): {cell.splitlines()[0]!r}"


def test_policies_ship():
    text = (REPO / "run_console_12_17.ipynb").read_text()
    names = set(re.findall(r"\b((?:nf|lpsc|lpsw|sx_movers)_[A-Za-z0-9_]+)", text)) - {"sx_movers_cal_YYYYMMDD_HHMMSS"}
    shipped = {p.name for p in (REPO / "policies").iterdir() if p.is_dir()}
    assert names and names <= shipped, names - shipped


def test_reference_is_the_consoles():
    """Section 12 lists every call of console.ipynb's section 11 (Ryan 12-16: the reference in the run notebook too)."""
    def calls(name, title):
        text = [s for s in ("".join(c["source"]) for c in json.loads((REPO / name).read_text())["cells"]
                            if c["cell_type"] == "markdown") if s.startswith(title)]
        assert len(text) == 1, (name, title)
        return set(re.findall(r"^\| (`[^|]+`) \|", text[0], re.M))
    console = calls("console.ipynb", "## 11. Reference")
    assert console and console <= calls("run_console_12_17.ipynb", "## 12. Reference"), console
