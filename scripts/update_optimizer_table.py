"""Generate the searchable Markdown table in README.md from the user guide."""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = "https://metamoo.readthedocs.io/en/latest/"
START = "<!-- optimizer-table:start -->"
END = "<!-- optimizer-table:end -->"

# These classes share family guides or link directly to a standalone example.
NAMES = {
    "NSGA1": "NSGA-I",
    "MOPSO": "MOPSO",
    "MOGWO": "MOGWO",
    "IMOPSO": "Interactive MOPSO",
    "NSDE": "NSDE",
    "NSDER": "NSDE-R",
    "SPEA2Plus": "SPEA2+",
    "BalancedNSGA2": "Balanced NSGA-II",
    "TruthfulNSGA2": "Truthful NSGA-II",
    "CurrentNSGA2": "NSGA-II with current crowding distance",
    "DynamicNSGA2": "Dynamic NSGA-II",
}


def table(catalogue):
    rows = []
    for line in catalogue.splitlines():
        if not line.startswith("| "):
            continue
        first, second, third = [col.strip() for col in line.strip("|").split("|")]
        method = re.fullmatch(r"\[`(\w+)`\]\((\w+)\.md\)", second)
        if method:
            name, page = method.groups()
            label, idea = first, third
            url = f"{DOCS}methods/{page}/"
        elif first.startswith("`"):
            name = first.strip("`")
            label, idea = NAMES[name], second
            url = third.split("](", 1)[1].rstrip(")")
            if url.startswith("../"):
                url = DOCS + url[3:].replace(".md", "/")
        else:
            continue
        rows.append((label, name, idea, url))

    lines = [
        "| Algorithm | Python class | Search mechanism |",
        "| --- | --- | --- |",
    ]
    for label, name, idea, url in sorted(rows, key=lambda row: row[0].casefold()):
        lines.append(f"| [{label}]({url}) | `{name}` | {idea} |")
    return "\n".join(lines)


def render():
    source = (ROOT / "docs/methods/index.md").read_text(encoding="utf8")
    path = ROOT / "README.md"
    current = path.read_text(encoding="utf8")
    before, rest = current.split(START)
    _, after = rest.split(END)
    return f"{before}{START}\n\n{table(source)}\n\n{END}{after}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the committed table without editing it")
    args = parser.parse_args()
    readme = ROOT / "README.md"
    updated = render()
    if args.check:
        if updated != readme.read_text(encoding="utf8"):
            raise SystemExit("Refresh the README with python scripts/update_optimizer_table.py")
    else:
        readme.write_text(updated, encoding="utf8")
