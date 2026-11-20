"""The project bibliography (docs/references.md) lists every arXiv paper cited in the code and documents."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARXIV = re.compile(r"(?<![\d.])(\d{4}\.\d{5})(?:v\d+)?(?![\d])")
SCANNED = ["kvroofline", "docs", "results.md", "MAIN.md", "README.md", "GLOSSARY.md"]


def cited_ids() -> dict[str, str]:
    ids = {}
    for entry in SCANNED:
        path = ROOT / entry
        files = [path] if path.is_file() else [p for p in path.rglob("*") if p.suffix in (".py", ".md")]
        for f in files:
            if f.name == "references.md":
                continue
            for m in ARXIV.finditer(f.read_text(encoding="utf-8")):
                ids.setdefault(m.group(1), str(f.relative_to(ROOT)))
    return ids


def test_every_arxiv_citation_is_in_the_bibliography():
    refs = (ROOT / "docs" / "references.md").read_text(encoding="utf-8")
    missing = {i: f for i, f in cited_ids().items() if i not in refs}
    assert not missing, f"add to docs/references.md: {missing}"


def test_keys_are_unique():
    refs = (ROOT / "docs" / "references.md").read_text(encoding="utf-8")
    # A row that points to an earlier entry ("Full entry above") is not a second definition.
    keys = [k for k, ref in re.findall(r"^\| `([a-z0-9_]+)` \| ([^|]*)\|", refs, flags=re.M) if ref.strip() != "Full entry above"]
    assert len(keys) == len(set(keys)), sorted(k for k in keys if keys.count(k) > 1)
