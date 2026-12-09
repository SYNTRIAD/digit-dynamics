"""Check archive integrity, evidence manifests, claims, authorship and local links."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digit_dynamics import result_hash


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    baseline = json.loads((ROOT / "review/baseline_manifest.json").read_text(encoding="utf-8"))
    archive = ROOT / "archive/2026-11-18/baseline.zip"
    assert digest(archive) == baseline["archive_sha256"], "archive digest"
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist()) == sorted(r["path"] for r in baseline["files"])
        for r in baseline["files"]:
            assert hashlib.sha256(z.read(r["path"])).hexdigest() == r["sha256"], r["path"]
    generated = ROOT / "data/reviewed"
    manifest = json.loads((generated / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        assert digest(generated / name) == expected, name
    for name, expected in manifest["source_sha256"].items():
        assert digest(ROOT / name) == expected, name
    results = json.loads((generated / "experiments.json").read_text(encoding="utf-8"))
    assert len(results) == 35 and len({r["id"] for r in results}) == len(results)
    for r in results:
        assert r["sha256"] == result_hash(r), r["id"]
        assert r["complete"] and not r["unresolved"], r["id"]
        assert sum(a["count"] for a in r["attractors"]) == r["num_inputs"], r["id"]
        for a in r["attractors"]:
            assert a["period"] == len(a["cycle"]) and a["cycle"][0] == min(a["cycle"])
    claims = json.loads((ROOT / "review/claims.json").read_text(encoding="utf-8"))["claims"]
    assert len({c["id"] for c in claims}) == len(claims)
    statuses = {"proved", "checked_finite_domain", "conjectured", "refuted",
                "unresolved", "historical_unverified", "definition"}
    for c in claims:
        assert c["status"] in statuses and c["evidence"] and c["decision"], c["id"]
        if c["status"] == "proved":
            assert c["proof_basis"] == "mathematical_argument", c["id"]
        for paper, label in re.findall(r"(paper_[AB]\.tex):([a-z]+:[\w-]+)", c["evidence"]):
            assert "\\label{" + label + "}" in (ROOT / "papers" / paper).read_text(encoding="utf-8"), (c["id"], label)
    reference = json.loads((ROOT / "review/direct_verification.json").read_text(encoding="utf-8"))
    assert len(reference["checks"]) == 18 and all(c["match"] for c in reference["checks"])
    assert reference["reference_source_sha256"] == digest(ROOT / "scripts/verify_reference.py")
    # Enumerate only public tracked/new files, excluding ignored local outputs.
    names = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT).decode().split("\0")
    broken = []
    md_count = 0
    for name in set(names):
        p = ROOT / name
        if not p.is_file() or p.suffix != ".md":
            continue
        md_count += 1
        text = p.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)]+)\)", text):
            target = target.strip("<>")
            if target.startswith(("http:", "https:", "mailto:", "#")):
                continue
            local = unquote(target.split("#", 1)[0])
            if not (p.parent / local).exists():
                broken.append({"source": name, "target": target})
    assert not broken, broken
    for p in (ROOT / "papers").glob("paper_*.tex"):
        assert re.findall(r"\\author\{([^}]+)\}", p.read_text(encoding="utf-8")) == ["Remco Havenaar"]
    for reviewed in json.loads((ROOT / "review/pdf_review.json").read_text(encoding="utf-8")):
        assert digest(ROOT / reviewed["file"]) == reviewed["sha256"], reviewed["file"]
        assert digest((ROOT / reviewed["file"]).with_suffix(".tex")) == reviewed["source_sha256"]
        for name, expected in reviewed["table_sha256"].items():
            assert digest(ROOT / "data/reviewed" / name) == expected, name
    # Detect actual commit trailers, not ordinary bibliography authors.
    messages = subprocess.check_output(["git", "log", "99cc274..HEAD", "--format=%B"], cwd=ROOT, text=True)
    assert not re.search(r"(?im)^co-authored-by\s*:", messages)
    return {"archive_files_verified": len(baseline["files"]), "exact_experiments_verified": len(results),
            "claims_checked": len(claims), "claim_status_counts": dict(sorted(Counter(c["status"] for c in claims).items())),
            "independent_censuses": 18, "markdown_files_checked": md_count,
            "broken_local_links": [], "sole_manuscript_author": "Remco Havenaar",
            "coauthor_commit_trailers": False}


def main():
    result = check()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
