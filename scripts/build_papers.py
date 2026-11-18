"""Compile both revised manuscripts twice and reject unresolved references.

Requires pdflatex on PATH. Invoke from any directory after installing the
package, or run this script from a source checkout. Tables must be generated.
"""
from pathlib import Path
import argparse
import json
import os
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "papers")
    parser.add_argument("--build-dir", type=Path, default=ROOT / ".build/papers")
    args = parser.parse_args()
    if not shutil.which("pdflatex"):
        raise SystemExit("pdflatex is required to rebuild the PDFs; see docs/reproducibility.md")
    args.out.mkdir(parents=True, exist_ok=True)
    args.build_dir.mkdir(parents=True, exist_ok=True)
    build_dir = args.build_dir.resolve()
    env = dict(os.environ, SOURCE_DATE_EPOCH="1794960000", FORCE_SOURCE_DATE="1")
    summary = []
    for name in ["paper_A", "paper_B"]:
        for run in [1, 2]:
            result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                                     "-output-directory=" + str(build_dir), "papers/" + name + ".tex"],
                                    cwd=ROOT, env=env, capture_output=True)
            (build_dir / f"{name}_pass{run}.txt").write_bytes(result.stdout + result.stderr)
            if result.returncode:
                raise SystemExit(f"{name} compile failed; inspect {build_dir / (name + '_pass' + str(run) + '.txt')}")
        log = (build_dir / f"{name}.log").read_text(encoding="utf-8", errors="replace")
        errors = re.findall(r"(?:Overfull[^\n]*|[^\n]*(?:undefined references|Citation[^\n]*undefined|Reference[^\n]*undefined)[^\n]*)", log)
        if errors:
            raise SystemExit(f"{name} requires correction: " + "; ".join(errors))
        target = args.out / f"{name}.pdf"
        shutil.copyfile(build_dir / f"{name}.pdf", target)
        summary.append({"source": "papers/" + name + ".tex", "pdf": target.name,
                        "passes": 2, "undefined_references": False, "overfull_boxes": False})
    (build_dir / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Built both manuscripts; no undefined references or overfull boxes.")


if __name__ == "__main__":
    main()
