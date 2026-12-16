"""One-command reproduction: unit tests, then every table and figure.

    python code/reproduce.py            # tests + run_all (writes figures/)
    python code/reproduce.py --pdf      # ... and rebuild report/main.pdf

Exits non-zero if any step fails.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd, cwd=ROOT):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    py = sys.executable
    run([py, "code/validation_tests.py"])
    run([py, "code/run_all.py"])
    if "--pdf" in sys.argv:
        exe = shutil.which("pdflatex")
        if exe is None:
            sys.exit("pdflatex not found; the PDF step is optional")
        for _ in range(2):
            run([exe, "-interaction=nonstopmode", "main.tex"],
                cwd=ROOT / "report")
        shutil.copy(ROOT / "report" / "main.pdf",
                    ROOT / "chuyang_wang_project_3.pdf")


if __name__ == "__main__":
    main()
