"""Verify root-specific Lean axiom reports and manuscript artifacts."""
from pathlib import Path
import re, subprocess, sys, tempfile
ROOT = Path(__file__).resolve().parents[2]
LEAN = ROOT / 'lean'
AUDITS = ['Papers/formalizations/rotating-carrier-quartic-determinant/verify.lean']
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}
def run(*args, cwd):
    return subprocess.check_output(args, cwd=cwd, stderr=subprocess.STDOUT, text=True)
def audit():
    for name in AUDITS:
        path = ROOT / name
        roots = re.findall(r"^#print axioms (\S+)", path.read_text(), flags=re.M)
        output = run("lake", "env", "lean", str(path), cwd=LEAN)
        print(output)
        for root in roots:
            match = re.search(r"'" + re.escape(root) + r"' depends on axioms: \[([^]]*)\]", output)
            if match:
                extra = {x.strip() for x in match.group(1).split(",") if x.strip()} - ALLOWED
                if extra: raise RuntimeError(f"{root}: disallowed axioms {extra}")
            elif f"'{root}' does not depend on any axioms" not in output:
                raise RuntimeError(f"Missing audit output: {root}")
        if re.search(r"declaration uses 'sorry'|error:", output): raise RuntimeError("Lean error or sorry")
def pdfs():
    for name in AUDITS:
        directory = (ROOT / name).parent
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(2):
                print(run("pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
                          "-output-directory=" + tmp, "main.tex", cwd=directory))
            log = (Path(tmp) / "main.log").read_text(errors="replace")
            if re.search(r"Overfull \\hbox|undefined references|Citation .* undefined", log):
                raise RuntimeError(f"{directory}: LaTeX layout or reference warning")
            text = run("pdftotext", str(directory / "main.pdf"), "-", cwd=directory)
            rebuilt = run("pdftotext", str(Path(tmp) / "main.pdf"), "-", cwd=directory)
            normalize = lambda x: " ".join(x.split())
            if normalize(text) != normalize(rebuilt):
                raise RuntimeError(f"{directory}: rebuilt PDF text differs")
            mirror = ROOT / "preprints" / directory.name / "paper.pdf"
            if mirror.exists() and mirror.read_bytes() != (directory / "main.pdf").read_bytes():
                raise RuntimeError(f"{directory}: mirror differs")
if __name__ == "__main__":
    {"lean": audit, "pdf": pdfs}[sys.argv[1]]()
