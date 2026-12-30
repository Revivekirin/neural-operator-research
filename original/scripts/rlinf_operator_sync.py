"""Copy only the branch source, panels and reports to a clean local research worktree."""

from pathlib import Path
import subprocess, shutil

dest = Path("experiments/rlinf_operator/research_branch")
assert (
    subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=dest, text=True
    ).strip()
    == "rlinf-operator-130"
)
for glob in [
    "models/rlinf_operator/*.py",
    "scripts/rlinf_operator*",
    "configs/rlinf_operator/*",
    "reports/rlinf_operator*.md",
    "tables/rlinf_operator*",
    "manifests/rlinf_operator_dataset.json",
    "tables/expert_episodes.csv",
]:
    for path in Path(".").glob(glob):
        target = dest / "original" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if path.suffix == ".csv":
            target.write_bytes(target.read_bytes().replace(b"\r\n", b"\n"))
        subprocess.run(
            ["git", "add", "--", str(target.relative_to(dest))], cwd=dest, check=True
        )
