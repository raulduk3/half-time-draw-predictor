"""Install the live system from a checkout or a self-contained Python archive."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import venv
import zipfile

SKILL = ".agents/skills/half-time-check"
MANIFEST = "src/frozen/manifest.json"
MODULES = """
__init__ agent_trial backtest candidates daily daily_prices dixon_coles elo evaluate experiments
full_panel half_models history lineup_feed lineups lineup_study live_prices live_teams
merge_understat_xg model_panel player_simulation player_study poly_prices predict_v4
prematch referee_model research scoreless scoreless_data scoreless_study stake_prices team_archive
team_changes utils
""".split()
FILES = [
    "half-time", "requirements-live.txt", "LICENSE", "README.md", MANIFEST,
    "src/research.json", "src/scoreless_sources.json", "src/team_sources.json",
    "docs/licenses/MatchDashboard.txt", "docs/licenses/futboltipster.txt",
    "examples/systemd/half-time-lineups.service", "examples/systemd/half-time-lineups.timer",
    *(f"src/{name}.py" for name in MODULES),
    *(f"{SKILL}/{name}" for name in ("SKILL.md", "single.md", "review.md", "lineups.md",
                                     "example.json", "agents/openai.yaml")),
]


def payload(source):
    """Copy only runtime inputs. Check each model before it can be loaded."""
    hashes = json.loads((source / MANIFEST).read_bytes())
    for name in [*FILES, *hashes]:
        if Path(name).anchor or ".." in Path(name).parts:
            raise ValueError(f"Invalid runtime path: {name}")
        content = (source / name).read_bytes()
        if name in hashes and sha256(content).hexdigest() != hashes[name]:
            raise ValueError(f"Unexpected model or data checksum: {name}")
        yield name, content


def build(source, output):
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(Path(__file__), "__main__.py")
        for name, content in payload(source):
            bundle.writestr(name, content)


def prepare(root):
    venv.create(root / ".venv", with_pip=True)
    python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    command = [str(python), "-m", "pip", "install", "--only-binary=:all:"]
    if os.name != "nt":
        # The CPU predictors use the pinned runtime set without the optional GPU stack.
        command.append("--no-deps")
    subprocess.run([*command, "-r", "requirements-live.txt"], cwd=root, check=True)
    subprocess.run([str(python), "half-time", "--demo"], cwd=root, check=True)
    return python


def install(source, home, skills):
    root = home / ".local/share/half-time-check"
    command = home / ".local/bin" / ("half-time.cmd" if os.name == "nt" else "half-time")
    destinations = [directory / "half-time-check" for directory in skills]
    for path in (root, command, *destinations):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Existing installation or file at {path}. Choose a new --home.")
    root.mkdir(parents=True)
    created = []
    try:
        for name, content in payload(source):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        (root / "half-time").chmod(0o755)
        python = prepare(root)
        command.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            launcher = f'@echo off\n"{python}" "{root / "half-time"}" %*\n'
        else:
            launcher = '#!/bin/sh\nexec ' + shlex.join([str(python), str(root / "half-time")]) + ' "$@"\n'
        with command.open("x", encoding="utf-8") as stream:
            created.append(command)
            stream.write(launcher)
        command.chmod(0o755)
        for dest in destinations:
            dest.mkdir(parents=True)
            created.append(dest)
            shutil.copytree(root / SKILL, dest, dirs_exist_ok=True)
            skill = dest / "SKILL.md"
            text = skill.read_text(encoding="utf-8")
            text = text.replace("Use the installed", f"The absolute command path is `{command}`.\nUse the installed", 1)
            skill.write_text(text, encoding="utf-8")
    except BaseException:
        for path in reversed(created):
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        shutil.rmtree(root)
        raise
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=Path.home(), help="Base directory for this user")
    parser.add_argument("--skills-dir", action="append", type=Path, help="Override default skill folders. Repeat as needed.")
    parser.add_argument("--build", type=Path, help="Create a standalone .pyz installer from this checkout")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("Use Python 3.12 for the saved models.")
    if args.build:
        build(Path(__file__).resolve().parent, args.build)
        return
    home = args.home.expanduser().resolve()
    skills = args.skills_dir or [home / ".agents/skills", home / ".claude/skills"]
    skills = list(dict.fromkeys(path.expanduser().resolve() for path in skills))
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as archive:
            command = install(zipfile.Path(archive), home, skills)
    else:
        command = install(Path(__file__).resolve().parent, home, skills)
    print(f"Installed and verified {command}")
    print(f'Run "{command}" --today')
    print("No scheduler or AI provider was enabled.")


if __name__ == "__main__":
    main()
