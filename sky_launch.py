#!/usr/bin/env python3
"""
sky_launch.py — wrapper around `sky exec` that handles:
  - file_sync: stages listed files/dirs into tmp/<dest>/, synced as sky_workdir/<dest>/
  - .env injection into the yaml's envs field
  - Drains setup into run; prepends cd ~/sky_workdir/<dest> to run
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

DEFAULT_DEST = "pi"
# ── helpers ───────────────────────────────────────────────────────────────────


def load_env_file(env_path: Path) -> dict:
    """Parse a .env file into a dict, skipping comments and blank lines."""
    envs = {}
    if not env_path.exists():
        print(f"[warn] .env file not found at {env_path}, skipping env injection")
        return envs
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, _, value = line.partition("=")
            value = re.sub(r'^(["\'])(.*)\1$', r"\2", value.strip())
            envs[key.strip()] = value
    return envs


def copy_entry(src: Path, dest_dir: Path):
    """Copy a file or directory into dest_dir."""
    if not src.exists():
        print(f"[warn] file_sync entry not found, skipping: {src}")
        return
    if src.is_file():
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest_dir / src.name)
    elif src.is_dir():
        target = dest_dir / src.name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(src, target)
    else:
        print(f"[warn] unsupported entry type, skipping: {src}")


def parse_file_sync(raw) -> list[str]:
    if isinstance(raw, str):
        return [l.strip() for l in raw.splitlines() if l.strip()]
    return [str(e) for e in (raw or []) if str(e).strip()]


def inject_envs(config: dict, env_file: Path):
    env_vars = load_env_file(env_file)
    if not env_vars:
        return
    existing = config.get("envs") or {}
    config["envs"] = {**env_vars, **(existing if isinstance(existing, dict) else {})}
    print(f"[info] injected {len(env_vars)} vars from {env_file}")


def stage_files(file_sync: list[str], base: Path, dest: str) -> Path:
    """Copy file_sync entries into tmp/<dest>/, return the tmp root."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="sky_launch_"))
    stage_dir = tmp_dir / dest
    stage_dir.mkdir(parents=True, exist_ok=True)
    print(f"[info] staging {len(file_sync)} entries → {stage_dir}")
    for entry in file_sync:
        src = Path(entry)
        if not src.is_absolute():
            src = base / src
        copy_entry(src, stage_dir)
    return tmp_dir


def assemble_run(original_setup: str, original_run: str, dest: str | None) -> str:
    """Build the final run block: setup cmds → cd → run cmds."""
    parts = []
    if dest:
        parts.append(f"cd ~/sky_workdir/{dest}")
    if original_setup:
        parts.append(original_setup)
    if original_run:
        parts.append(original_run)
    return "\n".join(parts)


def write_yaml(config: dict) -> Path:
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", prefix="sky_launch_", delete=False
    )
    yaml.dump(
        config, tmp, default_flow_style=False, allow_unicode=True, sort_keys=False
    )
    tmp.flush()
    return Path(tmp.name)


# ── cli ───────────────────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="Wrapper around `sky exec` with file_sync and .env support."
    )
    parser.add_argument("cluster", help="Sky cluster name")
    parser.add_argument("yaml_path", help="Path to the sky yaml file")
    parser.add_argument(
        "--dest",
        "-d",
        default=None,
        help="Destination subdir inside sky_workdir (default: yaml 'name' field)",
    )
    parser.add_argument(
        "--env-file", "-e", default=".env", help="Path to .env file (default: .env)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print generated yaml and command without executing",
    )
    return parser.parse_args()


# ── main ──────────────────────────────────────────────────────────────────────


def main():
    args = parse_args()

    yaml_path = Path(args.yaml_path).resolve()
    if not yaml_path.exists():
        sys.exit(f"[error] yaml not found: {yaml_path}")

    env_file = Path(args.env_file)
    if not env_file.is_absolute():
        # env_file = yaml_path.parent / env_file
        env_file = Path.cwd() / env_file

    with open(yaml_path) as f:
        config = yaml.safe_load(f)

    file_sync = parse_file_sync(config.pop("file_sync", None))
    dest = args.dest or DEFAULT_DEST

    inject_envs(config, env_file)

    original_setup = (config.pop("setup", None) or "").strip()
    original_run = (config.pop("run", None) or "").strip()

    tmp_dir = None
    if file_sync:
        # tmp_dir = stage_files(file_sync, yaml_path.parent, dest)
        tmp_dir = stage_files(file_sync, Path.cwd(), dest)
        config["workdir"] = str(tmp_dir)
        print(f"[info] files will land at ~/sky_workdir/{dest}/")
        if original_setup:
            print("[info] original setup commands moved into run")

    config["setup"] = ""
    config["run"] = assemble_run(
        original_setup, original_run, dest if file_sync else None
    )

    generated = write_yaml(config)
    print(f"[info] generated yaml → {generated}")

    cmd = ["sky", "exec", args.cluster, str(generated)]

    if args.dry_run:
        print("\n── generated yaml ──────────────────────────────────────────")
        print(generated.read_text())
        print("── would run ───────────────────────────────────────────────")
        print(" ".join(cmd))
        generated.unlink(missing_ok=True)
        if tmp_dir:
            shutil.rmtree(tmp_dir)
        return

    print(f"[info] running: {' '.join(cmd)}\n")
    try:
        result = subprocess.run(cmd)
        sys.exit(result.returncode)
    finally:
        generated.unlink(missing_ok=True)
        if tmp_dir:
            shutil.rmtree(tmp_dir)
            print(f"[info] cleaned up {tmp_dir}")


if __name__ == "__main__":
    main()
