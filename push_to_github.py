import base64
import hashlib
import os
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent
REPO = "sp500-strategy-lab"

EXCLUDED_DIRS = {".venv", "__pycache__", "data", ".git", "wic-model", "dist_cloud"}
EXCLUDED_FILES = {".env", "portfolio.db", "portfolio_phase1_backup.db", "monday_agent.log"}
ALLOWED_EXTENSIONS = {".py", ".html", ".md", ".txt", ".json", ".jsonl", ".csv", ".yml", ".yaml", ".css", ".js"}


def load_env(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def git_blob_sha(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("utf-8")
    return hashlib.sha1(header + data).hexdigest()


def get_tracked_files() -> list[Path]:
    files = []
    for path in sorted(BASE_DIR.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(BASE_DIR).parts
        if any(part in EXCLUDED_DIRS for part in rel_parts):
            continue
        if path.name in EXCLUDED_FILES:
            continue
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue
        if path.stat().st_size > 45 * 1024 * 1024:
            continue
        files.append(path)
    return files


def _fetch_dir_shas(api_base: str, dir_rel: str, headers: dict, cache: dict[str, dict[str, str]]) -> dict[str, str]:
    if dir_rel in cache:
        return cache[dir_rel]
    url = f"{api_base}/contents/{dir_rel}" if dir_rel else f"{api_base}/contents"
    r = requests.get(url, headers=headers, timeout=25)
    mapping: dict[str, str] = {}
    if r.status_code == 200 and isinstance(r.json(), list):
        for item in r.json():
            if item.get("type") == "file" and "path" in item and "sha" in item:
                mapping[item["path"]] = item["sha"]
    cache[dir_rel] = mapping
    return mapping


def push_all(only_paths: list[Path] | None = None) -> None:
    load_env(BASE_DIR / ".env")
    token = os.environ.get("GITHUB_TOKEN")
    username = os.environ.get("GITHUB_USERNAME", "jerrygerald24")
    if not token:
        raise RuntimeError("GITHUB_TOKEN is not set in .env or environment.")

    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "SP500-Lab-Push",
    }
    api_base = f"https://api.github.com/repos/{username}/{REPO}"
    dir_cache: dict[str, dict[str, str]] = {}

    targets = only_paths if only_paths is not None else get_tracked_files()
    pushed_count = 0

    for fpath in targets:
        if not fpath.exists():
            continue
        rel_path = fpath.relative_to(BASE_DIR).as_posix()
        parent_rel = fpath.parent.relative_to(BASE_DIR).as_posix()
        if parent_rel == ".":
            parent_rel = ""

        raw_bytes = fpath.read_bytes()
        local_sha = git_blob_sha(raw_bytes)

        dir_shas = _fetch_dir_shas(api_base, parent_rel, headers, dir_cache)
        remote_sha = dir_shas.get(rel_path)

        if remote_sha == local_sha:
            continue

        url = f"{api_base}/contents/{rel_path}"
        payload = {
            "message": f"Sync {rel_path}",
            "content": base64.b64encode(raw_bytes).decode("utf-8"),
        }
        if remote_sha:
            payload["sha"] = remote_sha

        r_put = requests.put(url, headers=headers, json=payload, timeout=90)
        if r_put.status_code == 409:
            dir_cache.pop(parent_rel, None)
            fresh_sha = _fetch_dir_shas(api_base, parent_rel, headers, dir_cache).get(rel_path)
            if fresh_sha:
                payload["sha"] = fresh_sha
                r_put = requests.put(url, headers=headers, json=payload, timeout=90)

        print(f"Pushed {rel_path} ({len(raw_bytes) // 1024} KB): {r_put.status_code}")
        pushed_count += 1

    if pushed_count == 0:
        print("All tracked files are already 100% synced on GitHub!")


if __name__ == "__main__":
    push_all()
    print(f"Done! Repo URL: https://github.com/{os.environ.get('GITHUB_USERNAME', 'jerrygerald24')}/{REPO}")
