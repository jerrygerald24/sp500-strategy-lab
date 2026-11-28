import base64
import hashlib
import os
from pathlib import Path
import requests

BASE_DIR = Path(__file__).resolve().parent
REPO = "sp500-strategy-lab"

# Exclude raw 97MB CSV/PKL in data/ and external wic-model clone, while INCLUDING results/!
EXCLUDED_DIRS = {".venv", "__pycache__", "data", ".git", "wic-model"}
EXCLUDED_FILES = {".env", "portfolio.db", "monday_agent.log"}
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
        # Skip any unexpected >25MB file so REST API stays fast & reliable
        if path.stat().st_size > 25 * 1024 * 1024:
            continue
        files.append(path)
    return files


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

    targets = only_paths if only_paths is not None else get_tracked_files()
    for fpath in targets:
        if not fpath.exists():
            continue
        rel_path = fpath.relative_to(BASE_DIR).as_posix()
        raw_bytes = fpath.read_bytes()
        local_sha = git_blob_sha(raw_bytes)

        url = f"https://api.github.com/repos/{username}/{REPO}/contents/{rel_path}"
        r_get = requests.get(url, headers=headers, timeout=20)
        remote_sha = r_get.json().get("sha") if r_get.status_code == 200 else None

        if remote_sha == local_sha:
            continue

        payload = {
            "message": f"Sync {rel_path}",
            "content": base64.b64encode(raw_bytes).decode("utf-8"),
        }
        if remote_sha:
            payload["sha"] = remote_sha

        r_put = requests.put(url, headers=headers, json=payload, timeout=30)
        if r_put.status_code == 409:
            # Refresh SHA once on 409 conflict
            r_get2 = requests.get(url, headers=headers, timeout=20)
            if r_get2.status_code == 200 and r_get2.json().get("sha"):
                payload["sha"] = r_get2.json()["sha"]
                r_put = requests.put(url, headers=headers, json=payload, timeout=30)
        print(f"Pushed {rel_path}: {r_put.status_code}")


if __name__ == "__main__":
    push_all()
    print(f"Done! Repo URL: https://github.com/{os.environ.get('GITHUB_USERNAME', 'jerrygerald24')}/{REPO}")
