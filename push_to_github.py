import base64
import hashlib
import os
from pathlib import Path
import requests

BASE_DIR = Path(__file__).resolve().parent
REPO = "sp500-strategy-lab"

# Files/directories to exclude from GitHub sync
EXCLUDED_DIRS = {".venv", "__pycache__", "data", ".git", "wic-model"}
EXCLUDED_FILES = {".env", "portfolio.db", "monday_agent.log"}
ALLOWED_EXTENSIONS = {".py", ".html", ".md", ".txt", ".json", ".yml", ".yaml", ".css", ".js"}


def load_env(env_path: Path) -> None:
    """Load key=value pairs from .env into os.environ if not already set."""
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def git_blob_sha(data: bytes) -> str:
    """Compute the Git blob SHA-1 for comparison with GitHub's file SHA."""
    header = f"blob {len(data)}\0".encode("utf-8")
    return hashlib.sha1(header + data).hexdigest()


def get_tracked_files() -> list[Path]:
    """Return all project files eligible to be pushed to GitHub."""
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

    r_check = requests.get(f"https://api.github.com/repos/{username}/{REPO}", headers=headers, timeout=15)
    if r_check.status_code == 404:
        r_create = requests.post(
            "https://api.github.com/user/repos",
            headers=headers,
            json={
                "name": REPO,
                "description": "S&P 500 Strategy Lab & ML Dip-Buying Backtester",
                "private": False,
                "auto_init": True,
            },
            timeout=15,
        )
        print(f"Created repo {REPO}: {r_create.status_code}")

    targets = only_paths if only_paths is not None else get_tracked_files()
    for fpath in targets:
        if not fpath.exists():
            continue
        rel_path = fpath.relative_to(BASE_DIR).as_posix()
        raw_bytes = fpath.read_bytes()
        local_sha = git_blob_sha(raw_bytes)

        url = f"https://api.github.com/repos/{username}/{REPO}/contents/{rel_path}"
        r_get = requests.get(url, headers=headers, timeout=15)
        remote_sha = r_get.json().get("sha") if r_get.status_code == 200 else None

        if remote_sha == local_sha:
            continue

        payload = {
            "message": f"Update {rel_path}",
            "content": base64.b64encode(raw_bytes).decode("utf-8"),
        }
        if remote_sha:
            payload["sha"] = remote_sha

        r_put = requests.put(url, headers=headers, json=payload, timeout=15)
        print(f"Pushed {rel_path}: {r_put.status_code}")


if __name__ == "__main__":
    push_all()
    print(f"Done! Repo URL: https://github.com/{os.environ.get('GITHUB_USERNAME', 'jerrygerald24')}/{REPO}")
