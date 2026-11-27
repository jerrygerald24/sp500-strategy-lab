import time
from pathlib import Path
from push_to_github import get_tracked_files, push_all

POLL_INTERVAL_SECONDS = 5


def snapshot_mtimes() -> dict[Path, float]:
    return {p: p.stat().st_mtime for p in get_tracked_files() if p.exists()}


def main() -> None:
    print("Initial sync to GitHub...")
    push_all()
    last_state = snapshot_mtimes()
    print(f"Watching for changes every {POLL_INTERVAL_SECONDS}s (Ctrl+C to stop)...")

    while True:
        time.sleep(POLL_INTERVAL_SECONDS)
        current_state = snapshot_mtimes()
        changed = [
            path
            for path, mtime in current_state.items()
            if path not in last_state or last_state[path] != mtime
        ]
        if changed:
            print(f"Detected {len(changed)} changed file(s), pushing to GitHub...")
            try:
                push_all(only_paths=changed)
            except Exception as exc:
                print(f"Push failed: {exc}")
        last_state = current_state


if __name__ == "__main__":
    main()
