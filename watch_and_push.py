import time
from pathlib import Path
from export_lab_artifacts import copy_fast_logs, export_model_predictions
from push_to_github import get_tracked_files, push_all

POLL_INTERVAL_SECONDS = 15
ARTIFACT_SYNC_SECONDS = 120   # Copy full JSONL logs to results/ every 2 mins
PREDICTION_SYNC_SECONDS = 480 # Recompute & save 2026 model stock predictions every 8 mins


def snapshot_mtimes() -> dict[Path, float]:
    return {p: p.stat().st_mtime for p in get_tracked_files() if p.exists()}


def main() -> None:
    print("Exporting initial lab logs & model predictions to results/...")
    try:
        copy_fast_logs()
        export_model_predictions()
    except Exception as exc:
        print(f"Initial artifact export warning: {exc}")

    print("Initial sync to GitHub...")
    push_all()
    last_state = snapshot_mtimes()
    last_art_ts = time.time()
    last_pred_ts = time.time()
    last_exp_count = 0
    print(f"Watching code ({POLL_INTERVAL_SECONDS}s) + lab artifacts ({ARTIFACT_SYNC_SECONDS}s) for GitHub sync...")

    while True:
        time.sleep(POLL_INTERVAL_SECONDS)
        now = time.time()

        if now - last_art_ts >= ARTIFACT_SYNC_SECONDS:
            try:
                cnt = copy_fast_logs()
                last_art_ts = now
                if now - last_pred_ts >= PREDICTION_SYNC_SECONDS and cnt != last_exp_count:
                    export_model_predictions()
                    last_pred_ts = now
                    last_exp_count = cnt
            except Exception as exc:
                print(f"Artifact export warning: {exc}")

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
