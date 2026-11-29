"""
Build and deploy the standalone S&P 500 Autonomous Strategy & ML Lab (Phases 2, 3 & 4,
including /lab and /evolution) to the existing AWS S3 + CloudFront site
(https://d34da6h6uhivj0.cloudfront.net) with ZERO personal portfolio / share-purchase data.

Usage:
  python deploy_aws_lab.py --dry-run   # Build bundle in memory and verify integrity
  python deploy_aws_lab.py             # Build + upload to S3 + enable CloudFront compression + invalidate cache
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

BUCKET_NAME = "sp500-weekly-portfolio-736334502569"
REGION = "us-east-1"
CHUNK_SIZE = 100


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _to_cloud_html(html_path: Path) -> bytes:
    raw_html = html_path.read_text(encoding="utf-8")
    cloud_html = raw_html.replace(
        "<!-- CLOUD_MODE_MARKER -->",
        "<script>window.CLOUD_STATIC_MODE = true;</script>",
    )
    nav_start = cloud_html.find('<select id="localNavSelect"')
    if nav_start != -1:
        nav_end = cloud_html.find("</select>", nav_start)
        if nav_end != -1:
            cloud_html = cloud_html[:nav_start] + cloud_html[nav_end + len("</select>"):]
    return cloud_html.encode("utf-8")


def build_static_bundle() -> tuple[dict[str, tuple[bytes, str, str]], dict]:
    """
    Build all static S3 objects in memory across Phases 2, 3, and 4.
    Returns (objects_map, stats) where objects_map[key] = (body_bytes, content_type, cache_control).
    """
    exp_src = DATA_DIR / "lab_experiments.jsonl"
    if not exp_src.exists():
        exp_src = RESULTS_DIR / "lab_experiments.jsonl"
    note_src = DATA_DIR / "lab_notebook.jsonl"
    if not note_src.exists():
        note_src = RESULTS_DIR / "lab_notebook.jsonl"
    champ_src = DATA_DIR / "lab_champions.json"
    if not champ_src.exists():
        champ_src = RESULTS_DIR / "lab_champions.json"
    status_src = DATA_DIR / "lab_status.json"
    if not status_src.exists():
        status_src = RESULTS_DIR / "lab_status.json"

    exps = _read_jsonl(exp_src)
    notes = _read_jsonl(note_src)
    champions = json.loads(champ_src.read_text(encoding="utf-8")) if champ_src.exists() else {}
    status = json.loads(status_src.read_text(encoding="utf-8")) if status_src.exists() else {}

    compact = []
    best_so_far = -1e9
    best_exp = None
    family_counts: dict[str, int] = {}
    chunks: dict[int, dict[str, dict]] = {}

    for e in exps:
        sim_id = int(e.get("sim_id", 0))
        score = float(e.get("filament_score", 0.0))
        if score > best_so_far:
            best_so_far = score
            best_exp = e
        fam = e.get("family", "heuristic")
        family_counts[fam] = family_counts.get(fam, 0) + 1

        compact.append({
            "sim_id": sim_id,
            "wave": e.get("wave", 1),
            "name": e.get("name"),
            "family": fam,
            "filament_score": round(score, 3),
            "best_so_far": round(best_so_far, 3),
            "val_roi_pct": e.get("val_roi_pct", 0.0),
            "val_ex_top2_roi_pct": e.get("val_ex_top2_roi_pct", e.get("val_roi_pct", 0.0)),
            "val_cagr_pct": e.get("val_cagr_pct", 0.0),
            "val_max_dd_pct": e.get("val_max_dd_pct", 0.0),
            "oos_roi_pct": e.get("oos_roi_pct", 0.0),
            "oos_ex_top2_roi_pct": e.get("oos_ex_top2_roi_pct", e.get("oos_roi_pct", 0.0)),
            "oos_cagr_pct": e.get("oos_cagr_pct", 0.0),
            "oos_max_dd_pct": e.get("oos_max_dd_pct", 0.0),
            "full_roi_pct": e.get("full_roi_pct", 0.0),
            "full_max_dd_pct": e.get("full_max_dd_pct", 0.0),
            "win_rate_5yr_pct": e.get("win_rate_5yr_pct", 0.0),
            "worst_5yr_roi_pct": e.get("worst_5yr_roi_pct", 0.0),
            "top1_share_pct": e.get("top1_share_pct", 0.0),
            "summary": e.get("summary", ""),
            "timestamp": e.get("timestamp", ""),
        })

        chunk_idx = max(0, (sim_id - 1) // CHUNK_SIZE)
        chunks.setdefault(chunk_idx, {})[str(sim_id)] = e

    lab_state = {
        "total_runs": len(exps),
        "target_runs": max(int(status.get("target_runs", 1000)), len(exps)),
        "status": status,
        "best": best_exp,
        "family_counts": family_counts,
        "experiments": compact,
        "champions": champions,
        "notebook": list(reversed(notes)),
    }

    objects: dict[str, tuple[bytes, str, str]] = {}

    # Phase 2 state + 22 detail chunks
    lab_state_bytes = json.dumps(lab_state, separators=(",", ":"), allow_nan=False).encode("utf-8")
    objects["lab_state.json"] = (lab_state_bytes, "application/json", "public, max-age=300")

    for chunk_idx, mapping in sorted(chunks.items()):
        c_bytes = json.dumps(mapping, separators=(",", ":"), allow_nan=False).encode("utf-8")
        objects[f"details/chunk_{chunk_idx}.json"] = (c_bytes, "application/json", "public, max-age=3600")

    # 2026 Champion Model Predictions
    pred_src = RESULTS_DIR / "model_predictions_2026.json"
    preds = json.loads(pred_src.read_text(encoding="utf-8")) if pred_src.exists() else {"models": []}
    objects["model_predictions_2026.json"] = (
        json.dumps(preds, separators=(",", ":"), allow_nan=False).encode("utf-8"),
        "application/json",
        "public, max-age=300",
    )

    # Phase 3: $50 -> $500 Ramp Study (180 sims) + Algorithmic Monday $500 Ranked Plan (no personal portfolio data)
    ramp_src = RESULTS_DIR / "ramp_50_to_500_study.json"
    monday_src = RESULTS_DIR / "monday_500_live_plan.json"
    ramp_runs = json.loads(ramp_src.read_text(encoding="utf-8")) if ramp_src.exists() else []
    monday_raw = json.loads(monday_src.read_text(encoding="utf-8")) if monday_src.exists() else {}
    # Keep top_15_ranked + metadata (omit bulky 492-row all_ranked table not needed by UI)
    monday_ui = {k: v for k, v in monday_raw.items() if k != "all_ranked"}
    ramp_payload = {
        "total_phase3_runs": len(ramp_runs),
        "runs": ramp_runs,
        "monday_plan": monday_ui,
    }
    objects["ramp_50_to_500_study.json"] = (
        json.dumps(ramp_payload, separators=(",", ":"), allow_nan=False).encode("utf-8"),
        "application/json",
        "public, max-age=300",
    )

    # Phase 4: 22-Window Rolling Top-5 Evolution & Out-of-Sample Performance (1,496 sims)
    evo_src = RESULTS_DIR / "rolling_5yr_evolution.json"
    evo_data = json.loads(evo_src.read_text(encoding="utf-8")) if evo_src.exists() else {}
    evo_data["ready"] = bool(evo_data)
    evo_bytes = json.dumps(evo_data, separators=(",", ":"), allow_nan=False).encode("utf-8")
    objects["rolling_5yr_evolution.json"] = (evo_bytes, "application/json", "public, max-age=300")

    # Cloud HTML pages: / (Lab), /lab (Lab), and /evolution (Rolling 5-Yr Evolution)
    lab_html_bytes = _to_cloud_html(BASE_DIR / "lab.html")
    objects["index.html"] = (lab_html_bytes, "text/html; charset=utf-8", "public, max-age=60")
    objects["lab"] = (lab_html_bytes, "text/html; charset=utf-8", "public, max-age=60")
    objects["lab/index.html"] = (lab_html_bytes, "text/html; charset=utf-8", "public, max-age=60")

    evo_html_bytes = _to_cloud_html(BASE_DIR / "evolution.html")
    objects["evolution"] = (evo_html_bytes, "text/html; charset=utf-8", "public, max-age=60")
    objects["evolution/index.html"] = (evo_html_bytes, "text/html; charset=utf-8", "public, max-age=60")

    stats = {
        "phase2_sims": len(exps),
        "phase3_ramp_sims": len(ramp_runs),
        "phase4_evolution_sims": int(evo_data.get("total_window_simulations", 0)),
        "notebook_entries": len(notes),
        "detail_chunks": len(chunks),
        "total_s3_objects": len(objects),
        "lab_state_kb": round(len(lab_state_bytes) / 1024, 1),
        "evolution_kb": round(len(evo_bytes) / 1024, 1),
    }
    return objects, stats


def deploy_to_aws(objects: dict[str, tuple[bytes, str, str]]) -> str:
    import boto3

    load_dotenv(BASE_DIR / ".env")
    s3 = boto3.client("s3", region_name=REGION)
    cf = boto3.client("cloudfront", region_name=REGION)

    # 1. Remove any personal share-purchase objects from S3
    existing_objs = s3.list_objects_v2(Bucket=BUCKET_NAME).get("Contents", [])
    for obj in existing_objs:
        key = obj["Key"]
        if "portfolio" in key.lower():
            s3.delete_object(Bucket=BUCKET_NAME, Key=key)
            print(f"[S3] Deleted personal portfolio file: s3://{BUCKET_NAME}/{key}")

    # 2. Upload all static Lab & Evolution objects
    for key, (body, content_type, cache_ctrl) in objects.items():
        s3.put_object(
            Bucket=BUCKET_NAME,
            Key=key,
            Body=body,
            ContentType=content_type,
            CacheControl=cache_ctrl,
        )
    print(f"[S3] Uploaded {len(objects)} static Lab & Evolution objects to s3://{BUCKET_NAME}/")

    # 3. Locate existing CloudFront distribution, enable Compress=True, and invalidate /*
    origin_domain = f"{BUCKET_NAME}.s3.{REGION}.amazonaws.com"
    dist_id = None
    domain_name = None
    for dist in cf.list_distributions().get("DistributionList", {}).get("Items", []):
        for orig in dist.get("Origins", {}).get("Items", []):
            if orig.get("DomainName") == origin_domain:
                dist_id = dist["Id"]
                domain_name = dist["DomainName"]
                break
        if dist_id:
            break

    if not dist_id:
        raise RuntimeError(f"Could not find CloudFront distribution for {origin_domain}")

    cfg_resp = cf.get_distribution_config(Id=dist_id)
    etag = cfg_resp["ETag"]
    dist_cfg = cfg_resp["DistributionConfig"]
    changed_cf = False
    if not dist_cfg["DefaultCacheBehavior"].get("Compress", False):
        dist_cfg["DefaultCacheBehavior"]["Compress"] = True
        changed_cf = True
    if dist_cfg.get("Comment") != "SP500 Autonomous Strategy & ML Lab":
        dist_cfg["Comment"] = "SP500 Autonomous Strategy & ML Lab"
        changed_cf = True
    if changed_cf:
        cf.update_distribution(Id=dist_id, IfMatch=etag, DistributionConfig=dist_cfg)
        print(f"[CloudFront] Enabled automatic Gzip/Brotli compression on distribution {dist_id}")

    inv = cf.create_invalidation(
        DistributionId=dist_id,
        InvalidationBatch={
            "Paths": {"Quantity": 1, "Items": ["/*"]},
            "CallerReference": f"lab-evo-deploy-{int(time.time())}",
        },
    )
    print(f"[CloudFront] Created cache invalidation {inv['Invalidation']['Id']} for /*")
    return f"https://{domain_name}"


def verify_bundle(objects: dict[str, tuple[bytes, str, str]]) -> None:
    """Verify strict JSON compliance and execute BOTH lab.html and evolution.html in Node.js."""
    import re
    import subprocess

    for key, (body, content_type, _) in objects.items():
        if content_type == "application/json":
            json.loads(
                body.decode("utf-8"),
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Invalid JSON token {c} in {key}")),
            )

    files_js_dict = json.dumps({
        "/lab_state.json": objects["lab_state.json"][0].decode("utf-8"),
        "/model_predictions_2026.json": objects["model_predictions_2026.json"][0].decode("utf-8"),
        "/ramp_50_to_500_study.json": objects["ramp_50_to_500_study.json"][0].decode("utf-8"),
        "/rolling_5yr_evolution.json": objects["rolling_5yr_evolution.json"][0].decode("utf-8"),
        "/details/chunk_17.json": objects["details/chunk_17.json"][0].decode("utf-8"),
    })

    # 1. Verify /lab (index.html)
    lab_html = objects["index.html"][0].decode("utf-8")
    assert "/portfolio" not in lab_html, "Unexpected /portfolio reference in lab cloud HTML!"
    assert "window.CLOUD_STATIC_MODE = true;" in lab_html, "Missing CLOUD_STATIC_MODE in lab!"

    lab_ids = sorted(set(re.findall(r'id="([^"]+)"', lab_html)))
    lab_scripts = re.findall(r"<script>(.*?)</script>", lab_html, re.S)
    lab_harness = (
        "const validIds = new Set(" + json.dumps(lab_ids) + ");\n"
        "const files = " + files_js_dict + ";\n"
        "const els = {};\n"
        "for (const id of validIds) {\n"
        "  els[id] = { id, textContent: '', innerHTML: '', value: id==='filterFamily'?'all':(id==='sortMetric'?'filament_score':(id==='rampScheduleFilter'?'ramp_50_500_exp':'')), style: {}, className: '', classList: { toggle: () => {} }, getContext: () => ({}), scrollIntoView: () => {} };\n"
        "}\n"
        "global.window = { location: { hostname: 'd34da6h6uhivj0.cloudfront.net', href: 'https://d34da6h6uhivj0.cloudfront.net/' }, innerWidth: 390 };\n"
        "global.navigator = {};\n"
        "global.document = { getElementById: (id) => (id in els ? els[id] : null), addEventListener: () => {} };\n"
        "global.Chart = function(ctx, cfg) { this.data = cfg.data; this.update = () => {}; this.destroy = () => {}; };\n"
        "global.fetch = async (url) => {\n"
        "  if (!(url in files)) throw new Error('Missing mock URL: ' + url);\n"
        "  return { ok: true, json: async () => JSON.parse(files[url]) };\n"
        "};\n"
        + "\n".join(lab_scripts) + "\n"
        "(async () => {\n"
        "  await new Promise(r => setTimeout(r, 150));\n"
        "  await inspectExperiment(1766);\n"
        "  const modal1766 = els.expModalContent.innerHTML.includes('Plain-English Strategy Decoder');\n"
        "  inspectRampRun(97);\n"
        "  const modalRamp97 = els.expModalContent.innerHTML.includes('Phase 3 Run #97');\n"
        "  console.log(JSON.stringify({ kpiCount: els.kpiCount.textContent, status: els.liveStatusText.textContent, rampShown: els.rampCountLbl.textContent, mondayHasCRL: els.mondayLivePicksBox.innerHTML.includes('CRL'), notes: els.noteCountLbl.textContent, modal1766, modalRamp97 }));\n"
        "})();\n"
    )
    proc_lab = subprocess.run(["node"], input=lab_harness.encode("utf-8"), capture_output=True)
    if proc_lab.returncode != 0:
        raise RuntimeError(f"Lab HTML JS runtime check failed:\n{proc_lab.stderr.decode('utf-8')}")
    out_lab = json.loads(proc_lab.stdout.decode("utf-8").strip().splitlines()[-1])
    print(f"[Verify /lab] {out_lab}")
    assert "3,821" in out_lab["kpiCount"], f"Expected 3,821 combined runs, got {out_lab['kpiCount']}"
    assert out_lab["rampShown"] == "60 of 180", f"Expected 60 of 180 ramp rows, got {out_lab['rampShown']}"
    assert out_lab["mondayHasCRL"], "Monday $500 plan failed to render #1 CRL!"
    assert out_lab["modal1766"] and out_lab["modalRamp97"], "Modal decoder verification failed!"

    # 2. Verify /evolution (evolution.html)
    evo_html = objects["evolution"][0].decode("utf-8")
    assert "/portfolio" not in evo_html, "Unexpected /portfolio reference in evolution cloud HTML!"
    assert "window.CLOUD_STATIC_MODE = true;" in evo_html, "Missing CLOUD_STATIC_MODE in evolution!"

    evo_ids = sorted(set(re.findall(r'id="([^"]+)"', evo_html)))
    evo_scripts = re.findall(r"<script>(.*?)</script>", evo_html, re.S)
    evo_harness = (
        "const validIds = new Set(" + json.dumps(evo_ids) + ");\n"
        "const files = " + files_js_dict + ";\n"
        "const els = {};\n"
        "for (const id of validIds) {\n"
        "  els[id] = { id, textContent: '', innerHTML: '', value: id==='trajCountSelect'?'8':'', style: {}, className: '', classList: { toggle: () => {} }, getContext: () => ({}), scrollIntoView: () => {} };\n"
        "}\n"
        "global.window = { location: { hostname: 'd34da6h6uhivj0.cloudfront.net', href: 'https://d34da6h6uhivj0.cloudfront.net/evolution' }, innerWidth: 390 };\n"
        "global.navigator = {};\n"
        "global.document = { getElementById: (id) => (id in els ? els[id] : null), addEventListener: () => {} };\n"
        "global.Chart = function(ctx, cfg) { this.data = cfg.data; this.update = () => {}; this.destroy = () => {}; };\n"
        "global.fetch = async (url) => {\n"
        "  if (!(url in files)) throw new Error('Missing mock URL: ' + url);\n"
        "  return { ok: true, json: async () => JSON.parse(files[url]) };\n"
        "};\n"
        + "\n".join(evo_scripts) + "\n"
        "(async () => {\n"
        "  await new Promise(r => setTimeout(r, 150));\n"
        "  console.log(JSON.stringify({ kpiSimCount: els.kpiSimCount.textContent, modernKing: els.kpiModernKing.textContent, rideTop5: els.kpiRideTop5.textContent, swimlaneWindows: (els.swimlaneMatrixBody.innerHTML.match(/<tr/g) || []).length, scorecardRows: (els.oosScorecardBody.innerHTML.match(/<tr/g) || []).length }));\n"
        "})();\n"
    )
    proc_evo = subprocess.run(["node"], input=evo_harness.encode("utf-8"), capture_output=True)
    if proc_evo.returncode != 0:
        raise RuntimeError(f"Evolution HTML JS runtime check failed:\n{proc_evo.stderr.decode('utf-8')}")
    out_evo = json.loads(proc_evo.stdout.decode("utf-8").strip().splitlines()[-1])
    print(f"[Verify /evolution] {out_evo}")
    assert out_evo["kpiSimCount"] == "1,496 Runs", f"Expected 1,496 Runs, got {out_evo['kpiSimCount']}"
    assert out_evo["swimlaneWindows"] == 22, f"Expected 22 swimlane windows, got {out_evo['swimlaneWindows']}"
    assert out_evo["scorecardRows"] >= 8, f"Expected >=8 OOS scorecard rows, got {out_evo['scorecardRows']}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Build in memory and verify without AWS upload")
    args = parser.parse_args()

    objs, stats = build_static_bundle()
    verify_bundle(objs)
    print(f"[Build] Verified static Lab + Evolution bundle in memory: {stats}")

    if not args.dry_run:
        live_url = deploy_to_aws(objs)
        print(f"[Live] Root URL:      {live_url}")
        print(f"[Live] /lab URL:      {live_url}/lab")
        print(f"[Live] /evolution URL:{live_url}/evolution")
