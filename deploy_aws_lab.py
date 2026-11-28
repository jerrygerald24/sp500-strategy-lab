"""
Build and deploy the standalone S&P 500 Autonomous Strategy & ML Lab to the existing
AWS S3 + CloudFront site (https://d34da6h6uhivj0.cloudfront.net) with ZERO personal
portfolio / share-purchase data included.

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


def build_static_bundle() -> tuple[dict[str, tuple[bytes, str, str]], dict]:
    """
    Build all static S3 objects in memory.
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

    lab_state_bytes = json.dumps(lab_state, separators=(",", ":")).encode("utf-8")
    objects["lab_state.json"] = (lab_state_bytes, "application/json", "public, max-age=300")

    for chunk_idx, mapping in sorted(chunks.items()):
        c_bytes = json.dumps(mapping, separators=(",", ":")).encode("utf-8")
        objects[f"details/chunk_{chunk_idx}.json"] = (c_bytes, "application/json", "public, max-age=3600")

    pred_src = RESULTS_DIR / "model_predictions_2026.json"
    preds = json.loads(pred_src.read_text(encoding="utf-8")) if pred_src.exists() else {"models": []}
    pred_bytes = json.dumps(preds, separators=(",", ":")).encode("utf-8")
    objects["model_predictions_2026.json"] = (pred_bytes, "application/json", "public, max-age=300")

    raw_html = (BASE_DIR / "lab.html").read_text(encoding="utf-8")
    cloud_html = raw_html.replace(
        "<!-- CLOUD_MODE_MARKER -->",
        "<script>window.CLOUD_STATIC_MODE = true;</script>",
    )
    nav_start = cloud_html.find('<select id="localNavSelect"')
    if nav_start != -1:
        nav_end = cloud_html.find("</select>", nav_start)
        if nav_end != -1:
            cloud_html = cloud_html[:nav_start] + cloud_html[nav_end + len("</select>"):]

    html_bytes = cloud_html.encode("utf-8")
    objects["index.html"] = (html_bytes, "text/html; charset=utf-8", "public, max-age=60")
    objects["lab"] = (html_bytes, "text/html; charset=utf-8", "public, max-age=60")
    objects["lab/index.html"] = (html_bytes, "text/html; charset=utf-8", "public, max-age=60")

    stats = {
        "simulations": len(exps),
        "notebook_entries": len(notes),
        "detail_chunks": len(chunks),
        "total_objects": len(objects),
        "lab_state_kb": round(len(lab_state_bytes) / 1024, 1),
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

    # 2. Upload all static Lab objects
    for key, (body, content_type, cache_ctrl) in objects.items():
        s3.put_object(
            Bucket=BUCKET_NAME,
            Key=key,
            Body=body,
            ContentType=content_type,
            CacheControl=cache_ctrl,
        )
    print(f"[S3] Uploaded {len(objects)} static Lab objects to s3://{BUCKET_NAME}/")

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
            "CallerReference": f"lab-deploy-{int(time.time())}",
        },
    )
    print(f"[CloudFront] Created cache invalidation {inv['Invalidation']['Id']} for /*")
    return f"https://{domain_name}"


def verify_bundle(objects: dict[str, tuple[bytes, str, str]]) -> None:
    """Verify strict JSON compliance and run the cloud HTML JS in Node to confirm all runs render."""
    import re
    import subprocess

    for key, (body, content_type, _) in objects.items():
        if content_type == "application/json":
            json.loads(
                body.decode("utf-8"),
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Invalid JSON token {c} in {key}")),
            )

    html = objects["index.html"][0].decode("utf-8")
    assert "/portfolio" not in html, "Unexpected /portfolio reference in cloud HTML!"
    assert "window.CLOUD_STATIC_MODE = true;" in html, "Missing CLOUD_STATIC_MODE flag!"

    ids = sorted(set(re.findall(r'id="([^"]+)"', html)))
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    js_harness = (
        "const validIds = new Set(" + json.dumps(ids) + ");\n"
        "const files = {\n"
        "  '/lab_state.json': " + json.dumps(objects["lab_state.json"][0].decode("utf-8")) + ",\n"
        "  '/model_predictions_2026.json': " + json.dumps(objects["model_predictions_2026.json"][0].decode("utf-8")) + ",\n"
        "  '/details/chunk_17.json': " + json.dumps(objects["details/chunk_17.json"][0].decode("utf-8")) + "\n"
        "};\n"
        "const els = {};\n"
        "for (const id of validIds) {\n"
        "  els[id] = { id, textContent: '', innerHTML: '', value: id==='filterFamily'?'all':(id==='sortMetric'?'filament_score':''), style: {}, className: '', getContext: () => ({}) };\n"
        "}\n"
        "global.window = { location: { hostname: 'd34da6h6uhivj0.cloudfront.net', href: 'https://d34da6h6uhivj0.cloudfront.net/' }, innerWidth: 390 };\n"
        "global.navigator = {};\n"
        "global.document = { getElementById: (id) => (id in els ? els[id] : null), addEventListener: () => {} };\n"
        "global.Chart = function(ctx, cfg) { this.data = cfg.data; this.update = () => {}; this.destroy = () => {}; };\n"
        "global.fetch = async (url) => {\n"
        "  if (!(url in files)) throw new Error('Missing mock URL: ' + url);\n"
        "  return { ok: true, json: async () => JSON.parse(files[url]) };\n"
        "};\n"
        + "\n".join(scripts) + "\n"
        "(async () => {\n"
        "  await new Promise(r => setTimeout(r, 150));\n"
        "  await inspectExperiment(1766);\n"
        "  console.log(JSON.stringify({ kpiCount: els.kpiCount.textContent, status: els.liveStatusText.textContent, best: els.kpiBestId.textContent, lbCount: els.lbCountLbl.textContent, notes: els.noteCountLbl.textContent, modalOk: els.expModalContent.innerHTML.includes('Simulation #1766') }));\n"
        "})();\n"
    )
    proc = subprocess.run(["node"], input=js_harness.encode("utf-8"), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Cloud HTML JS runtime check failed:\n{proc.stderr.decode('utf-8')}")
    out = json.loads(proc.stdout.decode("utf-8").strip().splitlines()[-1])
    print(f"[Verify] Simulated browser render OK: {out}")
    assert not out["kpiCount"].startswith("0 "), f"Expected non-zero runs, got {out['kpiCount']}"
    assert out["modalOk"], "Modal inspection failed for #1766!"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Build in memory and verify without AWS upload")
    args = parser.parse_args()

    objs, stats = build_static_bundle()
    verify_bundle(objs)
    print(f"[Build] Verified static Lab bundle in memory: {stats}")

    if not args.dry_run:
        live_url = deploy_to_aws(objs)
        print(f"[Live] Root URL: {live_url}")
        print(f"[Live] /lab URL: {live_url}/lab")
