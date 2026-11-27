"""
Deploy the Weekly Portfolio page to a private AWS S3 bucket behind CloudFront (OAC)
and create an invite-only AWS Cognito User Pool.
"""
import json
import sqlite3
import time
from pathlib import Path

import boto3
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DB_PATH = BASE_DIR / "portfolio.db"
BUCKET_NAME = "sp500-weekly-portfolio-736334502569"
REGION = "us-east-1"


def export_portfolio_json() -> dict:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    lots = [dict(r) for r in conn.execute("SELECT * FROM lots ORDER BY status ASC, appreciation_pct DESC").fetchall()]
    txs = [dict(r) for r in conn.execute("SELECT * FROM transactions ORDER BY id DESC").fetchall()]
    conn.close()

    total_invested = sum(l["shares"] * l["buy_price"] for l in lots)
    open_val = sum(l["shares"] * l["current_price"] for l in lots if l["status"] == "OPEN")
    sold_val = sum(l["shares"] * (l["sell_price"] or 0) for l in lots if l["status"] == "SOLD")
    current_value = open_val + sold_val
    profit = current_value - total_invested
    roi_pct = (profit / total_invested * 100.0) if total_invested > 0 else 0.0
    return {
        "summary": {
            "total_invested": round(total_invested, 2),
            "current_value": round(current_value, 2),
            "open_value": round(open_val, 2),
            "sold_proceeds": round(sold_val, 2),
            "profit": round(profit, 2),
            "roi_pct": round(roi_pct, 2),
            "open_count": sum(1 for l in lots if l["status"] == "OPEN"),
            "sold_count": sum(1 for l in lots if l["status"] == "SOLD"),
        },
        "lots": lots,
        "transactions": txs,
    }


def ensure_bucket_and_upload(s3, data: dict) -> None:
    try:
        s3.head_bucket(Bucket=BUCKET_NAME)
    except Exception:
        s3.create_bucket(Bucket=BUCKET_NAME)
        s3.put_public_access_block(
            Bucket=BUCKET_NAME,
            PublicAccessBlockConfiguration={
                "BlockPublicAcls": True,
                "IgnorePublicAcls": True,
                "BlockPublicPolicy": True,
                "RestrictPublicBuckets": True,
            },
        )

    html = (BASE_DIR / "portfolio.html").read_text(encoding="utf-8")
    html = html.replace("fetch('/api/portfolio')", "fetch('portfolio_data.json')")
    s3.put_object(Bucket=BUCKET_NAME, Key="index.html", Body=html.encode("utf-8"), ContentType="text/html")
    s3.put_object(Bucket=BUCKET_NAME, Key="portfolio_data.json", Body=json.dumps(data).encode("utf-8"), ContentType="application/json")
    print(f"[S3] Uploaded index.html and portfolio_data.json to s3://{BUCKET_NAME}/")


def ensure_cloudfront(cf, s3) -> str:
    origin_domain = f"{BUCKET_NAME}.s3.{REGION}.amazonaws.com"
    for dist in cf.list_distributions().get("DistributionList", {}).get("Items", []):
        for orig in dist.get("Origins", {}).get("Items", []):
            if orig.get("DomainName") == origin_domain:
                return f"https://{dist['DomainName']}"

    oac = None
    for item in cf.list_origin_access_controls().get("OriginAccessControlList", {}).get("Items", []):
        if item["Name"] == f"{BUCKET_NAME}-oac":
            oac = item["Id"]
            break
    if not oac:
        oac = cf.create_origin_access_control(
            OriginAccessControlConfig={
                "Name": f"{BUCKET_NAME}-oac",
                "OriginAccessControlOriginType": "s3",
                "SigningBehavior": "always",
                "SigningProtocol": "sigv4",
            }
        )["OriginAccessControl"]["Id"]

    dist = cf.create_distribution(
        DistributionConfig={
            "CallerReference": f"{BUCKET_NAME}-{int(time.time())}",
            "Comment": "SP500 Weekly Portfolio",
            "Enabled": True,
            "DefaultRootObject": "index.html",
            "Origins": {
                "Quantity": 1,
                "Items": [{
                    "Id": "s3-origin",
                    "DomainName": origin_domain,
                    "OriginAccessControlId": oac,
                    "S3OriginConfig": {"OriginAccessIdentity": ""},
                }],
            },
            "DefaultCacheBehavior": {
                "TargetOriginId": "s3-origin",
                "ViewerProtocolPolicy": "redirect-to-https",
                "AllowedMethods": {
                    "Quantity": 2,
                    "Items": ["GET", "HEAD"],
                    "CachedMethods": {"Quantity": 2, "Items": ["GET", "HEAD"]},
                },
                "ForwardedValues": {"QueryString": False, "Cookies": {"Forward": "none"}},
                "MinTTL": 0,
                "DefaultTTL": 60,
                "MaxTTL": 300,
            },
        }
    )["Distribution"]

    policy = {
        "Version": "2012-10-17",
        "Statement": [{
            "Sid": "AllowCloudFrontServicePrincipal",
            "Effect": "Allow",
            "Principal": {"Service": "cloudfront.amazonaws.com"},
            "Action": "s3:GetObject",
            "Resource": f"arn:aws:s3:::{BUCKET_NAME}/*",
            "Condition": {"StringEquals": {"AWS:SourceArn": dist["ARN"]}},
        }],
    }
    s3.put_bucket_policy(Bucket=BUCKET_NAME, Policy=json.dumps(policy))
    return f"https://{dist['DomainName']}"


def ensure_cognito(cognito) -> str:
    pool_name = "sp500-portfolio-users"
    for p in cognito.list_user_pools(MaxResults=20).get("UserPools", []):
        if p["Name"] == pool_name:
            return p["Id"]
    pool = cognito.create_user_pool(
        PoolName=pool_name,
        AdminCreateUserConfig={"AllowAdminCreateUserOnly": True},
        AutoVerifiedAttributes=["email"],
        UsernameAttributes=["email"],
    )["UserPool"]
    return pool["Id"]


if __name__ == "__main__":
    s3 = boto3.client("s3", region_name=REGION)
    cf = boto3.client("cloudfront", region_name=REGION)
    cognito = boto3.client("cognito-idp", region_name=REGION)

    data = export_portfolio_json()
    ensure_bucket_and_upload(s3, data)
    url = ensure_cloudfront(cf, s3)
    pool_id = ensure_cognito(cognito)
    print(f"[CloudFront] Live URL: {url}")
    print(f"[Cognito] Invite-only User Pool ID: {pool_id}")
