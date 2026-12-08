"""
download_archive.py

Download daily CSV.GZ files for chosen OpenAQ locations from the public
OpenAQ S3 archive (no AWS account or API key needed).

Layout (from OpenAQ docs):
  s3://openaq-data-archive/records/csv.gz/locationid=<ID>/year=<YYYY>/month=<MM>/
      location-<ID>-<YYYYMMDD>.csv.gz

Usage examples:
  python scripts/download_archive.py --list-only          # just see what exists
  python scripts/download_archive.py                      # download everything
  python scripts/download_archive.py --locations 3459 --start-year 2024

Requires: pip install boto3 pandas
"""
import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "openaq-data-archive"
PREFIX = "records/csv.gz/locationid={loc}/year={year}/"
DATE_RE = re.compile(r"location-\d+-(\d{8})\.csv\.gz$")


def make_client():
    return boto3.client(
        "s3",
        region_name="us-east-1",
        config=Config(signature_version=UNSIGNED,
                      retries={"max_attempts": 8, "mode": "standard"}),
    )


def list_objects(s3, loc, year):
    """Return list of dicts {key, size, date} for one location-year."""
    out = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET,
                                   Prefix=PREFIX.format(loc=loc, year=year)):
        for obj in page.get("Contents", []):
            m = DATE_RE.search(obj["Key"])
            if m:
                out.append({"location_id": loc, "year": year,
                            "key": obj["Key"], "size": obj["Size"],
                            "date": pd.to_datetime(m.group(1), format="%Y%m%d")})
    return out


def download_one(s3, item, out_dir):
    dest = Path(out_dir) / f"location_{item['location_id']}" / f"year={item['year']}" \
        / Path(item["key"]).name
    if dest.exists() and dest.stat().st_size == item["size"]:
        return "skipped"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    s3.download_file(BUCKET, item["key"], str(tmp))
    tmp.replace(dest)
    return "downloaded"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--locations", type=int, nargs="+", default=[3459, 3460])
    ap.add_argument("--start-year", type=int, default=2017)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--out", default="data/raw/openaq_archive")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()

    s3 = make_client()
    items = []
    for loc in args.locations:
        for year in range(args.start_year, args.end_year + 1):
            items += list_objects(s3, loc, year)

    if not items:
        sys.exit("No files found. The bucket layout may differ from the docs.\n"
                 "Check with: aws s3 ls --no-sign-request "
                 "s3://openaq-data-archive/records/csv.gz/locationid=3459/")

    df = pd.DataFrame(items)
    summary = (df.groupby(["location_id", "year"])
                 .agg(files=("key", "count"),
                      first_day=("date", "min"),
                      last_day=("date", "max"),
                      total_mb=("size", lambda s: round(s.sum() / 1e6, 2)))
                 .reset_index())
    print("\nFiles available in the archive (one file = one day):")
    print(summary.to_string(index=False))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["date"]).to_csv(out_dir / "manifest.csv", index=False)

    if args.list_only:
        print(f"\nManifest saved to {out_dir / 'manifest.csv'}. Nothing downloaded.")
        return

    print(f"\nDownloading {len(df)} files with {args.workers} workers...")
    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(download_one, s3, it, out_dir): it for it in items}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                counts[fut.result()] += 1
            except Exception as e:
                counts["failed"] += 1
                failed.append((futures[fut]["key"], str(e)))
            if i % 200 == 0:
                print(f"  {i}/{len(items)}  {counts}")

    print("\nDone:", counts)
    if failed:
        pd.DataFrame(failed, columns=["key", "error"]).to_csv(
            out_dir / "failed.csv", index=False)
        print(f"{len(failed)} failures saved to {out_dir / 'failed.csv'}. "
              "Re-run the script; finished files are skipped.")


if __name__ == "__main__":
    main()