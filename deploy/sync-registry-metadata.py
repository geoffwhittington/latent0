#!/usr/bin/env python3
"""Sync small registry metadata (aliases.json, coordinator.pub, manifests/*.json)
from a GCS bucket into LATENT0_REGISTRY_DIR without downloading heavy cdn/shards/.

Uses only Python 3 stdlib and the GCS JSON API. Works with public buckets as well
as private buckets when running on GCE (automatically fetches an OAuth2 token from
the instance metadata server if available).
"""

import json
import os
import pathlib
import sys
import urllib.error
import urllib.parse
import urllib.request

METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/"
    "service-accounts/default/token"
)
GCS_JSON_API = "https://storage.googleapis.com/storage/v1/b"


def get_gce_token() -> str | None:
    req = urllib.request.Request(
        METADATA_TOKEN_URL,
        headers={"Metadata-Flavor": "Google"},
    )
    try:
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("access_token")
    except Exception:
        return None


def gcs_get(url: str, token: str | None) -> bytes:
    headers = {"User-Agent": "latent0-registry-sync/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        # If the GCE token lacks storage scope on a public bucket, retry unauthenticated
        if token and exc.code in (401, 403):
            req_pub = urllib.request.Request(url, headers={"User-Agent": "latent0-registry-sync/1.0"})
            with urllib.request.urlopen(req_pub, timeout=30) as resp:
                return resp.read()
        raise


def list_objects(bucket: str, token: str | None) -> list[dict]:
    items: list[dict] = []
    page_token: str | None = None
    while True:
        params: dict[str, str] = {"fields": "items(name,size),nextPageToken"}
        if page_token:
            params["pageToken"] = page_token
        url = f"{GCS_JSON_API}/{urllib.parse.quote(bucket, safe='')}/o?{urllib.parse.urlencode(params)}"
        payload = json.loads(gcs_get(url, token).decode("utf-8"))
        items.extend(payload.get("items", []))
        page_token = payload.get("nextPageToken")
        if not page_token:
            break
    return items


def wants_object(name: str) -> bool:
    if name in ("aliases.json", "coordinator.pub"):
        return True
    if name.startswith("manifests/") and name.endswith(".json") and "/" not in name[len("manifests/"):]:
        return True
    return False


def download_object(bucket: str, name: str, dest: pathlib.Path, token: str | None) -> None:
    url = (
        f"{GCS_JSON_API}/{urllib.parse.quote(bucket, safe='')}/o/"
        f"{urllib.parse.quote(name, safe='')}?alt=media"
    )
    data = gcs_get(url, token)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def main() -> None:
    raw_bucket = os.environ.get("LATENT0_REGISTRY_BUCKET", "").strip()
    if not raw_bucket:
        print("LATENT0_REGISTRY_BUCKET not set; skipping metadata sync.")
        return
    bucket = raw_bucket.removeprefix("gs://").strip("/")
    dest_root = pathlib.Path(os.environ.get("LATENT0_REGISTRY_DIR", "/var/lib/latent0/registry"))
    dest_root.mkdir(parents=True, exist_ok=True)

    token = get_gce_token()
    try:
        objects = list_objects(bucket, token)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            print(f"warning: registry bucket gs://{bucket} not found yet; skipping sync.", file=sys.stderr)
            return
        print(f"warning: failed to list gs://{bucket} (HTTP {exc.code}); keeping existing local metadata.", file=sys.stderr)
        return
    except Exception as exc:
        print(f"warning: failed to reach gs://{bucket} ({exc}); keeping existing local metadata.", file=sys.stderr)
        return

    fetched = 0
    skipped = 0
    for obj in objects:
        name = obj.get("name", "")
        if not wants_object(name):
            continue
        size = int(obj.get("size", -1))
        dest = dest_root / name
        # Immutable content-addressed manifests: skip if local copy has matching size
        if name.startswith("manifests/") and dest.is_file() and size >= 0 and dest.stat().st_size == size:
            skipped += 1
            continue
        download_object(bucket, name, dest, token)
        fetched += 1

    print(f"registry metadata sync from gs://{bucket}: fetched={fetched}, unchanged={skipped}")


if __name__ == "__main__":
    main()
