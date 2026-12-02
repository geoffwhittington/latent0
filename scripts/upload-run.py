#!/usr/bin/env python3
"""Upload a Latent0 benchmark artifact directory to gs://runs.latent0.com/YYYY/MM/DD/<run-uid>/
with details.txt, and update hierarchical CSV indexes:
  - gs://runs.latent0.com/all.csv
  - gs://runs.latent0.com/YYYY/runs.csv
  - gs://runs.latent0.com/YYYY/MM/runs.csv
  - gs://runs.latent0.com/YYYY/MM/DD/runs.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime
import io
import json
import pathlib
import re
import subprocess
import tempfile
import uuid

CSV_COLUMNS = [
    "run_uid",
    "date_utc",
    "uploaded_at_utc",
    "gcs_path",
    "url",
    "title",
    "status",
    "verdict",
    "model",
    "model_key",
    "kernel_mode",
    "label",
    "git_commit",
    "ctrl_machine",
    "worker_profile",
    "worker_machine",
    "worker_count",
    "draft_model",
    "decode_tok_s",
    "decode_ms_per_tok",
    "e2e_tok_s",
    "ttft_ms",
    "worker_compute_ms_tok",
    "net_rtt_ms_tok",
    "straggler_ms_tok",
    "client_overhead_ms_tok",
    "rounds_per_tok",
    "bytes_per_tok",
    "peak_ram_mib",
    "ctrl_verifier_ram_mib",
    "net_bytes_total",
    "receipts_verified",
    "verification_failures",
    "cloud_cost_usd",
    "run_wall_s",
    "tests_passed",
    "tests_total",
    "what_we_did",
    "what_next",
]


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def _profile_machine(profile: str) -> str:
    if not profile:
        return ""
    p = pathlib.Path(__file__).resolve().parent.parent / "worker-profiles" / f"{profile}.env"
    if not p.is_file():
        return ""
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("GCE_MACHINE_TYPE=") or line.startswith("MACHINE_TYPE="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _fmt_num(val: object, digits: int | None = None) -> str:
    if val is None or val == "":
        return ""
    try:
        f = float(val)
        if digits is not None:
            return f"{f:.{digits}f}"
        if f.is_integer():
            return str(int(f))
        return f"{f:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return str(val)


def extract_breakdown_from_reports(run_dir: pathlib.Path, scen_dir: pathlib.Path) -> dict:
    """Extract per-token timing breakdown (worker compute, net RTT, straggler, rounds, bytes)
    from the longest decode request report JSON inside scen_dir if present."""
    out: dict = {}
    best_tokens = -1
    best_ss = None
    best_gen = 0
    for rp in sorted(scen_dir.glob("*.json")):
        if rp.name == "summary.json":
            continue
        try:
            d = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        st = d.get("stats") or {}
        ss = st.get("secret_sharing") or {}
        gen = int(d.get("generated_tokens") or 0)
        if ss and gen >= best_tokens:
            best_tokens = gen
            best_ss = ss
            best_gen = gen
    if best_ss and best_gen > 0:
        # Decode breakdown uses total timing divided by decode+prefill or decode-specific fields
        # when instrumented, falling back to per-round averages × rounds/tok.
        rounds = float(best_ss.get("rounds") or 0)
        prefill_rounds = float(best_ss.get("prefill_rounds") or 0)
        dec_rounds = max(0.0, rounds - prefill_rounds)
        toks_for_dec = max(1, best_gen - 1) if prefill_rounds > 0 and best_gen > 1 else max(1, best_gen)
        if dec_rounds > 0:
            out["rounds_per_tok"] = round(dec_rounds / toks_for_dec, 1)
        elif rounds > 0:
            out["rounds_per_tok"] = round(rounds / max(1, best_gen), 1)

        # Detailed instrumentation fields (if present in ss stats)
        # Prefer explicit decode breakdown fields if emitted; otherwise use total / generated_tokens
        wc_s = best_ss.get("decode_worker_compute_s")
        net_s = best_ss.get("decode_net_rtt_s")
        strag_s = best_ss.get("decode_straggler_s")
        if wc_s is not None:
            out["worker_compute_ms_tok"] = round(float(wc_s) * 1000.0 / toks_for_dec, 2)
        elif best_ss.get("worker_compute_s") is not None:
            out["worker_compute_ms_tok"] = round(float(best_ss["worker_compute_s"]) * 1000.0 / max(1, best_gen), 2)

        if net_s is not None:
            out["net_rtt_ms_tok"] = round(float(net_s) * 1000.0 / toks_for_dec, 2)
        elif best_ss.get("net_rtt_s") is not None:
            out["net_rtt_ms_tok"] = round(float(best_ss["net_rtt_s"]) * 1000.0 / max(1, best_gen), 2)

        if strag_s is not None:
            out["straggler_ms_tok"] = round(float(strag_s) * 1000.0 / toks_for_dec, 2)
        elif best_ss.get("straggler_wait_s") is not None:
            out["straggler_ms_tok"] = round(float(best_ss["straggler_wait_s"]) * 1000.0 / max(1, best_gen), 2)

        b_up = float(best_ss.get("bytes_up") or 0)
        b_dn = float(best_ss.get("bytes_down") or 0)
        if b_up + b_dn > 0:
            out["bytes_per_tok"] = int((b_up + b_dn) / max(1, best_gen))

        ver = best_ss.get("verified") or {}
        if ver.get("receipts_verified") is not None:
            out["receipts_verified"] = int(ver["receipts_verified"])
    return out


def extract_ctrl_ram(run_dir: pathlib.Path) -> float | None:
    p = run_dir / "logs" / "ctrl" / "ctrl-process-ram.json"
    if not p.is_file():
        return None
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
        v = j.get("verifier") or j.get("api") or {}
        if "peak_ram_mib" in v:
            return float(v["peak_ram_mib"])
    except Exception:
        pass
    return None


def extract_draft_model(run_dir: pathlib.Path) -> str:
    boot = run_dir / "logs" / "ctrl" / "bootstrap.log"
    if boot.is_file():
        txt = boot.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"draft=([^\s\)]+)", txt)
        if m and m.group(1) != "none":
            return m.group(1)
    return ""


def build_csv_rows(
    run_dir: pathlib.Path,
    uid: str,
    date_prefix: str,
    uploaded_at: str,
    title: str,
    verdict: str,
    what_we_did: str,
    what_next: str,
    bucket: str,
    git_commit: str = "",
) -> list[dict[str, str]]:
    gcs_path = f"{bucket.rstrip('/')}/{date_prefix}/{uid}/"
    url = f"https://runs.latent0.com/{date_prefix}/{uid}/"
    ctrl_ram = extract_ctrl_ram(run_dir)
    draft_model = extract_draft_model(run_dir)
    summaries = sorted(run_dir.glob("*/summary.json"))

    if not summaries:
        return [
            {
                "run_uid": uid,
                "date_utc": date_prefix,
                "uploaded_at_utc": uploaded_at,
                "gcs_path": gcs_path,
                "url": url,
                "title": title,
                "status": "no_summary",
                "verdict": verdict or "unknown",
                "model": "",
                "model_key": "",
                "kernel_mode": "",
                "label": "",
                "git_commit": git_commit,
                "ctrl_machine": "",
                "worker_profile": "",
                "worker_machine": "",
                "worker_count": "",
                "draft_model": draft_model,
                "decode_tok_s": "",
                "decode_ms_per_tok": "",
                "e2e_tok_s": "",
                "ttft_ms": "",
                "worker_compute_ms_tok": "",
                "net_rtt_ms_tok": "",
                "straggler_ms_tok": "",
                "client_overhead_ms_tok": "",
                "rounds_per_tok": "",
                "bytes_per_tok": "",
                "peak_ram_mib": "",
                "ctrl_verifier_ram_mib": _fmt_num(ctrl_ram, 1),
                "net_bytes_total": "",
                "receipts_verified": "",
                "verification_failures": "",
                "cloud_cost_usd": "",
                "run_wall_s": "",
                "tests_passed": "",
                "tests_total": "",
                "what_we_did": what_we_did,
                "what_next": what_next,
            }
        ]

    rows: list[dict[str, str]] = []
    for idx, sj in enumerate(summaries):
        try:
            j = json.loads(sj.read_text(encoding="utf-8"))
        except Exception:
            continue
        m = j.get("metrics") or {}
        bd = extract_breakdown_from_reports(run_dir, sj.parent)
        passed = bool(j.get("passed"))
        status = "passed" if passed else "failed"
        row_verdict = verdict or ("good" if passed else "failed")
        row_uid = uid if len(summaries) == 1 else f"{uid}#{idx + 1}"
        wprof = j.get("worker_profile") or ""
        w_vms = j.get("worker_vms") or []
        w_machine = ""
        if w_vms and isinstance(w_vms, list) and isinstance(w_vms[0], dict):
            w_machine = w_vms[0].get("machine_type") or ""
        if not w_machine:
            w_machine = _profile_machine(wprof)

        # Receipts verified: sum across results if present, else fallback to report breakdown
        receipts_total = m.get("receipts_verified")
        if receipts_total is None:
            rsum = 0
            any_r = False
            for r in j.get("results") or []:
                rv = r.get("receipts_verified")
                if rv is not None:
                    rsum += int(rv)
                    any_r = True
            if any_r:
                receipts_total = rsum
            else:
                receipts_total = bd.get("receipts_verified")

        dec_ms = m.get("decode_ms_per_tok")
        wc_ms = bd.get("worker_compute_ms_tok")
        net_ms = bd.get("net_rtt_ms_tok")
        strag_ms = bd.get("straggler_ms_tok")
        client_oh = None
        if dec_ms is not None and wc_ms is not None and net_ms is not None:
            client_oh = round(max(0.0, float(dec_ms) - float(wc_ms) - float(net_ms) - float(strag_ms or 0.0)), 2)

        rows.append(
            {
                "run_uid": row_uid,
                "date_utc": date_prefix,
                "uploaded_at_utc": uploaded_at,
                "gcs_path": gcs_path,
                "url": url,
                "title": title,
                "status": status,
                "verdict": row_verdict,
                "model": str(j.get("hf_id") or ""),
                "model_key": str(j.get("model_key") or ""),
                "kernel_mode": str(j.get("kernel_mode") or ""),
                "label": str(j.get("label") or ""),
                "git_commit": git_commit,
                "ctrl_machine": str((j.get("ctrl_vm") or {}).get("machine_type") or ""),
                "worker_profile": str(wprof),
                "worker_machine": str(w_machine),
                "worker_count": _fmt_num(j.get("worker_count") or j.get("workers_online")),
                "draft_model": draft_model,
                "decode_tok_s": _fmt_num(m.get("decode_tok_per_s"), 3),
                "decode_ms_per_tok": _fmt_num(dec_ms, 2),
                "e2e_tok_s": _fmt_num(m.get("tok_per_s"), 3),
                "ttft_ms": _fmt_num(m.get("ttft_ms"), 1),
                "worker_compute_ms_tok": _fmt_num(wc_ms, 2),
                "net_rtt_ms_tok": _fmt_num(net_ms, 2),
                "straggler_ms_tok": _fmt_num(strag_ms, 2),
                "client_overhead_ms_tok": _fmt_num(client_oh, 2),
                "rounds_per_tok": _fmt_num(bd.get("rounds_per_tok"), 1),
                "bytes_per_tok": _fmt_num(bd.get("bytes_per_tok"), 0),
                "peak_ram_mib": _fmt_num(m.get("peak_ram_per_worker_mib"), 1),
                "ctrl_verifier_ram_mib": _fmt_num(ctrl_ram, 1),
                "net_bytes_total": _fmt_num(m.get("net_bytes_transferred"), 0),
                "receipts_verified": _fmt_num(receipts_total, 0),
                "verification_failures": _fmt_num(m.get("verification_failures"), 0),
                "cloud_cost_usd": _fmt_num(m.get("cloud_cost_usd"), 4),
                "run_wall_s": _fmt_num(j.get("run_wall_s") or m.get("total_execution_s"), 1),
                "tests_passed": _fmt_num(j.get("tests_passed"), 0),
                "tests_total": _fmt_num(j.get("tests_total"), 0),
                "what_we_did": what_we_did,
                "what_next": what_next,
            }
        )
    return rows


def upsert_gcs_csv(gcs_uri: str, new_rows: list[dict[str, str]]) -> int:
    """Download existing CSV at gcs_uri (if any), upsert new_rows keyed by run_uid, and upload."""
    existing: dict[str, dict[str, str]] = {}
    res = subprocess.run(
        ["gcloud", "storage", "cat", gcs_uri],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        reader = csv.DictReader(io.StringIO(res.stdout))
        for r in reader:
            k = (r.get("run_uid") or "").strip()
            if k:
                existing[k] = {col: r.get(col, "") for col in CSV_COLUMNS}

    for r in new_rows:
        existing[r["run_uid"]] = {col: r.get(col, "") for col in CSV_COLUMNS}

    ordered = sorted(
        existing.values(),
        key=lambda x: (x.get("date_utc", ""), x.get("uploaded_at_utc", ""), x.get("run_uid", "")),
    )

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(ordered)

    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as tf:
        tf.write(buf.getvalue())
        tmp_path = pathlib.Path(tf.name)
    try:
        subprocess.run(
            [
                "gcloud",
                "storage",
                "cp",
                "--cache-control=no-cache, max-age=0",
                "--content-type=text/csv; charset=utf-8",
                str(tmp_path),
                gcs_uri,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    return len(ordered)


def update_csv_indexes(bucket: str, date_prefix: str, rows: list[dict[str, str]]) -> dict[str, int]:
    """Update all.csv, YYYY/runs.csv, YYYY/MM/runs.csv, and YYYY/MM/DD/runs.csv."""
    parts = date_prefix.strip("/").split("/")
    if len(parts) != 3:
        raise ValueError(f"Expected YYYY/MM/DD date_prefix, got {date_prefix!r}")
    yyyy, mm, dd = parts
    b = bucket.rstrip("/")
    targets = [
        f"{b}/all.csv",
        f"{b}/{yyyy}/runs.csv",
        f"{b}/{yyyy}/{mm}/runs.csv",
        f"{b}/{yyyy}/{mm}/{dd}/runs.csv",
    ]
    counts: dict[str, int] = {}
    for uri in targets:
        counts[uri] = upsert_gcs_csv(uri, rows)
    return counts


def build_details(
    run_dir: pathlib.Path,
    uid: str,
    date_prefix: str,
    uploaded_at: str,
    title: str,
    verdict: str,
    what_we_did: str,
    what_next: str,
    notes: str,
    bucket: str,
) -> str:
    lines: list[str] = [
        f"Run UID:     {uid}",
        f"Date (UTC):  {date_prefix}",
        f"Uploaded At: {uploaded_at}",
        f"GCS Path:    {bucket.rstrip('/')}/{date_prefix}/{uid}/",
        f"URL:         https://runs.latent0.com/{date_prefix}/{uid}/",
        f"Source Dir:  {run_dir}",
        f"Title:       {title}",
        f"Verdict:     {verdict or 'unspecified'}",
    ]
    if what_we_did:
        lines.append(f"What We Did: {what_we_did}")
    if what_next:
        lines.append(f"What Next:   {what_next}")
    if notes:
        lines.append("")
        lines.append("Purpose / Notes:")
        for ln in notes.strip().splitlines():
            lines.append(f"  {ln}")

    summaries = sorted(run_dir.glob("*/summary.json"))
    if summaries:
        lines.append("")
        lines.append("Scenarios:")
        for sj in summaries:
            try:
                j = json.loads(sj.read_text(encoding="utf-8"))
                m = j.get("metrics", {})
                lines.append(
                    f"  - {j.get('label')} | model={j.get('hf_id')} ({j.get('kernel_mode')}) "
                    f"| pass={j.get('passed')} ({j.get('tests_passed')}/{j.get('tests_total')}) "
                    f"| workers={j.get('workers_online')} "
                    f"| decode={m.get('decode_tok_per_s')} tok/s ({m.get('decode_ms_per_tok')} ms/tok) "
                    f"| e2e={m.get('tok_per_s')} tok/s | TTFT={m.get('ttft_ms')} ms "
                    f"| total={m.get('total_execution_s')}s | verif_fail={m.get('verification_failures')}"
                )
            except Exception as e:
                lines.append(f"  - {sj.parent.name}: (failed to parse summary.json: {e})")

    sm = run_dir / "summary.md"
    if sm.is_file():
        lines.append("")
        lines.append("=== summary.md ===")
        lines.append(sm.read_text(encoding="utf-8").strip())

    files = sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*") if p.is_file())
    lines.append("")
    lines.append(f"Files ({len(files)}):")
    for f in files[:200]:
        lines.append(f"  {f}")
    if len(files) > 200:
        lines.append(f"  ... ({len(files) - 200} more)")
    return "\n".join(lines) + "\n"


def upload_one(
    run_dir: pathlib.Path,
    title: str,
    notes: str,
    verdict: str = "",
    what_we_did: str = "",
    what_next: str = "",
    uid: str | None = None,
    date_prefix: str | None = None,
    bucket: str = "gs://runs.latent0.com",
    git_commit: str = "",
    skip_rsync: bool = False,
) -> tuple[str, dict[str, int]]:
    if not run_dir.is_dir():
        raise SystemExit(f"Run directory not found: {run_dir}")
    date_prefix = date_prefix or datetime.datetime.now(datetime.timezone.utc).strftime("%Y/%m/%d")
    uploaded_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", run_dir.name).strip("-") or "run"
    if not uid:
        # Reuse existing Run UID from details.txt if already uploaded before
        existing_details = run_dir / "details.txt"
        if existing_details.is_file():
            m = re.search(r"^Run UID:\s*(\S+)", existing_details.read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
            if m:
                uid = m.group(1)
    uid = uid or f"{slug}-{uuid.uuid4().hex[:8]}"
    git_commit = git_commit or _get_git_commit()

    if not skip_rsync:
        details_path = run_dir / "details.txt"
        details_path.write_text(
            build_details(
                run_dir, uid, date_prefix, uploaded_at, title, verdict, what_we_did, what_next, notes, bucket
            ),
            encoding="utf-8",
        )
        dest = f"{bucket.rstrip('/')}/{date_prefix}/{uid}"
        subprocess.run(
            ["gcloud", "storage", "rsync", "-r", str(run_dir), dest],
            check=True,
        )

    rows = build_csv_rows(
        run_dir, uid, date_prefix, uploaded_at, title, verdict, what_we_did, what_next, bucket, git_commit=git_commit
    )
    counts = update_csv_indexes(bucket, date_prefix, rows)
    return f"https://runs.latent0.com/{date_prefix}/{uid}/", counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Upload Latent0 benchmark runs to gs://runs.latent0.com and update CSV indexes")
    ap.add_argument("--dir", required=True, help="Local benchmark artifact directory")
    ap.add_argument("--title", default="", help="Short experiment title")
    ap.add_argument("--verdict", default="", help="Experiment verdict: good | bad | baseline | mixed | failed")
    ap.add_argument("--what-we-did", default="", help="What was changed or tested in this run")
    ap.add_argument("--what-next", default="", help="Follow-up action or next experiment")
    ap.add_argument("--notes", default="", help="Detailed purpose / notes for details.txt")
    ap.add_argument("--uid", default="", help="Optional explicit run UID (defaults to reusing details.txt UID or generating new)")
    ap.add_argument("--date", default="", help="Optional YYYY/MM/DD prefix (default: today UTC)")
    ap.add_argument("--git-commit", default="", help="Optional git commit hash override")
    ap.add_argument("--bucket", default="gs://runs.latent0.com", help="Destination GCS bucket")
    ap.add_argument("--csv-only", action="store_true", help="Only update CSV indexes (skip re-rsyncing run artifacts)")
    args = ap.parse_args()
    run_dir = pathlib.Path(args.dir).resolve()
    url, counts = upload_one(
        run_dir,
        title=args.title or run_dir.name,
        notes=args.notes,
        verdict=args.verdict,
        what_we_did=args.what_we_did,
        what_next=args.what_next,
        uid=args.uid or None,
        date_prefix=args.date or None,
        bucket=args.bucket,
        git_commit=args.git_commit,
        skip_rsync=args.csv_only,
    )
    print(f"Uploaded -> {url}")
    for uri, n in counts.items():
        print(f"  CSV {uri}: {n} rows")


if __name__ == "__main__":
    main()
