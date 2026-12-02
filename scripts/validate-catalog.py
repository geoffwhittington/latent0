#!/usr/bin/env python3
"""Validate models.json, tests.json, and bench-catalog.json against schemas and cross-references."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parent.parent


def load_json(rel: str) -> dict:
    with (ROOT / rel).open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    errors: list[str] = []

    models_doc = load_json("models.json")
    tests_doc = load_json("tests.json")
    bench_doc = load_json("bench-catalog.json")

    for doc, schema_path in [
        (models_doc, "schemas/models.schema.json"),
        (tests_doc, "schemas/tests.schema.json"),
        (bench_doc, "schemas/benchmarks.schema.json"),
    ]:
        schema = load_json(schema_path)
        try:
            jsonschema.validate(instance=doc, schema=schema)
        except jsonschema.ValidationError as exc:
            errors.append(f"{schema_path}: {exc.message}")

    model_map: dict[str, dict] = {}
    for m in models_doc.get("models", []):
        key = m["key"]
        if key in model_map:
            errors.append(f"models.json: duplicate model key '{key}'")
        model_map[key] = m
        ver = m["verification"]
        caps = m["capabilities"]
        if caps.get("verified") and ver.get("required") and not ver.get("components"):
            errors.append(
                f"models.json: model '{key}' has capabilities.verified=true but empty verification.components"
            )

    for m in models_doc.get("models", []):
        draft = m["kernel"].get("draft_model_key")
        if draft is not None and draft not in model_map:
            errors.append(f"models.json: model '{m['key']}' references unknown draft_model_key '{draft}'")

    test_map: dict[str, dict] = {}
    for t in tests_doc.get("tests", []):
        tid = t["id"]
        if tid in test_map:
            errors.append(f"tests.json: duplicate test id '{tid}'")
        test_map[tid] = t

    max_budget = bench_doc.get("max_total_budget_usd", 0)
    labels_seen: set[str] = set()
    for sc in bench_doc.get("scenarios", []):
        lbl = sc["label"]
        if lbl in labels_seen:
            errors.append(f"bench-catalog.json: duplicate label '{lbl}'")
        labels_seen.add(lbl)

        mk = sc["model_key"]
        if mk not in model_map:
            errors.append(f"bench-catalog.json: '{lbl}' references unknown model_key '{mk}'")

        for tid in sc["test_ids"]:
            if tid not in test_map:
                errors.append(f"bench-catalog.json: '{lbl}' references unknown test_id '{tid}'")

        if sc["budget_usd"] > max_budget:
            errors.append(
                f"bench-catalog.json: '{lbl}' budget_usd ({sc['budget_usd']}) exceeds max_total_budget_usd ({max_budget})"
            )

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(
        f"OK: validated {len(model_map)} models, {len(test_map)} tests, "
        f"{len(labels_seen)} benchmark scenarios."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
