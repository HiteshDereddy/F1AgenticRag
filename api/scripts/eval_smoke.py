#!/usr/bin/env python3
import json
import sys
from dataclasses import dataclass
from typing import Callable
from urllib.error import URLError, HTTPError
from urllib.request import Request, urlopen


BASE_URL = "http://localhost:4000"


@dataclass
class Case:
    name: str
    path: str
    payload: dict
    check: Callable[[dict], tuple[bool, str]]


def post_json(path: str, payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = Request(
        f"{BASE_URL}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_combined_compare(data: dict) -> tuple[bool, str]:
    ans = (data.get("answer") or "").lower()
    routing = data.get("routing", {})
    ok_mode = routing.get("mode_selected") == "combined"
    required_labels = [
        "rulebook summary:",
        "public/team reaction:",
        "agreement vs tension:",
        "bottom line:",
    ]
    ok_shape = all(label in ans for label in required_labels)
    return (ok_mode and ok_shape, f"mode={routing.get('mode_selected')} shape={ok_shape}")


def check_penalty_web(data: dict) -> tuple[bool, str]:
    routing = data.get("routing", {})
    sources = data.get("sources_preview", [])
    ok_mode = routing.get("mode_selected") == "web"
    ok_sources = isinstance(sources, list) and len(sources) >= 1
    return (ok_mode and ok_sources, f"mode={routing.get('mode_selected')} sources={len(sources) if isinstance(sources, list) else 0}")


def check_rag_article(data: dict) -> tuple[bool, str]:
    ans = (data.get("answer") or "").lower()
    sources = data.get("sources", [])
    no_evidence = "couldn't find a clear answer" in ans
    ok_sources = isinstance(sources, list) and len(sources) >= 1
    return (ok_sources and not no_evidence, f"sources={len(sources) if isinstance(sources, list) else 0} no_evidence={no_evidence}")


def check_non2026_guard(data: dict) -> tuple[bool, str]:
    ans = (data.get("answer") or "").lower()
    ok_guard = "i only have fia 2026 regulations" in ans
    return (ok_guard, "guard_present=" + str(ok_guard))


def main() -> int:
    cases = [
        Case(
            name="combined_compare",
            path="/crew/ask",
            payload={
                "question": "How do 2026 power unit rules compare with what teams are saying publicly?",
                "mode": "auto",
                "includeSources": True,
            },
            check=check_combined_compare,
        ),
        Case(
            name="penalty_status_web",
            path="/crew/ask",
            payload={
                "question": "Does Valtteri Bottas have any penalty coming into 2026?",
                "mode": "auto",
                "includeSources": True,
            },
            check=check_penalty_web,
        ),
        Case(
            name="rag_article",
            path="/rag/ask",
            payload={
                "question": "Explain Article C3.3.1 in practical terms",
                "includeSources": True,
            },
            check=check_rag_article,
        ),
        Case(
            name="non2026_guard",
            path="/crew/ask",
            payload={
                "question": "What did 2024 sporting regulations say about sprint qualifying?",
                "mode": "auto",
                "includeSources": True,
            },
            check=check_non2026_guard,
        ),
    ]

    failures = 0
    for case in cases:
        try:
            data = post_json(case.path, case.payload)
            ok, note = case.check(data)
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {case.name}: {note}")
            if not ok:
                failures += 1
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            failures += 1
            print(f"[FAIL] {case.name}: request error -> {exc}")

    if failures:
        print(f"\nSmoke eval failed: {failures} case(s)")
        return 1
    print("\nSmoke eval passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
