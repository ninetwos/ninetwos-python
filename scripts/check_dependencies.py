#!/usr/bin/env python3
"""Verify runtime dependency versions/licenses and the pre-release marker.

Run from an environment where the package is installed (editable, wheel, or
sdist)::

    python scripts/check_dependencies.py

The script resolves the installed runtime dependency closure, evaluates
environment markers, prints a JSON report, and exits non-zero on an
unexpected direct dependency, a missing dependency, a disallowed license, or
a stable version. It does not use the network.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterable
from importlib import metadata
from typing import Any

ALLOWED_LICENSE_TOKENS = {
    "mit",
    "bsd-2-clause",
    "bsd-3-clause",
    "apache-2.0",
    "psf-2.0",
    "mpl-2.0",
    "isc",
    "python-2.0",
}

EXPECTED_DIRECT = {"httpx"}
if sys.version_info < (3, 11):
    EXPECTED_DIRECT.add("typing_extensions")

try:
    from packaging.markers import Marker
    from packaging.requirements import Requirement
except ImportError:  # pragma: no cover - exercised in minimal runtime envs
    Requirement = None  # type: ignore[assignment]
    Marker = None  # type: ignore[assignment]


def _normalize(name: str) -> str:
    return name.lower().replace("_", "-")


def _license_for(dist: metadata.Distribution) -> str:
    expression = dist.metadata.get("License-Expression")
    if expression:
        return expression
    license_field = dist.metadata.get("License")
    if license_field and license_field.strip().lower() not in {"none", "unknown"}:
        return license_field.strip()
    classifiers = [
        value
        for value in (dist.metadata.get_all("Classifier") or [])
        if value.startswith("License ::")
    ]
    return "; ".join(classifiers) if classifiers else "UNKNOWN"


def _license_allowed(license_text: str) -> bool:
    normalized = license_text.lower()
    if "unknown" in normalized:
        return False
    tokens = {token.strip() for token in re.split(r"\s*(?:or|and|/|;|\|)\s*", normalized) if token.strip()}
    if tokens & ALLOWED_LICENSE_TOKENS:
        return True
    return any(
        marker in normalized
        for marker in (
            "mit license",
            "bsd license",
            "apache software license",
            "mozilla public license 2.0",
            "python software foundation license",
        )
    )


def _split_requirement(requirement: str) -> tuple[str, str | None]:
    """Return (normalized name, marker string) for a requirement line."""

    if Requirement is not None:
        parsed = Requirement(requirement)
        return _normalize(parsed.name), str(parsed.marker) if parsed.marker else None
    name_part, _, marker = requirement.partition(";")
    match = re.match(r"^([A-Za-z0-9_.-]+)", name_part.strip())
    if not match:
        return "", None
    return _normalize(match.group(1)), marker.strip() or None


def _marker_applies(marker: str | None) -> bool:
    if not marker:
        return True
    if "extra" in marker:
        # Optional extras are not part of the runtime closure.
        return False
    if Marker is not None:
        return bool(Marker(marker).evaluate())
    # Minimal fallback for the markers used by our runtime closure.
    match = re.search(r"python_version\s*(<=|>=|<|>|==|!=)\s*\"(\d+)\.(\d+)\"", marker)
    if match:
        operator, major, minor = match.group(1), int(match.group(2)), int(match.group(3))
        current = (sys.version_info[0], sys.version_info[1])
        target = (major, minor)
        return {
            "<": current < target,
            "<=": current <= target,
            ">": current > target,
            ">=": current >= target,
            "==": current == target,
            "!=": current != target,
        }[operator]
    match = re.search(r"platform_python_implementation\s*(==|!=)\s*\"([^\"]+)\"", marker)
    if match:
        actual = "CPython" if sys.implementation.name == "cpython" else sys.implementation.name
        return actual == match.group(2) if match.group(1) == "==" else actual != match.group(2)
    # Unknown markers are conservatively treated as applicable.
    return True


def _requirements(dist_name: str) -> Iterable[tuple[str, str | None]]:
    for requirement in metadata.requires(dist_name) or []:
        yield _split_requirement(requirement)


def _runtime_closure(direct: set[str], failures: list[str]) -> set[str]:
    seen: set[str] = set()
    stack = sorted(direct)
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        try:
            metadata.distribution(name)
        except metadata.PackageNotFoundError:
            failures.append(f"missing runtime dependency: {name}")
            continue
        for child, marker in _requirements(name):
            if child and child not in seen and _marker_applies(marker):
                stack.append(child)
    return seen


def main() -> int:
    report: dict[str, Any] = {"python": sys.version.split()[0], "packages": {}}
    failures: list[str] = []

    try:
        metadata.distribution("ninetwos")
    except metadata.PackageNotFoundError:
        print("ninetwos is not installed; install the package first.", file=sys.stderr)
        return 2

    version = metadata.version("ninetwos")
    report["ninetwos_version"] = version
    if not re.search(r"(?:a|b|rc|dev)\d*", version):
        failures.append(f"version {version!r} is not a pre-release")

    direct = {
        name
        for name, marker in _requirements("ninetwos")
        if name and _marker_applies(marker)
    }
    report["direct_requirements"] = sorted(direct)
    if direct != EXPECTED_DIRECT:
        failures.append(
            f"unexpected direct runtime dependencies: {sorted(direct)}; "
            f"expected {sorted(EXPECTED_DIRECT)}"
        )

    closure = _runtime_closure(direct, failures)
    for name in sorted(closure):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        package_version = metadata.version(name)
        license_text = _license_for(dist)
        allowed = _license_allowed(license_text)
        report["packages"][name] = {
            "version": package_version,
            "license": license_text,
            "allowed": allowed,
        }
        if not allowed:
            failures.append(f"disallowed/unknown license for {name}: {license_text}")

    report["ok"] = not failures
    print(json.dumps(report, indent=2, sort_keys=True))
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())