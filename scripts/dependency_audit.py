"""Run pip-audit and allow only the documented, currently unfixed Pillow advisory."""

from __future__ import annotations

import json
import subprocess
import sys

KNOWN_UNFIXED = ("pillow", "CVE-2026-137940")


def main() -> int:
    result = subprocess.run(
        [sys.executable, "-m", "pip_audit", "--format=json", "--progress-spinner", "off"],
        check=False, capture_output=True, text=True,
    )
    try:
        findings = json.loads(result.stdout or "[]")
    except json.JSONDecodeError:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        return result.returncode or 1
    if isinstance(findings, dict):
        findings = findings.get("dependencies", [])
    if not isinstance(findings, list):
        print("Unexpected pip-audit JSON response.", file=sys.stderr)
        return 1
    unresolved = []
    allowed = []
    for package in findings:
        for vulnerability in package.get("vulns", []):
            identity = (package.get("name", "").casefold(), vulnerability.get("id", ""))
            fixed_versions = vulnerability.get("fix_versions") or []
            if identity == KNOWN_UNFIXED and not fixed_versions:
                allowed.append((package["name"], package["version"], vulnerability["id"]))
            else:
                unresolved.append((package.get("name"), package.get("version"),
                                   vulnerability.get("id"), fixed_versions))
    if result.returncode not in (0, 1):
        print(result.stderr, file=sys.stderr)
        return result.returncode
    if unresolved:
        for finding in unresolved:
            print(f"UNRESOLVED: {finding}", file=sys.stderr)
        return 1
    if allowed:
        for name, version, advisory in allowed:
            print(f"KNOWN UNFIXED: {name} {version} {advisory}; no fix is published. "
                  "QuantScope does not import ImageMath or accept TIFF files. Recheck after a fixed release.")
    else:
        print("Dependency audit passed with no known vulnerabilities.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
