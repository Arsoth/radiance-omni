#!/usr/bin/env python3
"""check_hip_llp64.py -- CI guard preventing Windows LLP64 `long` ABI regressions in HIP code.

On Windows x64 (LLP64), `sizeof(long) == 4` on the host while `sizeof(long) == 8` on the AMDGCN
device (`amdgcn-amd-amdhsa`). Passing bare `long` (or structs containing bare `long`) across the
host <-> __global__ boundary corrupts kernel argument layouts, and passing 64-bit GPU pointers or
`hipStream_t` handles through `long` silently truncates them to 32 bits.

Usage:
    python3 scripts/check_hip_llp64.py [repo_root]
"""

import os
import re
import sys

SCAN_DIRS = (
    "kernelcommon",
    "libr4d",
    "libhalo",
    "libr3d",
    "libgeneric",
    "plugin/glm",
    "plugin/spechub",
    "plugin/ktqi",
    "core/device",
    "core/sched",
    "core/runtime",
    "libquant",
)

# Files under SCAN_DIRS that are host-only Linux/CPU files (not HIP device code or shared GPU ABI).
SKIP_FILES = {
    "core/device/aql.cpp",
    "core/device/aql_code.cpp",
    "core/device/cuda_device.cpp",
    "core/device/cuda_tape.h",
    "core/device/device.h",
    "core/device/directio.cpp",
    "core/device/directio.h",
    "core/device/dispatch.cpp",
    "core/device/hip.cpp",
    "core/device/hip_win32.cpp",
    "core/device/host.cpp",
    "core/device/paging.cpp",
    "core/runtime/ctx.h",
}


def strip_comments_and_strings(src: str) -> str:
    def repl(m: re.Match) -> str:
        s = m.group(0)
        # Preserve newlines so line numbers stay exact.
        return "\n" * s.count("\n")

    pat = re.compile(
        r'/\*.*?\*/|//[^\n]*|R"([^\s()\\]{0,16})\(.*?\)\1"|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        re.S,
    )
    return pat.sub(repl, src)


def mask_safe_long(s: str) -> str:
    s = re.sub(r"\blong\s+long\b", "SAFE_LL", s)
    s = re.sub(r"\blong\s+double\b", "SAFE_LD", s)
    return s


def check_file(path: str, rel: str) -> list[str]:
    errors: list[str] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    clean = strip_comments_and_strings(raw)

    # 1. Check every __global__ parameter list for bare `long`.
    if "__global__" in clean:
        for m in re.finditer(r"__global__[^{;]*?\(([^)]*)\)", clean, flags=re.S):
            params = mask_safe_long(m.group(1))
            if re.search(r"\blong\b", params):
                line = clean[: m.start()].count("\n") + 1
                errors.append(
                    f"{rel}:{line}: __global__ kernel parameter uses bare `long` (use int64_t/uint64_t)"
                )

    # 2. Check structs in .hip files and GPU plugin headers for bare `long` fields.
    is_gpu_hdr = rel.endswith(".h") and rel.startswith(
        ("kernelcommon/rad_ar_", "kernelcommon/rad_gpu_", "libr4d/", "libhalo/", "libr3d/", "libgeneric/")
    )
    if rel.endswith(".hip") or is_gpu_hdr:
        for m in re.finditer(r"\bstruct\s+(\w+)\s*\{([^{}]*)\}", clean, flags=re.S):
            body = mask_safe_long(m.group(2))
            if re.search(r"\blong\b", body):
                line = clean[: m.start()].count("\n") + 1
                errors.append(
                    f"{rel}:{line}: struct `{m.group(1)}` contains bare `long` field (use int64_t/uint64_t)"
                )

    # 3. Check pointer/stream truncations via `long` in .hip, GPU plugin headers, and plugin .cpp files.
    is_gpu_cpp = rel.endswith(".cpp") and rel.startswith(
        ("libr4d/", "libhalo/", "libr3d/", "libgeneric/", "plugin/glm/", "plugin/spechub/", "plugin/ktqi/")
    )
    if rel.endswith(".hip") or is_gpu_hdr or is_gpu_cpp:
        for idx, ln in enumerate(clean.splitlines(), 1):
            masked = mask_safe_long(ln)
            if re.search(r"\blong\s+stream\b", masked):
                errors.append(f"{rel}:{idx}: `long stream` truncates 64-bit hipStream_t on Windows LLP64")
            if re.search(r"\(\s*long\s*\)\s*\(?\s*uintptr_t\b", masked):
                errors.append(f"{rel}:{idx}: `(long)(uintptr_t)` truncates 64-bit pointer on Windows LLP64")
            if re.search(r"\blong\s+(r4d|halo|r3d|gen)_addr\s*\(", masked):
                errors.append(f"{rel}:{idx}: `*_addr()` returns bare `long` (use int64_t)")
            if is_gpu_cpp and re.search(r'\bextern\s+"C"\s+(?:unsigned\s+)?long\b', masked):
                errors.append(f"{rel}:{idx}: extern \"C\" declaration uses bare `long` (use int64_t/uint64_t)")

    return errors


def main() -> int:
    root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), ".."))
    all_errors: list[str] = []
    checked = 0

    for d in SCAN_DIRS:
        full_d = os.path.join(root, d)
        if not os.path.isdir(full_d):
            continue
        for dp, _, fns in os.walk(full_d):
            rel_dp = os.path.relpath(dp, root).replace("\\", "/")
            if rel_dp.endswith("/isa") or "/tests" in rel_dp:
                continue
            for fn in sorted(fns):
                if not fn.endswith((".hip", ".h", ".cpp")):
                    continue
                p = os.path.join(dp, fn)
                rel = os.path.relpath(p, root).replace("\\", "/")
                if rel in SKIP_FILES:
                    continue
                if fn.endswith(".cpp") and not rel.startswith(
                    ("libr4d/", "libhalo/", "libr3d/", "libgeneric/", "plugin/glm/", "plugin/spechub/", "plugin/ktqi/")
                ):
                    continue
                checked += 1
                all_errors.extend(check_file(p, rel))

    if all_errors:
        print(f"FAIL: check_hip_llp64 found {len(all_errors)} LLP64 violation(s) across {checked} files:")
        for e in all_errors[:50]:
            print(f"  {e}")
        if len(all_errors) > 50:
            print(f"  ... (+{len(all_errors) - 50} more)")
        return 1

    print(f"OK: check_hip_llp64 passed ({checked} HIP/GPU files checked, 0 LLP64 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
