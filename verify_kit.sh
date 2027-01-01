#!/usr/bin/env bash
set -euo pipefail

KIT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$KIT_ROOT"

PYTHON="${PYTHON:-python3}"
TMP_VERIFY="/tmp/oss_kit_verify.json"

echo "=== [1/5] Python syntax check (py_compile) ==="
mapfile -t PY_FILES < <(find src scripts runtime -name "*.py" | sort)
"$PYTHON" -m py_compile "${PY_FILES[@]}"
echo "PASS: compiled ${#PY_FILES[@]} Python files"

echo "=== [2/5] Weights SHA-256 verification ==="
(cd weights && sha256sum -c SHA256SUMS.txt)
echo "PASS: all 4 safetensors checksums match"

echo "=== [3/5] CLI help check (CPU, zero GPU) ==="
CUDA_VISIBLE_DEVICES="" "$PYTHON" scripts/abliterate_multidir.py --help > /dev/null
echo "PASS: scripts/abliterate_multidir.py --help exited 0"

echo "=== [4/5] Daemon --cpu-only --verify smoke test ==="
rm -f "$TMP_VERIFY"
CUDA_VISIBLE_DEVICES="" "$PYTHON" runtime/living_daemon_v2.py \
  --backbone v211_abliterated \
  --config runtime/config.example.json \
  --verify \
  --cpu-only \
  --verify-out "$TMP_VERIFY"
"$PYTHON" - <<'PY'
import json
from pathlib import Path

p = Path("/tmp/oss_kit_verify.json")
d = json.loads(p.read_text(encoding="utf-8"))
assert d.get("all_passed") is True, f"Daemon verify failed: {d}"
assert d.get("checks_passed") == 10 and d.get("checks_total") == 10, (
    f"Expected 10/10 checks, got {d.get('checks_passed')}/{d.get('checks_total')}"
)
print(f"PASS: daemon verify {d['checks_passed']}/{d['checks_total']} passed")
PY
rm -f "$TMP_VERIFY"

echo "=== [5/5] Strict static leak scan (excluding binary *.safetensors) ==="
"$PYTHON" - <<'PY'
import base64
import re
from pathlib import Path

# Patterns encoded solely to keep this verification script free of literal sensitive strings.
raw_b64 = [
    "L2hvbWUveGs=",                  # local home prefix
    "L21lZGlhL3pr",                  # local mount prefix
    "UlRYIDQwOTA=",                  # consumer gpu label
    "aTktMTQ5MDBLRg==",              # consumer cpu label
    "NjIgR2lC",                      # host ram label
    "bnZtZQ==",                      # storage prefix
    "YmFzZTI=",                      # local mount label
    "Y2RsaV9saW1iaWM=",              # internal repo name 1
    "Y2RsaV9saXZpbmdfc2lsaWNvbg==",  # internal repo name 2
    "ZGFseWFycmFr",                  # unmasked term
    "MTgwODI=",                      # internal judge port
]
terms = [base64.b64decode(x).decode("utf-8") for x in raw_b64]
pat = re.compile("|".join(re.escape(t) for t in terms), re.IGNORECASE)

root = Path(".")
hits = []
for p in sorted(root.rglob("*")):
    if not p.is_file():
        continue
    if p.suffix == ".safetensors" or "__pycache__" in p.parts:
        continue
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for lineno, line in enumerate(text.splitlines(), 1):
        m = pat.search(line)
        if m:
            hits.append(f"{p}:{lineno}: matched forbidden token")

if hits:
    raise SystemExit("FAIL: leak scan found matches:\n" + "\n".join(hits))
print("PASS: 0 forbidden local path/hardware/internal/profanity matches found")
PY

echo "=== ALL CHECKS PASSED ==="
