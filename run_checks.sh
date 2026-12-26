#!/usr/bin/env bash
# Run every check at once: CPU tests on 4 workers, GPU tests in one process, types and lint.
cd "$(dirname "$0")" || exit 1
PY=${PY:-$([ -x .venv/Scripts/python.exe ] && echo .venv/Scripts/python.exe || ([ -x .venv/bin/python ] && echo .venv/bin/python || echo python))}
out=$(mktemp -d)
"$PY" -m pytest -q -n 4 -m "not gpu" -p no:cacheprovider --durations=3 >"$out/cpu-tests" 2>&1 & a=$!
"$PY" -m pytest -q -m gpu -p no:cacheprovider --durations=3 >"$out/gpu-tests" 2>&1 & b=$!
"$PY" -m mypy >"$out/types" 2>&1 & c=$!
"$PY" -m ruff check synapse3d tests examples >"$out/lint" 2>&1 & d=$!
status=0
for job in "$a:cpu-tests" "$b:gpu-tests" "$c:types" "$d:lint"; do
  if wait "${job%%:*}"; then echo "PASS ${job##*:}: $(tail -1 "$out/${job##*:}")"; else echo "FAIL ${job##*:}"; tail -60 "$out/${job##*:}"; status=1; fi
done
exit $status
