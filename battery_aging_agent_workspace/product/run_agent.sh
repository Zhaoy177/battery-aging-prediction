#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

JOB_NAME="${1:-}"
shift $(( $# > 0 ? 1 : 0 )) || true

CMD=(python3 "${SCRIPT_DIR}/run_product.py")

KNOWN_SOH_START="${KNOWN_SOH_START:-}"

if [[ -n "${JOB_NAME}" ]]; then
  CMD+=(--job-name "${JOB_NAME}")
fi

if [[ -n "${KNOWN_SOH_START}" ]]; then
  CMD+=(--known-soh-start "${KNOWN_SOH_START}")
fi

if [[ $# -gt 0 ]]; then
  CMD+=("$@")
fi

echo "Input directory:"
echo "  ${SCRIPT_DIR}/input/current"
echo
echo "Running battery aging agent..."
if [[ -n "${KNOWN_SOH_START}" ]]; then
  echo "Known SOH start threshold:"
  echo "  ${KNOWN_SOH_START}"
  echo
fi
cd "${REPO_ROOT}"
"${CMD[@]}"
echo
echo "Finished."
echo "Outputs are under:"
echo "  ${SCRIPT_DIR}/output"
