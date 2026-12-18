#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash verify.sh
bash verify_controls.sh
bash verify_train.sh
bash verify_train_v3.sh
echo "NS0007-ALL-SUITES-PASS"
