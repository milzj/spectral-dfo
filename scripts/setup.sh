#!/usr/bin/env bash
# Fetch the BenDFO sources used by the paper. Leave any existing checkout alone.
set -euo pipefail
cd "$(dirname "$0")"
revision=5f06c29e2deee4a0a1931bcd610b6af62136388d

if [[ ! -d BenDFO ]]; then
    git clone https://github.com/POptUS/BenDFO.git BenDFO
    git -C BenDFO checkout --detach "$revision"
elif [[ "$(git -C BenDFO rev-parse HEAD)" != "$revision" ]]; then
    echo "The paper uses BenDFO $revision. Existing checkout left unchanged." >&2
    exit 1
fi
