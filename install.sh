#!/bin/sh
# Install the comfyui-hermes plugin into the local Hermes plugins folder.
# Files only: nothing is enabled and nothing is restarted by this script.
set -eu
SRC="$(cd "$(dirname "$0")" && pwd)"
DEST="${HERMES_HOME:-$HOME/.hermes}/plugins/comfyui-hermes"
mkdir -p "$DEST"
cp "$SRC/plugin.yaml" "$SRC/__init__.py" "$DEST/"
echo "installed -> $DEST"
echo "validate with: hermes plugins validate \"$DEST\""
