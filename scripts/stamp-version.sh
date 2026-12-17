#!/bin/sh
# Make the workspace version equal the release tag, so `hanzo-engine --version`
# can never report a different release than the one it was published as.
#
#   scripts/stamp-version.sh v1.7.112
#
# Rewrites `version` under [workspace.package] in the root Cargo.toml. Every
# member inherits it (`version.workspace = true`).
set -eu

tag="${1:?usage: stamp-version.sh vX.Y.Z}"
version="${tag#v}"
printf '%s' "$version" | grep -Eq '^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$' \
  || { echo "stamp-version: '$tag' is not vX.Y.Z" >&2; exit 1; }

awk -v v="$version" '
  /^\[/ { in_ws = ($0 == "[workspace.package]") }
  in_ws && /^version[ \t]*=/ && !done { $0 = "version = \"" v "\""; done = 1 }
  { print }
  END { if (!done) exit 1 }
' Cargo.toml > Cargo.toml.stamped \
  || { rm -f Cargo.toml.stamped; echo "stamp-version: no [workspace.package] version in Cargo.toml" >&2; exit 1; }
mv Cargo.toml.stamped Cargo.toml
echo "stamp-version: workspace version is now $version"
