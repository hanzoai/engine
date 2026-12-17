#!/bin/sh
# Upload <asset> and <asset>.sha256 to the GitHub release for $TAG, creating the
# release as a draft when it does not exist. The `release` job publishes the draft
# once every leg has uploaded.
#
#   TOKEN=... TAG=v1.7.112 REPO=hanzoai/engine scripts/publish-release-asset.sh hanzo-engine-linux-arm64.tar.gz
set -eu

asset="${1:?usage: publish-release-asset.sh <asset.tar.gz>}"
: "${TOKEN:?}" "${TAG:?}" "${REPO:?}"
test -f "$asset" && test -f "$asset.sha256"

api="https://api.github.com/repos/$REPO"
uploads="https://uploads.github.com/repos/$REPO"
release_id() {
  curl -s -H "Authorization: Bearer $TOKEN" -H "Accept: application/vnd.github+json" \
    "$api/releases?per_page=100" \
    | jq -r --arg t "$TAG" 'first(.[] | select(.tag_name == $t) | .id) // empty'
}
gh_api() {
  curl -s -H "Authorization: Bearer $TOKEN" -H "Accept: application/vnd.github+json" "$@"
}

id="$(release_id)"
if [ -z "$id" ]; then
  id="$(gh_api -X POST \
    -d "$(jq -nc --arg t "$TAG" '{tag_name:$t,name:$t,draft:true,generate_release_notes:true}')" \
    "$api/releases" | jq -r '.id // empty')"
fi
[ -n "$id" ] || id="$(release_id)"
[ -n "$id" ] || { echo "could not create or find release $TAG"; exit 1; }

for f in "$asset" "$asset.sha256"; do
  old="$(gh_api "$api/releases/$id/assets" | jq -r --arg n "$f" '.[] | select(.name==$n) | .id')"
  [ -z "$old" ] || gh_api -X DELETE "$api/releases/assets/$old" >/dev/null
  code="$(gh_api -o /tmp/up.json -w '%{http_code}' -X POST \
    -H "Content-Type: application/octet-stream" \
    --data-binary @"$f" "$uploads/releases/$id/assets?name=$f")"
  [ "$code" = "201" ] || { echo "upload $f failed ($code)"; cat /tmp/up.json; exit 1; }
  echo "uploaded $f"
done
