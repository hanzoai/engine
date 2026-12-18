// Pure release checks for the Factory workflow. No credentials on build runners.
'use strict';
const platforms = [
  'linux-amd64', 'linux-arm64', 'darwin-amd64', 'darwin-arm64',
  'linux-amd64-vulkan', 'linux-amd64-rocm', 'linux-arm64-cuda',
];
function assert(ok, why) {
  if (!ok) throw new Error(why);
}

function verifyRefs(tag, sha, listing) {
  assert(/^v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$/.test(tag), 'Invalid release tag');
  assert(/^[a-f0-9]{40}$/.test(sha), 'Invalid commit ID');
  const refs = new Map(listing.trim().split('\n').map(row => {
    const [oid, ref] = row.split(/\s+/);
    return [ref, oid];
  }));
  const ref = 'refs/tags/' + tag;
  assert(refs.has(ref) && (refs.get(ref + '^{}') || refs.get(ref)) === sha,
    'Release tag missing or points to another commit');
}

function verifyCi(sha, status, checks, qualifiedSha) {
  assert(qualifiedSha === sha && status.sha === sha, 'Missing Factory qualification on this commit');
  assert(status.total_count === status.statuses.length && checks.total_count === checks.check_runs.length,
    'Incomplete check results');
  // GitHub returns pending with zero contexts for a tag with no PR.
  // The mandatory Factory job above runs independently of that callback.
  if (status.total_count === 0) {
    assert(status.state === 'pending', 'Unexpected empty commit status');
  } else {
    assert(status.state === 'success' && status.statuses.every(s => s.state === 'success'),
      'Commit status not green');
  }
  for (const run of checks.check_runs) {
    assert(run.head_sha === sha && run.status === 'completed' &&
      ['success', 'neutral', 'skipped'].includes(run.conclusion), 'Check not green: ' + run.name);
  }
}

function manifest(files, sha) {
  const selected = [];
  for (const platform of platforms) {
    const name = 'hanzo-engine-' + platform + '.tar.gz';
    const archive = files.get(name);
    const sum = files.get(name + '.sha256');
    assert(archive && archive.size > 0 && sum && sum.text === archive.hash + '  ' + name + '\n',
      'Missing or invalid package: ' + platform);
    assert(files.get(name + '.commit')?.text === sha + '\n', 'Wrong source: ' + platform);
    selected.push(archive, sum);
  }
  return selected;
}

// Only resume a draft when every existing asset is byte-identical.
// Never delete an uploaded file or replace a published release.
function pending(release, tag, expected, assets) {
  assert(release.draft === true && release.tag_name === tag, 'Expected an unpublished draft');
  const todo = new Map(expected.map(file => [file.name, file]));
  for (const asset of assets) {
    const file = todo.get(asset.name);
    assert(file && asset.state === 'uploaded' && file.size === asset.size &&
      asset.digest === 'sha256:' + file.hash, 'Unexpected or conflicting asset: ' + asset.name);
    todo.delete(asset.name);
  }
  return [...todo.values()];
}
module.exports = { platforms, verifyRefs, verifyCi, manifest, pending };
