'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { platforms, verifyRefs, verifyCi, manifest, pending } = require('./release-checks.cjs');
const sha = 'a'.repeat(40);
const old = 'b'.repeat(40);
const tag = 'v1.7.115';
const ref = 'refs/tags/' + tag;
const row = sha + '\t' + ref;
const status = { sha, state: 'success', total_count: 1, statuses: [{ context: 'hanzo/ci', state: 'success' }] };
const checks = { total_count: 1, check_runs: [{ head_sha: sha, status: 'completed', conclusion: 'success' }] };
const draft = { id: 1, draft: true, tag_name: tag };
const hash = 'f'.repeat(64);
const pkg = { name: 'a.tar.gz', size: 2, hash };
const uploaded = { name: pkg.name, size: 2, digest: 'sha256:' + hash, state: 'uploaded' };
test('lightweight and annotated tags resolve to the commit', () => {
  verifyRefs(tag, sha, row);
  verifyRefs(tag, sha, old + '\t' + ref + '\n' + row + '^{}\n');
});
test('missing, moved and similarly named tags fail', () => {
  for (const refs of ['', row + '0', row + '\n' + old + '\t' + ref + '^{}']) {
    assert.throws(() => verifyRefs(tag, sha, refs));
  }
  assert.throws(() => verifyRefs('main', sha, sha + '\trefs/tags/main'));
});
test('successful checks belong to this revision', () => {
  verifyCi(sha, status, checks, sha);
  assert.throws(() => verifyCi(old, status, checks, sha));
  assert.throws(() => verifyCi(sha, { ...status, state: 'pending' }, checks, sha));
  const bare = { ...status, state: 'pending', total_count: 0, statuses: [] };
  verifyCi(sha, bare, checks, sha);
  assert.throws(() => verifyCi(sha, bare, checks));
  assert.throws(() => verifyCi(sha, status, checks, old));
  assert.throws(() => verifyCi(sha, { ...status, statuses: [{ state: 'failure' }] }, checks, sha));
  assert.throws(() => verifyCi(sha, status, { ...checks, total_count: 101 }, sha));
  assert.throws(() => verifyCi(sha, status, { total_count: 1, check_runs: [
    { head_sha: sha, status: 'completed', name: 'lint', conclusion: 'failure' },
  ] }, sha));
});
test('all seven platforms need matching commit and digest evidence', () => {
  const files = new Map();
  for (const platform of platforms) {
    const name = 'hanzo-engine-' + platform + '.tar.gz';
    files.set(name, { name, size: 2, hash });
    files.set(name + '.sha256', { text: hash + '  ' + name + '\n' });
    files.set(name + '.commit', { text: sha + '\n' });
  }
  assert.equal(manifest(files, sha).length, 14);
  assert.throws(() => manifest(files, old));
  const name = files.keys().next().value;
  files.get(name).hash = '0'.repeat(64);
  assert.throws(() => manifest(files, sha));
  files.delete(name);
  assert.throws(() => manifest(files, sha));
});
test('only missing draft files are uploaded', () => {
  assert.equal(pending(draft, tag, [pkg], []).length, 1);
  assert.equal(pending(draft, tag, [pkg], [uploaded]).length, 0);
  assert.throws(() => pending({ ...draft, draft: false }, tag, [pkg], []));
  assert.throws(() => pending(draft, tag, [pkg], [{ ...uploaded, digest: 'sha256:other' }]));
  assert.throws(() => pending(draft, tag, [pkg], [uploaded, uploaded]));
});
