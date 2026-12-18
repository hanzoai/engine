#!/usr/bin/env node
'use strict';
// Run only on the final, trusted Factory runner. Builders never receive GH_PAT.
const { createReadStream, readFileSync, statSync } = require('node:fs');
const { createHash } = require('node:crypto');
const { execFileSync } = require('node:child_process');
const { platforms, verifyRefs, verifyCi, manifest, pending } = require('./release-checks.cjs');
const { TAG, SOURCE_SHA, QUALIFIED_SHA, GH_PAT } = process.env;
const repo = 'hanzoai/engine';
const api = 'https://api.github.com/repos/' + repo;
const uploads = 'https://uploads.github.com/repos/' + repo;

async function request(url, method = 'GET', data, file) {
  const headers = { authorization: 'Bearer ' + GH_PAT, accept: 'application/vnd.github+json' };
  const options = { method, headers, redirect: 'error' };
  if (file) {
    headers['content-type'] = 'application/octet-stream';
    headers['content-length'] = String(file.size);
    options.body = createReadStream(file.path);
    options.duplex = 'half';
  } else if (data) {
    headers['content-type'] = 'application/json';
    options.body = JSON.stringify(data);
  }
  const res = await fetch(url, options);
  if (!res.ok) throw new Error(method + ' ' + url + ' returned ' + res.status);
  return res.json();
}

async function preflight() {
  if (!/^v[0-9]+\.[0-9]+\.[0-9]+$/.test(TAG)) throw new Error('Invalid tag');
  for (const remote of ['https://git.hanzo.ai/' + repo + '.git', 'https://github.com/' + repo + '.git']) {
    const ref = 'refs/tags/' + TAG;
    const refs = execFileSync('git', ['ls-remote', '--exit-code', remote, ref, ref + '^{}'],
      { encoding: 'utf8', env: { PATH: process.env.PATH, GIT_TERMINAL_PROMPT: '0' } });
    verifyRefs(TAG, SOURCE_SHA, refs);
  }
  const prefix = api + '/commits/' + SOURCE_SHA;
  verifyCi(SOURCE_SHA, await request(prefix + '/status?per_page=100'),
    await request(prefix + '/check-runs?per_page=100'), QUALIFIED_SHA);
}

async function collect() {
  const files = new Map();
  for (const platform of platforms) {
    const name = 'hanzo-engine-' + platform + '.tar.gz';
    for (const suffix of ['', '.sha256', '.commit']) {
      const path = 'artifacts/' + platform + '/' + name + suffix;
      const size = statSync(path).size;
      if (suffix && size > 512) throw new Error('Invalid metadata file: ' + path);
      const digest = createHash('sha256');
      for await (const chunk of createReadStream(path)) digest.update(chunk);
      files.set(name + suffix, {
        name: name + suffix, path, size, hash: digest.digest('hex'),
        text: suffix ? readFileSync(path, 'utf8') : undefined,
      });
    }
  }
  return manifest(files, SOURCE_SHA);
}

async function main() {
  if (!GH_PAT) throw new Error('Release credential missing');
  const packages = await collect();
  await preflight();
  const releases = await request(api + '/releases?per_page=100');
  const draft = releases.find(r => r.tag_name === TAG) || await request(api + '/releases', 'POST',
    { tag_name: TAG, target_commitish: SOURCE_SHA, name: TAG, draft: true, generate_release_notes: true });
  const path = '/releases/' + draft.id;
  const assets = () => request(api + path + '/assets?per_page=100');
  for (const file of pending(draft, TAG, packages, await assets())) {
    const result = await request(uploads + path + '/assets?name=' + encodeURIComponent(file.name),
      'POST', undefined, file);
    if (result.digest !== 'sha256:' + file.hash) throw new Error('Upload mismatch: ' + file.name);
    console.log('Verified ' + file.name);
  }
  await preflight();
  const remaining = pending(await request(api + path), TAG, packages, await assets());
  if (remaining.length) throw new Error('Incomplete release');
  const published = await request(api + path, 'PATCH', { draft: false });
  if (published.draft || published.tag_name !== TAG) throw new Error('Publication failed');
  console.log(published.html_url);
}
main().catch(err => { console.error(err.message); process.exitCode = 1; });
