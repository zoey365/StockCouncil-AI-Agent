const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {publicPage} = require('../companion/extension/public-page.js');
const manifest = require('../companion/extension/manifest.json');
assert.deepEqual(manifest.permissions, ['activeTab', 'storage']);
assert.deepEqual(manifest.host_permissions, ['http://127.0.0.1:8765/*']);
assert.equal(manifest.content_scripts, undefined);
assert.equal(manifest.background, undefined);
assert.equal(publicPage('https://basic.10jqka.com.cn/002594/').code, '002594');
for (const url of ['https://trade.10jqka.com.cn/002594/', 'https://basic.10jqka.com.cn/002594/?token=private',
  'https://basic.10jqka.com.cn/account/', 'https://basic.10jqka.com.cn.evil.test/002594/']) {
  assert.throws(() => publicPage(url));
}
// Execute the actual popup handler against a fake browser; no real extension install.
const listeners = {};
const elements = Object.fromEntries(['token', 'consent', 'record', 'forget', 'status'].map(id => [id, {
  value: '', checked: false, addEventListener: (kind, fn) => {listeners[id] = fn;}
}]));
let posts = 0;
const context = {
  document: {getElementById: id => elements[id]}, publicPage, AbortSignal, TypeError,
  crypto: {randomUUID: () => '01234567-89ab-cdef-0123-456789abcdef'},
  chrome: {storage: {session: {get: async () => ({}), set: async () => {}, remove: async () => {}}},
    tabs: {query: async () => [{url: 'https://basic.10jqka.com.cn/002594/'}]}},
  fetch: async (url, options) => {
    posts++;
    assert.equal(url, 'http://127.0.0.1:8765/events');
    assert.equal(options.credentials, 'omit');
    assert.deepEqual(Object.keys(JSON.parse(options.body)).sort(), ['code', 'event_id', 'kind', 'url']);
    return {ok: true, json: async () => ({status: 'recorded'})};
  }
};
vm.runInNewContext(fs.readFileSync(require.resolve('../companion/extension/popup.js'), 'utf8'), context);
(async () => {
  await Promise.resolve();
  elements.token.value = 'local-pair-code';
  await listeners.record({target: {}});
  assert.equal(posts, 0, 'No recording without explicit consent');
  elements.consent.checked = true;
  await listeners.record({target: {}});
  assert.equal(posts, 1);
  assert.equal(elements.consent.checked, false);
  console.log('Extension permission, URL boundary, consent and event tests passed.');
})().catch(error => {console.error(error); process.exitCode = 1;});
