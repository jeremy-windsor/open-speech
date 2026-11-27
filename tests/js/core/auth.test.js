import { describe, it, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, importFresh } from '../harness/env.js';
import { json } from '../harness/fakes.js';

let env;
afterEach(() => env?.restore());

async function setup(options = {}) {
  env = installBrowserEnv(options);
  const auth = await importFresh('core/auth.js');
  const api = await import('../../../src/static/js/core/api.js');
  const store = await import('../../../src/static/js/core/store.js');
  auth.__resetForTests();
  return { auth, api, store };
}

describe('core/auth', () => {
  it('[AU-01][AU-02][AU-03][AU-04][AU-05][AU-06][AU-07][AU-08][AU-09][AU-10][AU-11][AU-12][SE-01] no API key: an older version\'s stored key is removed at start and no request carries a key', async () => {
    const { auth, api } = await setup({ seed: { 'open-speech-api-key': 'old-secret' }, routes: { 'GET /api/models': () => json(200, { models: [] }) } });
    auth.init();
    assert.equal(env.localStorage.__data['open-speech-api-key'], undefined);
    await api.get('/api/models');
    assert.equal(env.fetch.calls[0].headers.authorization, undefined, 'the session cookie signs the request in');
    assert.equal(typeof auth.setKey, 'undefined');
  });

  it('the account is unknown until GET /api/auth/me answers', async () => {
    const { auth, store } = await setup({ routes: { 'GET /api/auth/me': () => json(200, { user: { id: 2, username: 'mia', role: 'member' }, must_change_password: false }) } });
    auth.init();
    assert.deepEqual(store.app.get().account, { checked: false, user: null, mustChange: false });
    await auth.loadAccount();
    assert.deepEqual(store.app.get().account, { checked: true, user: { id: 2, username: 'mia', role: 'member' }, mustChange: false });
    assert.equal(auth.accountKey(), '2');
  });

  it('refusalMessage asks to sign in', async () => {
    const { auth } = await setup();
    assert.equal(auth.refusalMessage(), 'Sign in to continue.');
  });
});
