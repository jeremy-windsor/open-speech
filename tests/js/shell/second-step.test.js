// The sign-in screen's second step: an authenticator code, a recovery code or a passkey after the right password.
import { describe, it, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { json } from '../harness/fakes.js';
import { shellEnv, load, settle } from './helpers.js';

let env;
let passkeyGlobal = false;
afterEach(() => {
  if (passkeyGlobal) delete globalThis.PublicKeyCredential;
  passkeyGlobal = false;
  env?.restore();
});

const MIA = { id: 2, username: 'mia', role: 'member' };
const ME = (user) => ({ user, via: 'session', must_change_password: false, reauth_required: false });
const LOGIN_REQUIRED = () => json(401, { error: { message: 'Sign in to continue.', code: 'login_required' } });

/** A server where mia has two-step sign-in with ``methods``: nobody is signed in until the second step. */
function twoStepServer({ methods = ['totp', 'recovery'], note = '' } = {}) {
  const server = { user: null, pending: false };
  server.routes = {
    'GET /api/auth/me': () => json(200, ME(server.user)),
    'POST /api/auth/login': (req) => {
      if (req.json.username !== 'mia' || req.json.password !== 'the right one') {
        return json(401, { error: { message: 'Wrong user name or password.', code: 'invalid_credentials' } });
      }
      server.pending = true;
      return json(200, { user: null, second_step_required: true, methods, passkey_note: note });
    },
    'POST /api/auth/second-step': (req) => {
      if (!server.pending || req.json.code === '999999') {
        server.pending = false;
        return json(401, { error: { message: 'Your sign-in timed out. Enter your password again.', code: 'second_step_expired' } });
      }
      if (req.json.code === '123456' || req.json.passkey) {
        server.user = MIA;
        return json(200, ME(MIA));
      }
      if (req.json.recovery_code === 'aaaa-bbbb-cccc-dddd') {
        server.user = MIA;
        return json(200, { ...ME(MIA), recovery_codes_left: 2 });
      }
      return json(401, { error: { message: "That code isn't right.", code: 'wrong_code' } });
    },
    'POST /api/auth/second-step/passkey-options': () => json(200, { challenge: 'AAEC', rpId: 'speech.example.com', allowCredentials: [{ id: 'AQID', type: 'public-key' }] }),
    'GET /api/models': () => (server.user ? json(200, { models: [], default_tts_model: 'kokoro', default_stt_model: '' }) : LOGIN_REQUIRED()),
    'GET /v1/reader/documents': () => (server.user ? json(200, { documents: [] }) : LOGIN_REQUIRED()),
  };
  return server;
}

async function boot(server, options = {}, credentials = null) {
  env = await shellEnv({ routes: server.routes, ...options });
  if (credentials) {
    globalThis.PublicKeyCredential = function PublicKeyCredential() {};
    passkeyGlobal = true;
    navigator.credentials = credentials;
  }
  const shell = await load('shell/index.js');
  const { app } = await load('core/store.js');
  await shell.boot();
  await settle(env);
  const $ = (id) => document.getElementById(id);
  const submit = async (formId) => {
    $(formId).dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    for (let i = 0; i < 4; i += 1) await settle(env);
  };
  const click = async (id) => {
    env.click($(id));
    for (let i = 0; i < 6; i += 1) await settle(env);
  };
  const password = async () => {
    $('app-signin-user').value = 'mia';
    $('app-signin-password').value = 'the right one';
    await submit('app-signin-form');
  };
  return { app, $, submit, click, password };
}

describe('shell/signin (two-step sign-in)', () => {
  it('the right password asks for the code: nobody is signed in until it is right', async () => {
    const server = twoStepServer();
    const { app, $, submit, password } = await boot(server);
    await password();
    assert.equal($('app-signin').hidden, false, 'still covered');
    assert.equal($('app-signin-form').hidden, true);
    assert.equal($('app-signin-second').hidden, false);
    assert.equal($('app-signin-title').textContent, 'Two-step sign-in');
    assert.equal(app.get().account.user, null);
    assert.equal(document.activeElement, $('app-signin-code'));
    assert.equal($('app-signin-code').getAttribute('autocomplete'), 'one-time-code');
    assert.equal($('app-signin-code').getAttribute('inputmode'), 'numeric');
    assert.equal($('app-signin-passkey').hidden, true, 'this account has no passkey');
    $('app-signin-code').value = '12';
    await submit('app-signin-second');
    assert.equal($('app-signin-second-error').textContent, 'Enter the 6 digits from your authenticator app.');
    assert.equal(env.fetch.callsTo('POST /api/auth/second-step').length, 0);
    $('app-signin-code').value = '111 111';
    await submit('app-signin-second');
    assert.equal($('app-signin-second-error').textContent, "That code isn't right.");
    assert.equal($('app-signin-code').getAttribute('aria-invalid'), 'true');
    $('app-signin-code').value = '123 456';
    await submit('app-signin-second');
    assert.deepEqual(env.fetch.callsTo('POST /api/auth/second-step').at(-1).json, { code: '123456' });
    assert.deepEqual(app.get().account.user, MIA);
    assert.equal($('app-signin').hidden, true);
    assert.equal($('app-signin-code').value, '', 'the code is not kept');
  });

  it('Use a recovery code switches the field and says how many are left', async () => {
    const { app, $, submit, click, password } = await boot(twoStepServer());
    await password();
    await click('app-signin-use-recovery');
    assert.equal($('app-signin-code-field').hidden, true);
    assert.equal($('app-signin-recovery-field').hidden, false);
    assert.equal($('app-signin-use-recovery').hidden, true);
    assert.equal(document.activeElement, $('app-signin-recovery'));
    $('app-signin-recovery').value = ' aaaa-bbbb-cccc-dddd ';
    await submit('app-signin-second');
    assert.deepEqual(env.fetch.callsTo('POST /api/auth/second-step').at(-1).json, { recovery_code: 'aaaa-bbbb-cccc-dddd' });
    assert.deepEqual(app.get().account.user, MIA);
    const toast = document.querySelector('.toast');
    assert.match(toast.textContent, /Signed in with a recovery code\. 2 left: make new ones in Settings › Account\./);
  });

  it('a sign-in that timed out goes back to the password with the server\'s words; Start over does too', async () => {
    const { $, submit, click, password } = await boot(twoStepServer());
    await password();
    $('app-signin-code').value = '999999';
    await submit('app-signin-second');
    assert.equal($('app-signin-second').hidden, true);
    assert.equal($('app-signin-form').hidden, false);
    assert.equal($('app-signin-error').textContent, 'Your sign-in timed out. Enter your password again.');
    await password();
    assert.equal($('app-signin-second').hidden, false);
    await click('app-signin-second-back');
    assert.equal($('app-signin-form').hidden, false);
    assert.equal($('app-signin-password').value, '');
    assert.equal(document.activeElement, $('app-signin-password'));
  });

  it('on an IP address a passkey account is told why, and keeps its recovery codes', async () => {
    const note = "Passkeys need this server's host name with a trusted certificate (such as speech.example.com). Browsers don't offer them on an IP address or a page with a certificate warning.";
    const { $, password } = await boot(twoStepServer({ methods: ['recovery'], note }));
    await password();
    assert.equal($('app-signin-passkey').hidden, true);
    assert.equal($('app-signin-passkey-note').hidden, false);
    assert.equal($('app-signin-passkey-note').textContent, note);
    assert.equal($('app-signin-recovery-field').hidden, false, 'a recovery code is the way in');
    assert.equal(document.activeElement, $('app-signin-recovery'));
  });

  it('Use a passkey on a host name signs in with the browser\'s passkey', async () => {
    const asked = [];
    const credentials = {
      get: async ({ publicKey }) => {
        asked.push(publicKey);
        return { id: 'AQID', rawId: new Uint8Array([1, 2, 3]).buffer, type: 'public-key',
          response: { clientDataJSON: new Uint8Array([1]).buffer, authenticatorData: new Uint8Array([2]).buffer, signature: new Uint8Array([3]).buffer, userHandle: null } };
      },
      create: async () => null,
    };
    const { app, $, click, password } = await boot(twoStepServer({ methods: ['passkey', 'recovery'] }), { url: 'https://speech.example.com/web#reader' }, credentials);
    await password();
    assert.equal($('app-signin-passkey').hidden, false);
    assert.equal($('app-signin-code-field').hidden, true, 'no authenticator app on this account');
    assert.equal($('app-signin-second-submit').hidden, true);
    assert.equal($('app-signin-second-text').textContent, 'Use your passkey to finish signing in.');
    await click('app-signin-passkey');
    assert.equal(asked.length, 1);
    assert.deepEqual([...new Uint8Array(asked[0].allowCredentials[0].id)], [1, 2, 3]);
    assert.deepEqual(env.fetch.callsTo('POST /api/auth/second-step').at(-1).json, { passkey: { id: 'AQID', rawId: 'AQID', type: 'public-key', response: { clientDataJSON: 'AQ', authenticatorData: 'Ag', signature: 'Aw' } } });
    assert.deepEqual(app.get().account.user, MIA);
  });

  it('a passkey the browser refuses says why and nothing is sent', async () => {
    const credentials = { get: async () => { throw new DOMException('The operation is insecure.', 'SecurityError'); }, create: async () => null };
    const { $, click, password } = await boot(twoStepServer({ methods: ['passkey', 'recovery'] }), { url: 'https://speech.example.com/web#reader' }, credentials);
    await password();
    await click('app-signin-passkey');
    assert.match($('app-signin-second-error').textContent, /host name with a trusted certificate/);
    assert.equal(env.fetch.callsTo('POST /api/auth/second-step').length, 0);
  });

  it('what the server tells the account once (wrong two-step codes) stays on screen until dismissed, after the reload when the page reloads', async () => {
    const NOTICE = "Someone entered wrong two-step codes for this account; if it wasn't you, change your password.";
    const withNotice = (server) => {
      const second = server.routes['POST /api/auth/second-step'];
      server.routes['POST /api/auth/second-step'] = (req) => {
        const answer = second(req);
        return server.user ? json(200, { ...ME(MIA), notices: [NOTICE] }) : answer;
      };
      return server;
    };
    const alerts = () => [...document.querySelectorAll('#app-toasts-alert .toast__msg')].map((el) => el.textContent);
    let t = await boot(withNotice(twoStepServer()));
    await t.password();
    t.$('app-signin-code').value = '123456';
    await t.submit('app-signin-second');
    assert.deepEqual(alerts(), [NOTICE]);
    await settle(env, 20000);
    assert.deepEqual(alerts(), [NOTICE], 'an alert toast stays');
    env.restore();
    // Another account used this browser last: the page reloads, and the notice shows after it, once.
    t = await boot(withNotice(twoStepServer()), { seed: { 'open-speech-account': '7' } });
    await t.password();
    t.$('app-signin-code').value = '123456';
    await t.submit('app-signin-second');
    assert.equal(env.window.__reloads, 1);
    assert.deepEqual(alerts(), [], 'not before the reload');
    const signin = await load('shell/signin.js');
    signin.initSignIn();
    assert.deepEqual(alerts(), [NOTICE]);
    assert.equal(env.localStorage.__data['open-speech-signin-notices'], undefined, 'shown once');
    signin.initSignIn();
    assert.deepEqual(alerts(), [NOTICE]);
  });

  it('secondStepOffer and sixDigits', async () => {
    env = await shellEnv();
    const { secondStepOffer, sixDigits } = await load('shell/signin.js');
    const yes = { available: true, reason: '' };
    const no = { available: false, reason: 'needs a host name' };
    assert.deepEqual(secondStepOffer(['totp', 'passkey', 'recovery'], yes), { code: true, recovery: true, passkey: true, startWithRecovery: false, note: '' });
    assert.deepEqual(secondStepOffer(['passkey', 'recovery'], no), { code: false, recovery: true, passkey: false, startWithRecovery: true, note: 'needs a host name' });
    assert.equal(sixDigits(' 12 34-56 '), '123456');
    assert.equal(sixDigits('12345'), '');
    assert.equal(sixDigits('١٢٣٤٥٦'), '', 'ASCII digits only');
  });
});
