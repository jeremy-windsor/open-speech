// Settings › Account › Two-step sign-in: the authenticator app, recovery codes, passkeys, turning it off, and the
// second step when a change asks for the password again.
import { describe, it, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, importFresh } from '../harness/env.js';
import { mountSettings, settle, json, textOf, toasts } from './helpers.js';

let t;
let passkeyGlobal = false;
afterEach(() => {
  if (passkeyGlobal) delete globalThis.PublicKeyCredential;
  passkeyGlobal = false;
  t?.env.restore();
});

const MIA = { id: 2, username: 'mia', role: 'member' };
const OFF = { enabled: false, totp: false, recovery_codes_left: 0, passkeys: [], passkeys_available: false, passkeys_note: "Passkeys need this server's host name with a trusted certificate (such as speech.example.com). Browsers don't offer them on an IP address or a page with a certificate warning." };
const CODES = ['aaaa-bbbb-cccc-dddd', 'eeee-ffff-gggg-hhhh', 'jjjj-kkkk-mmmm-nnnn', 'pppp-qqqq-rrrr-ssss', 'tttt-vvvv-wwww-xxxx', 'yyyy-zzzz-0000-1111', '2222-3333-4444-5555', '6666-7777-8888-9999', 'abcd-efgh-jkmn-pqrs', 'tvwx-yz01-2345-6789'];
const ON = { ...OFF, enabled: true, totp: true, recovery_codes_left: 10 };
const KEY = { id: 4, name: 'YubiKey', host: 'speech.example.com', created_at: '2026-11-20T10:00:00Z', last_used_at: null, here: true };

async function signedIn(routes = {}, env = {}, credentials = null) {
  t = await mountSettings({ routes: {
    'GET /api/auth/sessions': () => json(200, { sessions: [] }),
    'GET /api/auth/tokens': () => json(200, { tokens: [] }),
    'GET /api/auth/two-step': () => json(200, OFF),
    ...routes,
  }, env });
  if (credentials) withPasskeys(credentials);
  t.app.set({ account: { checked: true, user: MIA, mustChange: false } });
  await settle(t.env);
  return t;
}

const flush = async (n = 6) => { for (let i = 0; i < n; i += 1) await settle(t.env); };
const click = async (el) => { t.env.click(el); await flush(); };
const answerPrompt = async (value) => {
  assert.equal(t.$('app-prompt').open, true, 'a prompt asks');
  t.$('app-prompt-input').value = value;
  t.$('app-prompt-form').dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
  await flush(10);
};
const answerConfirm = async (ok = true) => {
  assert.equal(t.$('app-confirm').open, true, 'a confirm asks');
  t.env.click(t.$(ok ? 'app-confirm-ok' : 'app-confirm-cancel'));
  await flush(10);
};

/** A browser with passkeys on a page by a host name. */
function withPasskeys(credentials) {
  globalThis.PublicKeyCredential = function PublicKeyCredential() {};
  passkeyGlobal = true;
  navigator.credentials = credentials;
}

describe('settings: two-step sign-in', () => {
  it('off by default: the state says so, the app can be set up, and on an IP address passkeys say why they are missing', async () => {
    await signedIn();
    assert.equal(textOf(t.$('se-twostep-state')), 'Off: your password alone signs you in.');
    assert.equal(t.$('se-totp-off').hidden, false);
    assert.equal(t.$('se-twostep-on').hidden, true, 'nothing to turn off');
    assert.equal(t.$('se-passkey-add').hidden, true);
    assert.match(textOf(t.$('se-passkeys-note')), /host name with a trusted certificate.*IP address/);
  });

  it('Set up shows the QR code and the key, a code turns it on, and the recovery codes show once with Copy and Download', async () => {
    let confirmed = 0;
    await signedIn({
      'POST /api/auth/two-step/totp': () => json(200, { secret: 'ABCD EFGH IJKL MNOP', uri: 'otpauth://totp/x', qr_svg: '<svg xmlns="http://www.w3.org/2000/svg"></svg>' }),
      'POST /api/auth/two-step/totp/confirm': (req) => ((confirmed += 1) === 1
        ? json(422, { error: { message: "That code isn't right. Check that the device's clock is right and enter the newest code.", code: 'wrong_code', param: 'code' } })
        : json(200, { ...ON, recovery_codes: CODES, code: req.json.code })),
    });
    await click(t.$('se-totp-start'));
    await answerPrompt('my password here');
    assert.deepEqual(t.env.fetch.callsTo('POST /api/auth/two-step/totp')[0].json, { password: 'my password here' }, 'turning it on asks for the password');
    assert.equal(t.$('se-totp-setup').hidden, false);
    assert.match(t.$('se-totp-qr').getAttribute('src'), /^blob:/, 'the server\'s SVG, as a blob: URL');
    assert.equal(t.env.objectUrls.get(t.$('se-totp-qr').getAttribute('src')).type, 'image/svg+xml');
    assert.equal(textOf(t.$('se-totp-secret')), 'ABCD EFGH IJKL MNOP');
    assert.equal(t.$('se-totp-code').getAttribute('autocomplete'), 'one-time-code');
    t.$('se-totp-code').value = '12';
    t.$('se-totp-setup').dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    await flush();
    assert.equal(textOf(t.$('se-totp-error')), 'Enter the 6 digits the app shows.');
    assert.equal(t.env.fetch.callsTo('POST /api/auth/two-step/totp/confirm').length, 0);
    t.$('se-totp-code').value = '000 000';
    t.$('se-totp-setup').dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    await flush();
    assert.match(textOf(t.$('se-totp-error')), /^That code isn't right/);
    t.$('se-totp-code').value = '123 456';
    t.$('se-totp-setup').dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    await flush();
    assert.deepEqual(t.env.fetch.callsTo('POST /api/auth/two-step/totp/confirm')[1].json, { code: '123456' });
    assert.equal(t.$('se-totp-setup').hidden, true);
    assert.ok(t.env.revokedUrls.length >= 1, 'the QR code is gone from the page');
    assert.equal(t.$('se-recovery-new').hidden, false);
    assert.deepEqual(t.$('se-recovery-codes').querySelectorAll('li').map(textOf), CODES);
    assert.equal(textOf(t.$('se-account-status')), 'Two-step sign-in is on and your other devices are signed out. Review your API tokens: they keep working without a second step.');
    assert.equal(textOf(t.$('se-twostep-state')), 'On: after your password, you sign in with a code from your authenticator app. 10 recovery codes left.');
    assert.equal(t.$('se-totp-off').hidden, true);
    await click(t.$('se-recovery-copy'));
    assert.equal(t.env.clipboard.written.at(-1), CODES.join('\n'));
    assert.ok(toasts(t).some((x) => x.text === 'Recovery codes copied'));
    const before = t.env.createdUrls.length;
    await click(t.$('se-recovery-download'));
    const file = t.env.objectUrls.get(t.env.createdUrls[before]);
    assert.ok(file, 'a text file is saved');
    await click(t.$('se-recovery-done'));
    assert.equal(t.$('se-recovery-new').hidden, true);
    assert.equal(t.$('se-recovery-codes').querySelectorAll('li').length, 0, 'the codes are gone from the page');
  });

  it('a change asked for the password again also asks for a code when two-step sign-in is on', async () => {
    let tries = 0;
    await signedIn({
      'GET /api/auth/two-step': () => json(200, ON),
      'POST /api/auth/two-step/totp': () => json(409, { error: { message: 'The authenticator app is set up already.', code: 'already_on' } }),
      'POST /api/auth/tokens': () => ((tries += 1) === 1
        ? json(403, { error: { message: 'Enter your password again to do this.', code: 'reauth_required' } })
        : json(201, { id: 9, name: 'x', prefix: 'os_x', token: 'os_x-secret', created_at: null, last_used_at: null, expires_at: null })),
      'POST /api/auth/reauth': (req) => (req.json.code || req.json.recovery_code
        ? json(200, { ok: true })
        : json(403, { error: { message: 'Enter a code from your authenticator app, a recovery code, or use a passkey.', code: 'second_step_required', methods: ['totp', 'recovery'] } })),
    });
    t.$('se-token-name').value = 'Script';
    t.$('se-token-form').dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    await flush();
    await answerPrompt('my password here');
    assert.equal(textOf(t.$('app-prompt-label')), 'Code from your authenticator app, or a recovery code');
    await answerPrompt('654 321');
    const sent = t.env.fetch.callsTo('POST /api/auth/reauth');
    assert.deepEqual(sent.map((c) => c.json), [{ password: 'my password here' }, { code: '654321', password: 'my password here' }]);
    assert.equal(t.$('se-token-value').value, 'os_x-secret');
  });

  it('Turn off asks first, then for the password and a second step; a recovery code works too', async () => {
    await signedIn({
      'GET /api/auth/two-step': () => json(200, ON),
      'POST /api/auth/two-step/off': (req) => (req.json.recovery_code
        ? json(200, OFF)
        : json(403, { error: { message: 'Enter a code from your authenticator app, a recovery code, or use a passkey.', code: 'second_step_required', methods: ['totp', 'recovery'] } })),
    });
    assert.equal(t.$('se-twostep-on').hidden, false);
    await click(t.$('se-twostep-turn-off'));
    await answerConfirm();
    await answerPrompt('my password here');
    await answerPrompt('aaaa-bbbb-cccc-dddd');
    const sent = t.env.fetch.callsTo('POST /api/auth/two-step/off');
    assert.deepEqual(sent.map((c) => c.json), [{ password: 'my password here' }, { recovery_code: 'aaaa-bbbb-cccc-dddd', password: 'my password here' }]);
    assert.equal(textOf(t.$('se-account-status')), 'Two-step sign-in is off.');
    assert.equal(textOf(t.$('se-twostep-state')), 'Off: your password alone signs you in.');
  });

  it('with two-step sign-in on, adding a passkey asks for the password and a second step', async () => {
    const browser = {
      create: async () => ({ id: 'cred', rawId: new Uint8Array([1]).buffer, type: 'public-key',
        response: { clientDataJSON: new Uint8Array([1]).buffer, attestationObject: new Uint8Array([2]).buffer } }),
      get: async () => null,
    };
    await signedIn({
      'GET /api/auth/two-step': () => json(200, { ...ON, passkeys_available: true, passkeys_note: '' }),
      'POST /api/auth/passkeys/register-options': (req) => (req.json.code
        ? json(200, { challenge: 'AAEC', rp: { id: 'speech.example.com', name: 'Open Speech' }, user: { id: 'AQ', name: 'mia', displayName: 'mia' }, excludeCredentials: [] })
        : json(403, { error: { message: 'Enter a code from your authenticator app, a recovery code, or use a passkey.', code: 'second_step_required', methods: ['totp', 'recovery'] } })),
      'POST /api/auth/passkeys': () => json(201, { ...ON, passkeys: [KEY], passkeys_available: true, recovery_codes: null, passkey: KEY }),
    }, { url: 'https://speech.example.com/web#settings' }, browser);
    await click(t.$('se-passkey-add'));
    await answerPrompt('YubiKey');
    await answerPrompt('my password here');
    await answerPrompt('123456');
    const sent = t.env.fetch.callsTo('POST /api/auth/passkeys/register-options').map((c) => c.json);
    assert.deepEqual(sent, [{ password: 'my password here' }, { code: '123456', password: 'my password here' }]);
    assert.equal(textOf(t.$('se-account-status')), 'Added YubiKey.');
  });

  it('New recovery codes ask for the password and show the new ones once', async () => {
    await signedIn({
      'GET /api/auth/two-step': () => json(200, ON),
      'POST /api/auth/two-step/recovery-codes': () => json(200, { ...ON, recovery_codes: CODES }),
    });
    await click(t.$('se-recovery-regenerate'));
    await answerPrompt('my password here');
    assert.deepEqual(t.env.fetch.callsTo('POST /api/auth/two-step/recovery-codes')[0].json, { password: 'my password here' });
    assert.equal(t.$('se-recovery-codes').querySelectorAll('li').length, 10);
    assert.equal(textOf(t.$('se-account-status')), 'New recovery codes are ready. The old ones no longer work.');
  });

  it('passkeys on a host name: Add makes one with the browser, the list renames and deletes, the only one stays', async () => {
    const made = [];
    const browser = {
      create: async ({ publicKey }) => {
        made.push(publicKey);
        return { id: 'cred', rawId: new Uint8Array([1, 2, 3]).buffer, type: 'public-key', authenticatorAttachment: 'cross-platform',
          response: { clientDataJSON: new Uint8Array([123]).buffer, attestationObject: new Uint8Array([9]).buffer, getTransports: () => ['usb'] } };
      },
      get: async () => { throw new Error('not used'); },
    };
    let keys = [];
    await signedIn({
      'GET /api/auth/two-step': () => json(200, { ...OFF, enabled: keys.length > 0, passkeys: keys, passkeys_available: true, passkeys_note: '' }),
      'POST /api/auth/passkeys/register-options': () => json(200, { challenge: 'AAEC', rp: { id: 'speech.example.com', name: 'Open Speech' }, user: { id: 'AQ', name: 'mia', displayName: 'mia' }, pubKeyCredParams: [], excludeCredentials: [] }),
      'POST /api/auth/passkeys': (req) => {
        keys = [{ ...KEY, name: req.json.name }];
        return json(201, { ...ON, totp: false, passkeys: keys, passkeys_available: true, recovery_codes: CODES, passkey: keys[0] });
      },
      'PATCH /api/auth/passkeys/:id': (req) => { keys = [{ ...keys[0], name: req.json.name }]; return json(200, keys[0]); },
      'DELETE /api/auth/passkeys/:id': () => json(409, { error: { message: 'This passkey is your only second step. Turn two-step sign-in off instead.', code: 'last_method' } }),
    }, { url: 'https://speech.example.com/web#settings' }, browser);
    assert.equal(t.$('se-passkey-add').hidden, false);
    assert.equal(textOf(t.$('se-passkeys-note')), 'A passkey on a security key, phone or computer can be your second step instead of a code.');
    await click(t.$('se-passkey-add'));
    await answerPrompt('YubiKey');
    await answerPrompt('my password here');
    assert.deepEqual(t.env.fetch.callsTo('POST /api/auth/passkeys/register-options')[0].json, { password: 'my password here' });
    assert.equal(made.length, 1);
    assert.deepEqual([...new Uint8Array(made[0].challenge)], [0, 1, 2], 'the challenge goes to the browser as bytes');
    const sent = t.env.fetch.callsTo('POST /api/auth/passkeys')[0].json;
    assert.equal(sent.name, 'YubiKey');
    assert.deepEqual(sent.passkey, { id: 'cred', rawId: 'AQID', type: 'public-key', authenticatorAttachment: 'cross-platform', response: { clientDataJSON: 'ew', attestationObject: 'CQ', transports: ['usb'] } });
    assert.equal(t.$('se-recovery-new').hidden, false, 'the first second step shows the recovery codes');
    const row = t.$('se-passkeys-list').querySelector('.se-acct__row');
    assert.equal(textOf(row.querySelector('.se-acct__name')), 'YubiKey');
    assert.match(textOf(row.querySelector('.se-acct__meta')), /^added .* · never used$/);
    await click(row.querySelector('[data-passkey-action="rename"]'));
    await answerPrompt('Blue key');
    assert.deepEqual(t.env.fetch.callsTo('PATCH /api/auth/passkeys/:id')[0].json, { name: 'Blue key' });
    await click(t.$('se-passkeys-list').querySelector('[data-passkey-action="delete"]'));
    await answerConfirm();
    assert.equal(textOf(t.$('se-account-status')), 'This passkey is your only second step. Turn two-step sign-in off instead.');
  });

  it('a browser that refuses a passkey on a page with a certificate warning says it needs a trusted certificate', async () => {
    const browser = { create: async () => { throw new DOMException('The operation is insecure.', 'SecurityError'); }, get: async () => null };
    await signedIn({
      'GET /api/auth/two-step': () => json(200, { ...OFF, passkeys_available: true, passkeys_note: '' }),
      'POST /api/auth/passkeys/register-options': () => json(200, { challenge: 'AAEC', rp: { id: 'speech.example.com', name: 'Open Speech' }, user: { id: 'AQ', name: 'mia', displayName: 'mia' }, excludeCredentials: [] }),
    }, { url: 'https://speech.example.com/web#settings' }, browser);
    await click(t.$('se-passkey-add'));
    await answerPrompt('Laptop');
    await answerPrompt('my password here');
    assert.match(textOf(t.$('se-account-status')), /host name with a trusted certificate/);
    assert.equal(t.env.fetch.callsTo('POST /api/auth/passkeys').length, 0);
  });
});

describe('settings: two-step sign-in, pure parts', () => {
  it('stateText, passkeyMeta, recoveryFile, codeProof and the passkey helpers', async () => {
    installBrowserEnv();
    const { stateText, passkeyMeta, recoveryFile, passkeyNameProblem } = await importFresh('views/settings/twostep.js');
    const { codeProof, methodsOf } = await importFresh('views/settings/proof.js');
    const pk = await importFresh('core/passkeys.js');
    assert.equal(stateText({ enabled: true, totp: true, passkeys: [KEY], recovery_codes_left: 1 }), 'On: after your password, you sign in with a code from your authenticator app or a passkey. 1 recovery code left.');
    assert.equal(stateText({ enabled: true, totp: false, passkeys: [KEY], recovery_codes_left: 0 }), 'On: after your password, you sign in with a passkey. No recovery codes left: make new ones.');
    assert.match(passkeyMeta({ ...KEY, here: false, last_used_at: '2026-11-21T10:00:00Z' }), /^added .* · last used .* · works on speech\.example\.com$/);
    assert.equal(recoveryFile(['a', 'b'], 'mia'), 'Open Speech recovery codes for mia. Each one works once.\n\na\nb\n');
    assert.equal(passkeyNameProblem('  '), 'Give the passkey a name, such as the key or device it is on.');
    assert.deepEqual(codeProof(' 123-456 '), { code: '123456' });
    assert.deepEqual(codeProof('abcd-efgh-jkmn-pqrs'), { recovery_code: 'abcd-efgh-jkmn-pqrs' });
    assert.deepEqual(methodsOf({ body: { error: { methods: ['totp'] } } }), ['totp']);
    assert.deepEqual(methodsOf(new Error('x')), []);
    assert.equal(pk.toBase64url(pk.fromBase64url('_-8A')), '_-8A');
    assert.equal(pk.isIpAddress('192.168.1.5'), true);
    assert.equal(pk.isIpAddress('[fd12::5]'), true);
    assert.equal(pk.isIpAddress('speech.example.com'), false);
    assert.equal(pk.failureText({ name: 'NotAllowedError' }), 'The passkey request was canceled or timed out.');
    assert.equal(pk.failureText({ name: 'SecurityError' }), pk.NEEDS_HOST_NAME);
  });
});
