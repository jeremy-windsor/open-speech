// Settings › Account (with API tokens) and Settings › Users.
import { describe, it, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, importFresh } from '../harness/env.js';
import { mountSettings, settle, json, textOf, toasts } from './helpers.js';

let t;
afterEach(() => t?.env.restore());

const BOSS = { id: 1, username: 'boss', role: 'admin' };
const MIA = { id: 2, username: 'mia', role: 'member' };
const SESSIONS = [
  { id: 's1', created_at: '2026-11-20T10:00:00Z', last_seen_at: '2026-11-20T12:00:00Z', expires_at: '2027-02-18T10:00:00Z', user_agent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36', ip: '192.168.1.20', current: true },
  { id: 's2', created_at: '2026-11-19T10:00:00Z', last_seen_at: '2026-11-19T12:00:00Z', expires_at: '2027-02-17T10:00:00Z', user_agent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1', ip: '192.168.1.31', current: false },
];
const TOKENS = [
  { id: 7, name: 'Home Assistant', prefix: 'os_AbCd1234', user_id: 2, username: 'mia', created_at: '2026-11-20T10:00:00Z', last_used_at: null, expires_at: null },
];
const USERS = [
  { id: 1, username: 'boss', role: 'admin', disabled: false, must_change_password: false },
  { id: 2, username: 'mia', role: 'member', disabled: false, must_change_password: true },
];

async function signedIn(user, routes = {}) {
  t = await mountSettings({ routes: {
    'GET /api/auth/sessions': () => json(200, { sessions: SESSIONS }),
    'GET /api/auth/users': () => json(200, { users: USERS }),
    'GET /api/auth/tokens': () => json(200, { tokens: TOKENS }),
    'GET /api/auth/two-step': () => json(200, { enabled: false, totp: false, recovery_codes_left: 0, passkeys: [], passkeys_available: false, passkeys_note: '' }),
    ...routes,
  } });
  t.app.set({ account: { checked: true, user, mustChange: false } });
  await settle(t.env);
  return t;
}

const click = async (el) => {
  t.env.click(el);
  for (let i = 0; i < 4; i += 1) await settle(t.env);
};
const submit = async (form) => {
  form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
  for (let i = 0; i < 4; i += 1) await settle(t.env);
};

describe('settings: account', () => {
  it('signed out: Account and Users stay hidden, and there is no API key field anywhere', async () => {
    t = await mountSettings();
    assert.equal(t.$('se-account').hidden, true);
    assert.equal(t.$('se-users').hidden, true);
    assert.equal(t.$('se-toc-account').hidden, true);
    assert.equal(t.$('se-api-key'), null);
    assert.equal(t.$('se-connection'), null);
  });

  it('who is signed in, the devices with this one marked', async () => {
    await signedIn(MIA);
    assert.equal(t.$('se-account').hidden, false);
    assert.equal(t.$('se-users').hidden, true, 'a member has no Users section');
    assert.equal(t.$('se-assistant-title').closest('section').hidden, true, 'nor the AI assistant section: admins define the AI assistants');
    assert.equal(textOf(t.$('se-account-name')), 'mia');
    assert.equal(textOf(t.$('se-account-role')), 'Member');
    const rows = t.$('se-sessions-list').querySelectorAll('.se-acct__row');
    assert.deepEqual(rows.map((r) => textOf(r.querySelector('.se-acct__name'))), ['Chrome on Windows', 'Safari on iPhone']);
    assert.match(textOf(rows[0].querySelector('.se-acct__meta')), /^This device · 192\.168\.1\.20 · last used /);
    assert.equal(rows[0].querySelector('[data-session]'), null, 'this device signs out with Sign out');
    assert.equal(rows[1].querySelector('[data-session]').getAttribute('aria-label'), 'Sign out Safari on iPhone');
  });

  it('the known browsers show under the devices, each with Forget; none, and the list stays hidden', async () => {
    const DEVICES = [
      { id: 4, created_at: '2026-11-01T10:00:00Z', last_used_at: '2026-11-20T12:00:00Z', user_agent: SESSIONS[0].user_agent, current: true },
      { id: 5, created_at: '2026-10-01T10:00:00Z', last_used_at: '2026-10-02T12:00:00Z', user_agent: SESSIONS[1].user_agent, current: false },
    ];
    await signedIn(MIA, {
      'GET /api/auth/sessions': () => json(200, { sessions: SESSIONS, devices: DEVICES }),
      'DELETE /api/auth/devices/:id': () => null,
    });
    assert.equal(t.$('se-devices').hidden, false);
    assert.equal(textOf(t.$('se-devices-title')), 'Known browsers');
    const rows = t.$('se-devices-list').querySelectorAll('.se-acct__row');
    assert.deepEqual(rows.map((r) => textOf(r.querySelector('.se-acct__name'))), ['Chrome on Windows', 'Safari on iPhone']);
    assert.match(textOf(rows[0].querySelector('.se-acct__meta')), /^This browser · first signed in .+ · last used /);
    assert.equal(rows[1].querySelector('[data-device]').getAttribute('aria-label'), 'Forget Safari on iPhone');
    await click(rows[1].querySelector('[data-device]'));
    assert.equal(t.env.fetch.callsTo('DELETE /api/auth/devices/:id')[0].path, '/api/auth/devices/5');
    assert.equal(textOf(t.$('se-account-status')), 'That browser is forgotten.');
    t.env.restore();
    await signedIn(MIA);
    assert.equal(t.$('se-devices').hidden, true);
  });

  it('a device signs out on its own, or all the others at once', async () => {
    await signedIn(MIA, {
      'DELETE /api/auth/sessions/:id': () => null,
      'DELETE /api/auth/sessions': () => json(200, { ended: 1 }),
    });
    await click(t.$('se-sessions-list').querySelector('[data-session="s2"]'));
    assert.equal(t.env.fetch.callsTo('DELETE /api/auth/sessions/:id')[0].path, '/api/auth/sessions/s2');
    assert.equal(textOf(t.$('se-account-status')), 'That device is signed out.');
    await click(t.$('se-sessions-others'));
    assert.equal(textOf(t.$('se-account-status')), 'Signed out 1 other device.');
  });

  it('Change password checks the fields first, then says the other devices are signed out', async () => {
    await signedIn(MIA, { 'POST /api/auth/password': () => json(200, { mode: 'users', user: MIA, must_change_password: false }) });
    t.$('se-password-current').value = 'old password here';
    t.$('se-password-new').value = 'new password here';
    t.$('se-password-repeat').value = 'new password herE';
    await submit(t.$('se-password-form'));
    assert.equal(textOf(t.$('se-password-error')), "The two new passwords don't match.");
    assert.equal(t.env.fetch.callsTo('POST /api/auth/password').length, 0);
    t.$('se-password-repeat').value = 'new password here';
    await submit(t.$('se-password-form'));
    assert.deepEqual(t.env.fetch.callsTo('POST /api/auth/password')[0].json, { current: 'old password here', new: 'new password here' });
    assert.equal(textOf(t.$('se-account-status')), 'Password changed. Your other devices are signed out.');
    assert.equal(t.$('se-password-current').value, '');
  });

  it('a wrong current password shows at its field', async () => {
    await signedIn(MIA, { 'POST /api/auth/password': () => json(403, { error: { message: "That isn't your current password.", code: 'wrong_password', param: 'current' } }) });
    t.$('se-password-current').value = 'not it at all';
    t.$('se-password-new').value = 'new password here';
    t.$('se-password-repeat').value = 'new password here';
    await submit(t.$('se-password-form'));
    assert.equal(textOf(t.$('se-password-error')), "That isn't your current password.");
    assert.equal(t.$('se-password-current').getAttribute('aria-invalid'), 'true');
  });

  it('Sign out asks first, then signs out', async () => {
    await signedIn(MIA, { 'POST /api/auth/logout': () => null });
    await click(t.$('se-signout'));
    assert.equal(t.$('app-confirm').open, true);
    t.env.click(t.$('app-confirm-ok'));
    for (let i = 0; i < 4; i += 1) await settle(t.env);
    assert.equal(t.env.fetch.callsTo('POST /api/auth/logout').length, 1);
    assert.equal(t.app.get().account.user, null);
  });
});

describe('settings: API tokens', () => {
  it('lists your tokens by name and first characters, never the token', async () => {
    await signedIn(MIA);
    const rows = t.$('se-tokens-list').querySelectorAll('.se-acct__row');
    assert.equal(rows.length, 1);
    assert.equal(textOf(rows[0].querySelector('.se-acct__name')), 'Home Assistant');
    assert.match(textOf(rows[0].querySelector('.se-acct__meta')), /^os_AbCd1234 · created .* · never used · no expiry$/);
  });

  it('Create token asks for the password when the server wants it, then shows the token once with Copy', async () => {
    let asked = 0;
    await signedIn(MIA, {
      'POST /api/auth/tokens': (req) => ((asked += 1) === 1
        ? json(403, { error: { message: 'Enter your password again to do this.', code: 'reauth_required' } })
        : json(201, { ...TOKENS[0], id: 8, name: req.json.name, prefix: 'os_NewToken', token: 'os_NewToken-the-whole-secret' })),
      'POST /api/auth/reauth': () => json(200, { ok: true }),
    });
    await submit(t.$('se-token-form'));
    assert.equal(textOf(t.$('se-token-error')), 'Give the token a name, such as the script or device that uses it.');
    t.$('se-token-name').value = 'Laptop script';
    t.$('se-token-expiry').value = '90';
    await submit(t.$('se-token-form'));
    assert.equal(t.$('app-prompt').open, true);
    t.$('app-prompt-input').value = 'my password here';
    t.$('app-prompt-form').dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    for (let i = 0; i < 6; i += 1) await settle(t.env);
    assert.deepEqual(t.env.fetch.callsTo('POST /api/auth/tokens')[1].json, { name: 'Laptop script', expires_days: 90 });
    assert.equal(t.$('se-token-new').hidden, false);
    assert.equal(t.$('se-token-value').value, 'os_NewToken-the-whole-secret');
    await click(t.$('se-token-done'));
    assert.equal(t.$('se-token-new').hidden, true);
    assert.equal(t.$('se-token-value').value, '', 'the token is gone from the page');
  });

  it('Revoke asks first, then revokes', async () => {
    await signedIn(MIA, { 'DELETE /api/auth/tokens/:id': () => null });
    await click(t.$('se-tokens-list').querySelector('[data-token="7"]'));
    assert.equal(t.$('app-confirm').open, true);
    t.env.click(t.$('app-confirm-ok'));
    for (let i = 0; i < 4; i += 1) await settle(t.env);
    assert.equal(t.env.fetch.callsTo('DELETE /api/auth/tokens/:id')[0].path, '/api/auth/tokens/7');
    assert.equal(textOf(t.$('se-account-status')), 'The token is revoked.');
  });

  it('an admin sees and revokes the tokens of any user, giving the password again when the server wants it', async () => {
    let asked = 0;
    await signedIn(BOSS, {
      'GET /api/auth/users/:id/tokens': () => json(200, { tokens: TOKENS }),
      'DELETE /api/auth/tokens/:id': () => ((asked += 1) === 1
        ? json(403, { error: { message: 'Enter your password again to do this.', code: 'reauth_required' } })
        : null),
      'POST /api/auth/reauth': () => json(200, { ok: true }),
    });
    await click(t.$('se-users-list').querySelector('[data-user-action="tokens"][data-user-id="2"]'));
    const revoke = t.$('se-users-list').querySelector('[data-user-action="revoke-token"]');
    assert.equal(revoke.getAttribute('aria-label'), 'Revoke Home Assistant of mia');
    await click(revoke);
    t.env.click(t.$('app-confirm-ok'));
    for (let i = 0; i < 4; i += 1) await settle(t.env);
    assert.equal(t.$('app-prompt').open, true, 'the password is asked for');
    t.$('app-prompt-input').value = 'my password here';
    t.$('app-prompt-form').dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    for (let i = 0; i < 12; i += 1) await settle(t.env);
    const sent = t.env.fetch.callsTo('DELETE /api/auth/tokens/:id');
    assert.equal(sent.length, 2);
    assert.equal(sent[1].path, '/api/auth/tokens/7');
    assert.equal(textOf(t.$('se-users-status')), 'Revoked a token of mia.');
  });
});

describe('settings: users (admins)', () => {
  it('an admin sees every account with its actions; their own row has no Delete or Disable', async () => {
    await signedIn(BOSS);
    assert.equal(t.$('se-users').hidden, false);
    assert.equal(t.$('se-toc-users').hidden, false);
    const rows = t.$('se-users-list').querySelectorAll('.se-acct__row');
    assert.deepEqual(rows.map((r) => textOf(r.querySelector('.se-acct__name'))), ['boss (you)', 'mia']);
    assert.equal(textOf(rows[1].querySelector('.se-acct__meta')), 'Member · must choose a new password');
    assert.deepEqual(rows[0].querySelectorAll('[data-user-action]').map((b) => b.getAttribute('data-user-action')), ['member', 'password', 'tokens']);
    assert.deepEqual(rows[1].querySelectorAll('[data-user-action]').map((b) => b.getAttribute('data-user-action')), ['admin', 'disable', 'password', 'tokens', 'delete']);
  });

  it('Add a user: a sensitive change asks for the password again when the server wants it, then runs once more', async () => {
    let asked = 0;
    await signedIn(BOSS, {
      'POST /api/auth/users': (req) => ((asked += 1) === 1
        ? json(403, { error: { message: 'Enter your password again to do this.', code: 'reauth_required' } })
        : json(201, { id: 3, username: req.json.username, role: req.json.role, disabled: false, must_change_password: true })),
      'POST /api/auth/reauth': () => json(200, { ok: true }),
    });
    t.$('se-user-name').value = 'kim';
    t.$('se-user-password').value = 'a first password';
    t.$('se-user-role').value = 'admin';
    await submit(t.$('se-user-form'));
    assert.equal(t.$('app-prompt').open, true, 'the password is asked for');
    assert.equal(t.$('app-prompt-input').type, 'password');
    t.$('app-prompt-input').value = ' my password ';
    t.$('app-prompt-form').dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    for (let i = 0; i < 6; i += 1) await settle(t.env);
    assert.deepEqual(t.env.fetch.callsTo('POST /api/auth/reauth')[0].json, { password: ' my password ' }, 'a password is sent as typed');
    const sent = t.env.fetch.callsTo('POST /api/auth/users');
    assert.equal(sent.length, 2);
    assert.deepEqual(sent[1].json, { username: 'kim', password: 'a first password', role: 'admin' });
    assert.equal(textOf(t.$('se-users-status')), 'Added kim. They choose their own password when they first sign in.');
    assert.equal(t.$('se-user-name').value, '');
    assert.equal(t.$('app-prompt-input').type, 'text', 'the prompt is a plain field again');
  });

  it('Delete asks first, naming the data that goes with the account, deletes and says so', async () => {
    await signedIn(BOSS, { 'DELETE /api/auth/users/:id': () => null });
    await click(t.$('se-users-list').querySelector('[data-user-action="delete"][data-user-id="2"]'));
    assert.match(textOf(t.$('app-confirm')), /everything it saved go for good.*disable the account instead/s);
    assert.equal(textOf(t.$('app-confirm-ok')), 'Delete account and data');
    t.env.click(t.$('app-confirm-ok'));
    for (let i = 0; i < 8; i += 1) await settle(t.env);
    assert.equal(t.env.fetch.callsTo('DELETE /api/auth/users/:id')[0].path, '/api/auth/users/2');
    assert.equal(textOf(t.$('se-users-status')), 'mia and everything they saved are deleted.');
  });

  it('a refused change shows the server\'s reason', async () => {
    await signedIn(BOSS, { 'PATCH /api/auth/users/:id': () => json(409, { error: { message: 'This is the only admin left: make another admin first.', code: 'last_admin' } }) });
    await click(t.$('se-users-list').querySelector('[data-user-action="member"]'));
    assert.equal(textOf(t.$('se-users-status')), 'This is the only admin left: make another admin first.');
    assert.equal(toasts(t).length, 0);
  });

  it('Reset two-step asks first, then turns another account\'s two-step sign-in off and says they are signed out', async () => {
    await signedIn(BOSS, {
      'GET /api/auth/users': () => json(200, { users: [USERS[0], { ...USERS[1], must_change_password: false, two_step: true }] }),
      'DELETE /api/auth/users/:id/two-step': () => null,
    });
    const rows = t.$('se-users-list').querySelectorAll('.se-acct__row');
    assert.equal(textOf(rows[1].querySelector('.se-acct__meta')), 'Member · two-step sign-in');
    assert.equal(rows[0].querySelector('[data-user-action="two-step"]'), null, 'not your own: that is in Account');
    await click(rows[1].querySelector('[data-user-action="two-step"]'));
    assert.match(textOf(t.$('app-confirm')), /signed out everywhere.*API tokens keep working/s);
    t.env.click(t.$('app-confirm-ok'));
    for (let i = 0; i < 8; i += 1) await settle(t.env);
    assert.equal(t.env.fetch.callsTo('DELETE /api/auth/users/:id/two-step')[0].path, '/api/auth/users/2/two-step');
    assert.equal(textOf(t.$('se-users-status')), 'mia signs in with the password alone now and is signed out everywhere.');
  });

  it('a short first password is refused at the form', async () => {
    await signedIn(BOSS);
    t.$('se-user-name').value = 'kim';
    t.$('se-user-password').value = 'short';
    await submit(t.$('se-user-form'));
    assert.equal(textOf(t.$('se-user-error')), 'The password needs at least 12 characters.');
    assert.equal(t.env.fetch.callsTo('POST /api/auth/users').length, 0);
  });
});

describe('settings: account, pure parts', () => {
  it('deviceName and userMeta', async () => {
    installBrowserEnv();
    const { deviceName } = await importFresh('views/settings/account.js');
    const { userMeta } = await importFresh('views/settings/users.js');
    assert.equal(deviceName('Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0'), 'Firefox on Linux');
    assert.equal(deviceName('Mozilla/5.0 (Windows NT 10.0) AppleWebKit/537.36 Chrome/140.0 Safari/537.36 Edg/140.0'), 'Edge on Windows');
    assert.equal(deviceName('curl/8.5.0'), 'curl/8.5.0');
    assert.equal(deviceName(''), 'Unknown device');
    assert.equal(userMeta({ role: 'admin', disabled: true }), 'Admin · disabled');
  });
});
