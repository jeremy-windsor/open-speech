import { describe, it, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { json } from '../harness/fakes.js';
import { shellEnv, load, settle } from './helpers.js';

let env;
afterEach(() => env?.restore());

const ME = (user, mustChange = false) => ({ user, via: 'session', must_change_password: mustChange, reauth_required: false });
const MIA = { id: 2, username: 'mia', role: 'member' };
const LOGIN_REQUIRED = () => json(401, { error: { message: 'Sign in to continue.', code: 'login_required' } });

/** A users-mode server: nobody signed in until POST /api/auth/login with mia's password. */
function usersServer({ mustChange = false } = {}) {
  const server = { user: null, mustChange };
  const signedIn = (fn) => () => (server.user && !server.mustChange ? fn() : (server.user ? json(403, { error: { message: 'Change your password before anything else.', code: 'password_change_required' } }) : LOGIN_REQUIRED()));
  server.routes = {
    'GET /api/auth/me': () => json(200, ME(server.user, server.mustChange)),
    'POST /api/auth/login': (req) => {
      if (req.json && req.json.username === 'mia' && req.json.password === 'the right one') {
        server.user = MIA;
        return json(200, ME(MIA, server.mustChange));
      }
      return json(401, { error: { message: 'Wrong user name or password.', code: 'invalid_credentials' } });
    },
    'POST /api/auth/password': (req) => {
      if (req.json.current !== 'the right one') return json(403, { error: { message: "That isn't your current password.", code: 'wrong_password' } });
      server.mustChange = false;
      return json(200, ME(MIA));
    },
    'POST /api/auth/logout': () => { server.user = null; return null; },
    'GET /api/models': signedIn(() => json(200, { models: [], default_tts_model: 'kokoro', default_stt_model: '' })),
    'GET /v1/reader/documents': signedIn(() => json(200, { documents: [] })),
  };
  return server;
}

async function boot(server, options = {}) {
  env = await shellEnv({ routes: server.routes, ...options });
  const shell = await load('shell/index.js');
  const { app } = await load('core/store.js');
  await shell.boot();
  await settle(env);
  const $ = (id) => document.getElementById(id);
  const submit = async (formId) => {
    $(formId).dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    await settle(env);
  };
  return { shell, app, $, submit };
}

describe('shell/signin', () => {
  it('nobody signed in: the sign-in screen covers the app, which is inert, and no connection banner shows', async () => {
    const { $ } = await boot(usersServer());
    assert.equal($('app-signin').hidden, false);
    assert.equal($('app').hasAttribute('inert'), true);
    assert.equal($('app-signin-form').hidden, false);
    assert.equal($('app-signin-change').hidden, true);
    assert.equal(document.activeElement, $('app-signin-user'));
    assert.equal($('app-conn-banner').getAttribute('data-state'), '', 'the screen says it; the banner stays quiet');
  });

  it('a wrong password shows the server\'s words at the field; the right one opens the app and reloads the view\'s data', async () => {
    const server = usersServer();
    const { $, submit, app } = await boot(server);
    $('app-signin-user').value = 'mia';
    $('app-signin-password').value = 'a guess';
    await submit('app-signin-form');
    assert.equal($('app-signin-error').hidden, false);
    assert.equal($('app-signin-error').textContent, 'Wrong user name or password.');
    assert.equal($('app-signin-password').getAttribute('aria-invalid'), 'true');
    const before = env.fetch.callsTo('GET /api/models').length;
    $('app-signin-password').value = 'the right one';
    await submit('app-signin-form');
    assert.equal($('app-signin').hidden, true);
    assert.equal($('app').hasAttribute('inert'), false);
    assert.equal($('app-signin-password').value, '', 'the password is not kept');
    assert.deepEqual(app.get().account.user, MIA);
    assert.ok(env.fetch.callsTo('GET /api/models').length > before, 'the status checks run again');
    assert.equal(app.get().connection.state, 'online');
  });

  it('a sign-in with the password alone shows what the server tells the account once', async () => {
    const server = usersServer();
    const login = server.routes['POST /api/auth/login'];
    server.routes['POST /api/auth/login'] = (req) => {
      const answer = login(req);
      return server.user ? json(200, { ...ME(MIA), notices: ['Someone entered wrong two-step codes for this account.'] }) : answer;
    };
    const { $, submit } = await boot(server);
    $('app-signin-user').value = 'mia';
    $('app-signin-password').value = 'the right one';
    await submit('app-signin-form');
    assert.deepEqual([...document.querySelectorAll('#app-toasts-alert .toast__msg')].map((el) => el.textContent),
      ['Someone entered wrong two-step codes for this account.']);
  });

  it('empty fields are refused at the form, nothing is sent', async () => {
    const { $, submit } = await boot(usersServer());
    await submit('app-signin-form');
    assert.equal($('app-signin-error').textContent, 'Enter your user name.');
    assert.equal(env.fetch.callsTo('POST /api/auth/login').length, 0);
  });

  it('a forced password change keeps the screen up with the new-password form until it is done', async () => {
    const server = usersServer({ mustChange: true });
    const { $, submit, app } = await boot(server);
    $('app-signin-user').value = 'mia';
    $('app-signin-password').value = 'the right one';
    await submit('app-signin-form');
    assert.equal($('app-signin').hidden, false);
    assert.equal($('app-signin-form').hidden, true);
    assert.equal($('app-signin-change').hidden, false);
    assert.equal($('app-signin-title').textContent, 'Choose a new password');
    assert.equal($('app-signin-current').value, 'the right one', 'the password just typed fills Current');
    $('app-signin-new').value = 'short';
    $('app-signin-repeat').value = 'short';
    await submit('app-signin-change');
    assert.equal($('app-signin-change-error').textContent, 'The new password needs at least 12 characters.');
    $('app-signin-new').value = 'a long new password';
    $('app-signin-repeat').value = 'a long new passwork';
    await submit('app-signin-change');
    assert.equal($('app-signin-change-error').textContent, "The two new passwords don't match.");
    assert.equal(env.fetch.callsTo('POST /api/auth/password').length, 0);
    $('app-signin-repeat').value = 'a long new password';
    await submit('app-signin-change');
    assert.deepEqual(env.fetch.callsTo('POST /api/auth/password')[0].json, { current: 'the right one', new: 'a long new password' });
    assert.equal($('app-signin').hidden, true);
    assert.equal(app.get().account.mustChange, false);
  });

  it('signing out from the screen ends the session and reloads the page at its start', async () => {
    const server = usersServer({ mustChange: true });
    const { $, submit } = await boot(server, { url: 'http://127.0.0.1:8100/web#reader' });
    $('app-signin-user').value = 'mia';
    $('app-signin-password').value = 'the right one';
    await submit('app-signin-form');
    $('app-signin-change-signout').dispatchEvent(new MouseEvent('click', { bubbles: true }));
    await settle(env);
    assert.equal(env.fetch.callsTo('POST /api/auth/logout').length, 1);
    assert.equal(env.window.__reloads, 1);
    assert.equal(location.hash, '', 'the next person starts at the start');
  });

  it('a session that ends while in use (401 login_required) brings the screen back', async () => {
    const server = usersServer();
    server.user = MIA;
    const { $, app } = await boot(server);
    assert.equal($('app-signin').hidden, true);
    server.user = null;
    const api = await load('core/api.js');
    await api.get('/api/models').catch(() => {});
    await settle(env);
    assert.equal(app.get().account.user, null);
    assert.equal($('app-signin').hidden, false);
  });

  it('a lockout names failed sign-ins; signed out, the banner stays quiet', async () => {
    env = await shellEnv();
    const { bannerModel } = await load('shell/banners.js');
    assert.equal(bannerModel({ state: 'locked' }).title, 'Too many failed sign-ins from this device.');
    assert.equal(bannerModel({ state: 'unauthorized', signIn: true }), null);
    assert.equal(bannerModel({ state: 'unauthorized' }), null);
  });

  it('it waits for the server: a page whose /api/auth/me has not answered shows no sign-in screen yet', async () => {
    const { $ } = await boot({ routes: { 'GET /api/auth/me': () => new Promise(() => {}) } });
    assert.equal($('app-signin').hidden, true);
    assert.equal($('app').hasAttribute('inert'), false);
  });

  it('newPasswordProblem: 12 to 128 characters, matching, and not the current one', async () => {
    env = await shellEnv();
    const { newPasswordProblem } = await load('shell/signin.js');
    assert.equal(newPasswordProblem('x'.repeat(11), 'x'.repeat(11)), 'The new password needs at least 12 characters.');
    assert.equal(newPasswordProblem('x'.repeat(129), 'x'.repeat(129)), 'The new password can have at most 128 characters.');
    assert.equal(newPasswordProblem('twelve chars', 'twelve charz'), "The two new passwords don't match.");
    assert.equal(newPasswordProblem('twelve chars', 'twelve chars', 'twelve chars'), 'The new password must differ from the current one.');
    assert.equal(newPasswordProblem('twelve chars', 'twelve chars', 'admin'), '');
  });
});
