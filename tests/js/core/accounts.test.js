// core/auth and core/api with accounts: signing in, the session ending, signing out and what the browser forgets.
import { describe, it, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, importFresh } from '../harness/env.js';
import { json } from '../harness/fakes.js';

let env;
afterEach(() => env?.restore());

async function setup({ seed = {}, ...options } = {}) {
  env = installBrowserEnv({ ...options, seed });
  const api = await importFresh('core/api.js');
  const auth = await import('../../../src/static/js/core/auth.js');
  const prefs = await import('../../../src/static/js/core/prefs.js');
  const store = await import('../../../src/static/js/core/store.js');
  auth.__resetForTests();
  prefs.__resetForTests();
  prefs.load();
  auth.init();
  return { api, auth, prefs, app: store.app, on: store.on };
}

const ME = (user, extra = {}) => ({ user, via: 'session', must_change_password: false, reauth_required: false, ...extra });
const MIA = { id: 2, username: 'mia', role: 'member' };
const LOGIN_REQUIRED = { error: { message: 'Sign in to continue.', code: 'login_required' } };

describe('core/auth: accounts', () => {
  it('loadAccount publishes who is signed in, or nobody; a failure leaves it unchecked', async () => {
    let answer = json(200, ME(MIA));
    const { auth, app } = await setup({ routes: { 'GET /api/auth/me': () => answer } });
    assert.deepEqual(await auth.loadAccount(), { checked: true, user: MIA, mustChange: false });
    assert.deepEqual(app.get().account.user, MIA);
    answer = json(200, ME(null));
    assert.deepEqual(await auth.loadAccount(), { checked: true, user: null, mustChange: false });
    auth.__resetForTests();
    answer = json(503, { error: { message: 'busy' } });
    assert.equal((await auth.loadAccount()).checked, false);
  });

  it('signIn remembers the account and emits auth:changed', async () => {
    const { auth, app, on } = await setup({ routes: { 'POST /api/auth/login': () => json(200, ME(MIA)) } });
    const events = [];
    on('auth:changed', (d) => events.push(d));
    const result = await auth.signIn(' mia ', 'pass phrase ok');
    const call = env.fetch.callsTo('POST /api/auth/login')[0];
    assert.deepEqual(call.json, { username: 'mia', password: 'pass phrase ok' });
    assert.equal(call.headers.authorization, undefined);
    assert.equal(result.switched, false);
    assert.equal(env.localStorage.__data['open-speech-account'], '2');
    assert.deepEqual(app.get().account.user, MIA);
    assert.deepEqual(events, [{ signedIn: true }]);
  });

  it('a wrong password is the caller\'s to show: the connection stays as it was', async () => {
    const { auth, app } = await setup({ routes: { 'POST /api/auth/login': () => json(401, { error: { message: 'Wrong user name or password.', code: 'invalid_credentials' } }) } });
    const before = app.get().connection;
    const error = await auth.signIn('mia', 'nope').catch((e) => e);
    assert.equal(error.message, 'Wrong user name or password.');
    assert.equal(error.code, 'invalid_credentials');
    assert.equal(app.get().connection, before);
  });

  it('another account signing in on this browser first forgets what the last one kept', async () => {
    const seed = {
      'open-speech-account': '7', 'open-speech-speak-draft': 'my draft', 'open-speech-voice-favorites': '["kokoro|af_heart"]',
      'open-speech-reader-voice': '{"model":"kokoro","voice":"af_bella"}', 'open-speech-reader-speed': '1.5',
      'open-speech-speak': '{"model":"kokoro"}', 'open-speech-theme': 'dark',
    };
    const { auth, prefs } = await setup({ seed, routes: { 'POST /api/auth/login': () => json(200, ME(MIA)) } });
    prefs.set({ sttPrompt: 'Kubernetes', askAi: { questions: ['my secret question'] } });
    const { switched } = await auth.signIn('mia', 'pass phrase ok');
    assert.equal(switched, true);
    const data = env.localStorage.__data;
    for (const name of ['open-speech-speak-draft', 'open-speech-voice-favorites', 'open-speech-reader-voice', 'open-speech-reader-speed', 'open-speech-speak']) {
      assert.equal(data[name], undefined, name);
    }
    assert.equal(data['open-speech-theme'], 'dark', 'the device keeps its theme');
    assert.equal(prefs.get().sttPrompt, '');
    assert.deepEqual(prefs.get().askAi.questions, []);
    assert.equal(data['open-speech-account'], '2');
  });

  it('signOut ends the session and clears the person\'s data, Ask AI questions and Talk choices included', async () => {
    const seed = { 'open-speech-account': '2', 'open-speech-speak-draft': 'draft', 'open-speech-mic-device': 'dev1' };
    const { auth, prefs, app, on } = await setup({ seed, routes: { 'GET /api/auth/me': () => json(200, ME(MIA)), 'POST /api/auth/logout': () => null } });
    await auth.loadAccount();
    prefs.set({ talk: { textOnly: true }, askAi: { questions: ['q1', 'q2'] }, lastRoute: 'reader/abc' });
    let signedOut = 0;
    on('auth:signed-out', () => { signedOut += 1; });
    await auth.signOut();
    assert.equal(env.fetch.callsTo('POST /api/auth/logout').length, 1);
    assert.equal(signedOut, 1);
    assert.deepEqual(app.get().account, { checked: true, user: null, mustChange: false });
    const data = env.localStorage.__data;
    assert.equal(data['open-speech-speak-draft'], undefined);
    assert.equal(data['open-speech-account'], undefined);
    assert.equal(data['open-speech-mic-device'], 'dev1', 'the device keeps its microphone');
    assert.equal(prefs.get().talk.textOnly, false);
    assert.deepEqual(prefs.get().askAi.questions, []);
    assert.equal(prefs.get().lastRoute, '');
  });

  it('a 401 signs the browser out; a 403 password_change_required marks the change', async () => {
    let answer = json(403, { error: { message: 'Change your password before anything else.', code: 'password_change_required' } });
    const { api, auth, app } = await setup({ routes: { 'GET /api/auth/me': () => json(200, ME(MIA)), 'GET /api/history': () => answer } });
    await auth.loadAccount();
    const forced = await api.get('/api/history').catch((e) => e);
    assert.equal(forced.code, 'password_change_required');
    assert.equal(app.get().account.mustChange, true);
    answer = json(401, LOGIN_REQUIRED);
    const error = await api.get('/api/history').catch((e) => e);
    assert.equal(error.message, 'Sign in to continue.');
    assert.equal(error.kind, 'auth');
    assert.equal(app.get().account.user, null);
    assert.equal(app.get().connection.state, 'unauthorized');
    assert.equal(app.get().connection.signIn, true);
    const explained = api.explain(error);
    assert.equal(explained.cause, 'Signed out');
    assert.equal(explained.action, 'open-settings');
  });

  it('a lockout after failed sign-ins says so', async () => {
    const { api } = await setup({ routes: { 'POST /api/auth/login': () => json(429, { error: { message: 'Too many failed sign-ins or keys from this address. Try again later.', code: 'auth_locked' } }, { 'Retry-After': '42' }) } });
    const error = await api.post('/api/auth/login', { username: 'a', password: 'b' }, { anonymous: true }).catch((e) => e);
    assert.equal(error.kind, 'locked');
    assert.equal(error.message, 'After too many failed sign-ins from this address, the server refuses it for 42 s. Try again then.');
  });

  it('WebSocket refusals point to signing in; sockets carry the cookie, never a ticket', async () => {
    const { api, auth } = await setup({ routes: { 'GET /api/auth/me': () => json(200, ME(MIA)) } });
    await auth.loadAccount();
    assert.equal(api.explainClose(4001, 'Sign in to continue').message, 'Sign in to continue.');
    assert.equal(api.explainClose(4003, 'Change your password first').message, 'Change your password first.');
    assert.equal(api.closeAction(4001), '');
    const socket = await api.openSocket('/v1/audio/speech/stream');
    assert.ok(!String(socket.url).includes('ticket='), 'the cookie goes with the handshake: no ticket');
  });
});
