/**
 * Who this browser is signed in as. The server's session cookie (HttpOnly, never seen here) signs the browser in;
 * app.account holds the signed-in account once GET /api/auth/me has answered (`checked`). Signing out clears what
 * this browser kept for the person (core/prefs.js forgetPersonal and the Speak, Reader and favorites keys). A key
 * an older version kept in this browser is removed at start.
 * @module core/auth
 */
import { KEYS, read, write, remove } from './storage.js';
import { app, emit } from './store.js';
import { get, post } from './api.js';
import * as prefs from './prefs.js';

/** What the browser keeps for the person who uses it, cleared at sign-out (besides prefs.forgetPersonal). */
const PERSONAL_KEYS = Object.freeze([KEYS.speakDraft, KEYS.speak, KEYS.favorites, KEYS.readerVoice, KEYS.readerSpeed]);

let account = { checked: false, user: null, mustChange: false };

function publish() {
  app.set({ account: { ...account } });
}

function setAccount(me) {
  const user = me && me.user && typeof me.user === 'object'
    ? { id: me.user.id, username: String(me.user.username || ''), role: me.user.role === 'admin' ? 'admin' : 'member' }
    : null;
  const next = { checked: true, user, mustChange: !!(user && me.must_change_password) };
  if (JSON.stringify(next) === JSON.stringify(account)) return;
  account = next;
  publish();
}

/** Remove a key an older version kept, and publish the account as not checked yet. */
export function init() {
  remove(KEYS.apiKey);
  publish();
}

/** @returns {{checked: boolean, user: null|{id: number, username: string, role: 'admin'|'member'},
 *   mustChange: boolean}} */
export function getAccount() { return { ...account }; }

/** @returns {string} the signed-in account's id, '' when nobody is: an answer for another account says nothing */
export function accountKey() { return account.user ? String(account.user.id) : ''; }

/** @returns {string} what to tell the listener when the server wants a sign-in */
export function refusalMessage() { return 'Sign in to continue.'; }

/**
 * Ask the server who this browser is (GET /api/auth/me).
 * @returns {Promise<object>} getAccount()
 */
export async function loadAccount() {
  try {
    setAccount(await get('/api/auth/me', { anonymous: true }));
  } catch {
    // Unreachable for now: the first refused request shows the sign-in screen anyway.
  }
  return getAccount();
}

/** A request answered 401: the session ended (signed out elsewhere, expired, or a reset password). */
export function markSignedOut() {
  if (!account.checked || account.user) setAccount({ user: null });
}

/** A request answered 403 password_change_required. */
export function markMustChange() {
  if (account.user && !account.mustChange) {
    account = { ...account, mustChange: true };
    publish();
  }
}

/** Forget what this browser kept for the person: their preferences, drafts, favorites and reading voice. */
export function clearPersonalData() {
  for (const name of PERSONAL_KEYS) remove(name);
  prefs.forgetPersonal();
}

function signedIn(me) {
  const last = read(KEYS.account, '');
  const id = me && me.user ? String(me.user.id) : '';
  const switched = !!last && last !== id;
  if (switched) clearPersonalData();
  if (id) write(KEYS.account, id);
  setAccount(me);
  emit('auth:changed', { signedIn: true });
  const notices = me && Array.isArray(me.notices) ? me.notices.filter((n) => typeof n === 'string' && n) : [];
  return { account: getAccount(), switched, notices };
}

/**
 * Sign in. A browser that another account used last forgets that account's data first. An account with two-step
 * sign-in answers with `secondStep` instead: nobody is signed in until signInSecondStep() (within 5 minutes).
 * @param {string} username
 * @param {string} password
 * @returns {Promise<{account: object, switched: boolean, notices?: string[], secondStep?: {methods: string[],
 *   passkeyNote: string}}>} switched: another account used this browser before; notices: what the server tells the
 *   account once (wrong two-step codes were entered for it); methods: 'totp', 'passkey', 'recovery'
 * @throws {ApiError} 401 invalid_credentials, 429 login_delayed or auth_locked, 403 https_required, 503 auth_busy
 */
export async function signIn(username, password) {
  const me = await post('/api/auth/login', { username: String(username || '').trim(), password: String(password || '') }, { anonymous: true });
  if (me && me.second_step_required) {
    const methods = Array.isArray(me.methods) ? me.methods.filter((m) => typeof m === 'string') : [];
    return { account: getAccount(), switched: false, secondStep: { methods, passkeyNote: String(me.passkey_note || '') } };
  }
  return signedIn(me);
}

/**
 * The second step of a sign-in: {code}, {recovery_code} or {passkey} (a credential as JSON).
 * @returns {Promise<{account: object, switched: boolean, notices: string[], recoveryCodesLeft: number|null}>}
 * @throws {ApiError} 401 wrong_code, code_used, wrong_passkey, passkey_expired or second_step_expired (sign in
 *   again), 429 login_delayed or auth_locked
 */
export async function signInSecondStep(proof) {
  const me = await post('/api/auth/second-step', proof, { anonymous: true });
  const left = me && typeof me.recovery_codes_left === 'number' ? me.recovery_codes_left : null;
  return { ...signedIn(me), recoveryCodesLeft: left };
}

/** The challenge for signing in with a passkey (navigator.credentials.get options), for the pending sign-in. */
export function signInPasskeyOptions() {
  return post('/api/auth/second-step/passkey-options', undefined, { anonymous: true });
}

/**
 * Change your own password (POST /api/auth/password). Your other sessions end; this one stays.
 * @param {string} current
 * @param {string} next
 * @returns {Promise<object>} getAccount()
 */
export async function changePassword(current, next) {
  const wasForced = account.mustChange;
  setAccount(await post('/api/auth/password', { current: String(current || ''), new: String(next || '') }));
  if (wasForced) emit('auth:changed', { signedIn: true });
  return getAccount();
}

/**
 * Enter the password again, for an action the server asks it for (403 reauth_required); with two-step sign-in also
 * a second step in `proof` ({code}, {recovery_code} or {passkey}), else 403 second_step_required.
 */
export async function reauthenticate(password, proof = {}) {
  await post('/api/auth/reauth', { ...proof, password: String(password || '') });
}

/**
 * Sign out (POST /api/auth/logout) and forget what this browser kept for the person. Emits 'auth:signed-out'
 * (the shell reloads the page, so nothing of theirs stays on screen).
 */
export async function signOut() {
  try {
    await post('/api/auth/logout');
  } catch {
    // The session ends here whatever the server answered: the data goes anyway.
  }
  clearPersonalData();
  remove(KEYS.account);
  setAccount({ user: null });
  emit('auth:signed-out', {});
}

/** Back to the module's initial state. */
export function __resetState() {
  account = { checked: false, user: null, mustChange: false };
}
