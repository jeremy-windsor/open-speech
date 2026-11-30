/**
 * The sign-in screen (#app-signin). It covers the app, which is inert meanwhile, while nobody is signed in
 * (app.account.user is null once checked) or while the account must change its password (mustChange: the server
 * refuses everything else with 403 password_change_required).
 * - Sign in: user name and password; a refusal shows in #app-signin-error (the server's words: a wrong name or
 *   password is one message, a wait after failures says how long).
 * - Two-step sign-in: after the right password, an account that has it shows #app-signin-second: the code from
 *   the authenticator app (one-time-code autofill), "Use a recovery code" (says how many are left once signed in),
 *   and "Use a passkey" where this page can use one (else a note says why: a passkey needs this server's host name
 *   with a trusted certificate). Start over, or a sign-in that timed out (5 minutes), goes back to the password.
 * - Change password: the password just typed fills Current; New and Repeat must match and have 12 to 128
 *   characters. Sign out ends the session instead. The password is never stored: it stays in memory only while the
 *   screen shows.
 * - After signing in the current view reloads its data (auth:changed); when another account used this browser
 *   last, the page reloads so nothing of theirs stays on screen. Signing out (here or in Settings) reloads it too.
 * - What the server tells the account once at a sign-in (wrong two-step codes were entered for it) shows as an
 *   alert toast that stays until dismissed, after the reload when the page reloads.
 * @module shell/signin
 */
import { setBusy } from '../core/dom.js';
import { app, on as onEvent } from '../core/store.js';
import * as auth from '../core/auth.js';
import * as passkeys from '../core/passkeys.js';
import { toast } from '../core/toast.js';
import { KEYS, read, write, remove } from '../core/storage.js';

export const MIN_PASSWORD = 12;
export const MAX_PASSWORD = 128;

/**
 * PURE: why a new password can't be sent, or '' when it can (the server checks it again, and also refuses
 * common passwords).
 * @param {string} next
 * @param {string} repeat
 * @param {string} [current]
 */
export function newPasswordProblem(next, repeat, current = '') {
  const value = String(next || '');
  if (value.length < MIN_PASSWORD) return `The new password needs at least ${MIN_PASSWORD} characters.`;
  if (value.length > MAX_PASSWORD) return `The new password can have at most ${MAX_PASSWORD} characters.`;
  if (value !== String(repeat || '')) return "The two new passwords don't match.";
  if (current && value === String(current)) return 'The new password must differ from the current one.';
  return '';
}

/**
 * PURE: what the second-step form offers for the methods the server listed.
 * @param {string[]} methods 'totp', 'passkey', 'recovery'
 * @param {{available: boolean, reason: string}} support passkeys.support()
 * @param {string} [note] the server's word on passkeys it doesn't offer here
 * @returns {{code: boolean, recovery: boolean, passkey: boolean, startWithRecovery: boolean, note: string}}
 */
export function secondStepOffer(methods, support, note = '') {
  const list = Array.isArray(methods) ? methods : [];
  const passkey = list.includes('passkey') && !!support.available;
  const code = list.includes('totp');
  const recovery = list.includes('recovery');
  let shown = String(note || '');
  if (list.includes('passkey') && !support.available) shown = support.reason;
  return { code, recovery, passkey, startWithRecovery: !code && !passkey && recovery, note: shown };
}

/** PURE: a typed authenticator code with its spaces and dashes taken out, or '' when it isn't 6 digits. */
export function sixDigits(value) {
  const typed = String(value || '').split('').filter((ch) => ch !== ' ' && ch !== '-').join('');
  return typed.length === 6 && [...typed].every((ch) => ch >= '0' && ch <= '9') ? typed : '';
}

/** PURE: whether the sign-in screen shows for app.account. */
export function needsSignIn(account) {
  return !!account && !!account.checked && (!account.user || !!account.mustChange);
}

/** Leave the page for a fresh one at the start: nothing of the last person stays on screen. */
export function reloadFresh() {
  try {
    history.replaceState(null, '', `${location.pathname}${location.search}`);
  } catch {
    // a page that can't change its URL reloads where it is
  }
  location.reload();
}

/** Show a sign-in's notices now, or after the page reloads (`later`). */
export function showNotices(notices, later = false) {
  const list = Array.isArray(notices) ? notices.filter((n) => typeof n === 'string' && n) : [];
  if (!list.length) return;
  if (later && write(KEYS.signinNotices, JSON.stringify(list))) return;
  for (const notice of list) toast(notice, { kind: 'error' });
}

/** The notices a sign-in kept for after its reload: shown once. */
function showKeptNotices() {
  const kept = read(KEYS.signinNotices, '');
  if (!kept) return;
  remove(KEYS.signinNotices);
  try {
    showNotices(JSON.parse(kept));
  } catch {
    // damaged: nothing to show
  }
}

let st = null;

/**
 * Start the sign-in screen.
 * @returns {{destroy: () => void}}
 */
export function initSignIn() {
  destroy();
  const el = document.getElementById('app-signin');
  st = { offs: [], shown: false, typed: '', second: null };
  if (!el) return { destroy };
  const $ = (id) => document.getElementById(id);
  const appEl = $('app');
  const form = $('app-signin-form');
  const user = $('app-signin-user');
  const password = $('app-signin-password');
  const error = $('app-signin-error');
  const submit = $('app-signin-submit');
  const change = $('app-signin-change');
  const current = $('app-signin-current');
  const next = $('app-signin-new');
  const repeat = $('app-signin-repeat');
  const changeError = $('app-signin-change-error');
  const changeSubmit = $('app-signin-change-submit');
  const signOut = $('app-signin-change-signout');
  const title = $('app-signin-title');
  const second = $('app-signin-second');
  const secondText = $('app-signin-second-text');
  const codeField = $('app-signin-code-field');
  const code = $('app-signin-code');
  const recoveryField = $('app-signin-recovery-field');
  const recovery = $('app-signin-recovery');
  const passkeyNote = $('app-signin-passkey-note');
  const secondError = $('app-signin-second-error');
  const secondSubmit = $('app-signin-second-submit');
  const usePasskey = $('app-signin-passkey');
  const useRecovery = $('app-signin-use-recovery');
  const back = $('app-signin-second-back');

  const listen = (target, type, fn) => {
    if (!target) return;
    target.addEventListener(type, fn);
    st.offs.push(() => target.removeEventListener(type, fn));
  };
  const showError = (slot, message, field) => {
    slot.textContent = message;
    slot.hidden = !message;
    for (const input of [user, password, current, next, repeat, code, recovery]) input.removeAttribute('aria-invalid');
    if (message && field) {
      field.setAttribute('aria-invalid', 'true');
      field.focus();
    }
  };

  function paintSecond() {
    const offer = st.second;
    const byRecovery = !!offer && offer.byRecovery;
    codeField.hidden = !offer || byRecovery || !offer.code;
    recoveryField.hidden = !offer || !byRecovery;
    usePasskey.hidden = !offer || !offer.passkey;
    useRecovery.hidden = !offer || byRecovery || !offer.recovery;
    passkeyNote.textContent = offer ? offer.note : '';
    passkeyNote.hidden = !offer || !offer.note;
    secondSubmit.hidden = !!offer && !byRecovery && !offer.code;
    let text = 'Enter the 6-digit code from your authenticator app.';
    if (byRecovery) text = 'Enter one of your recovery codes. Each works once.';
    else if (offer && !offer.code && offer.passkey) text = 'Use your passkey to finish signing in.';
    else if (offer && !offer.code && !offer.passkey) text = "This account's second step can't be used here. Ask an admin to reset two-step sign-in.";
    secondText.textContent = text;
  }

  function startSecond(step) {
    const offer = secondStepOffer(step.methods, passkeys.support(), step.passkeyNote);
    st.second = { ...offer, byRecovery: offer.startWithRecovery };
    form.hidden = true;
    second.hidden = false;
    title.textContent = 'Two-step sign-in';
    showError(secondError, '');
    paintSecond();
    const first = st.second.byRecovery ? recovery : (st.second.code ? code : usePasskey);
    first.focus();
  }

  function endSecond(message = '') {
    st.second = null;
    code.value = '';
    recovery.value = '';
    second.hidden = true;
    form.hidden = false;
    title.textContent = 'Sign in to Open Speech';
    showError(error, message, message ? password : null);
    if (!message) password.focus();
  }

  async function finishSecond(proof, button) {
    if (button.getAttribute('aria-busy') === 'true') return;
    showError(secondError, '');
    setBusy(button, true, { label: 'Checking…' });
    try {
      const { switched, recoveryCodesLeft, notices } = await auth.signInSecondStep(proof);
      st.second = null;
      code.value = '';
      recovery.value = '';
      password.value = '';
      if (recoveryCodesLeft !== null) {
        toast(`Signed in with a recovery code. ${recoveryCodesLeft} left: make new ones in Settings › Account.`, { kind: recoveryCodesLeft > 2 ? 'info' : 'warning' });
      }
      showNotices(notices, switched);
      if (switched) reloadFresh();
    } catch (failure) {
      if (failure && failure.code === 'second_step_expired') {
        st.typed = '';
        endSecond(failure.message || 'Your sign-in timed out. Enter your password again.');
      } else {
        const field = st.second && st.second.byRecovery ? recovery : (st.second && st.second.code ? code : null);
        showError(secondError, (failure && failure.message) || "Couldn't sign in.", field);
      }
    } finally {
      setBusy(button, false);
    }
  }

  function paint(account) {
    const show = needsSignIn(account);
    const changing = show && !!account.user;
    el.hidden = !show;
    if (appEl) appEl.toggleAttribute('inert', show);
    if (changing || !show) st.second = null;
    form.hidden = changing || !!st.second;
    change.hidden = !changing;
    second.hidden = !st.second;
    title.textContent = changing ? 'Choose a new password' : (st.second ? 'Two-step sign-in' : 'Sign in to Open Speech');
    if (changing && !current.value && st.typed) current.value = st.typed;
    if (!show) {
      st.typed = '';
      password.value = '';
      for (const input of [current, next, repeat, code, recovery]) input.value = '';
    }
    if (show && !st.shown) {
      const first = changing ? (current.value ? next : current) : (user.value ? password : user);
      first.focus();
    }
    st.shown = show;
  }

  listen(form, 'submit', async (event) => {
    event.preventDefault();
    if (submit.getAttribute('aria-busy') === 'true') return;
    const name = String(user.value || '').trim();
    if (!name) return showError(error, 'Enter your user name.', user);
    if (!password.value) return showError(error, 'Enter your password.', password);
    showError(error, '');
    setBusy(submit, true, { label: 'Signing in…' });
    // Kept until the screen closes: a forced change takes it as the current password.
    st.typed = password.value;
    try {
      const { switched, secondStep, notices } = await auth.signIn(name, st.typed);
      if (secondStep) {
        startSecond(secondStep);
        return undefined;
      }
      password.value = '';
      showNotices(notices, switched);
      if (switched) reloadFresh();
    } catch (failure) {
      st.typed = '';
      showError(error, (failure && failure.message) || "Couldn't sign in.", password);
    } finally {
      setBusy(submit, false);
    }
    return undefined;
  });

  listen(change, 'submit', async (event) => {
    event.preventDefault();
    if (changeSubmit.getAttribute('aria-busy') === 'true') return;
    if (!current.value) return showError(changeError, 'Enter your current password.', current);
    const problem = newPasswordProblem(next.value, repeat.value, current.value);
    if (problem) return showError(changeError, problem, problem.includes('match') ? repeat : next);
    showError(changeError, '');
    setBusy(changeSubmit, true, { label: 'Changing…' });
    try {
      await auth.changePassword(current.value, next.value);
    } catch (failure) {
      const field = failure && failure.code === 'wrong_password' ? current : next;
      showError(changeError, (failure && failure.message) || "Couldn't change the password.", field);
    } finally {
      setBusy(changeSubmit, false);
    }
    return undefined;
  });

  listen(second, 'submit', async (event) => {
    event.preventDefault();
    if (!st.second) return undefined;
    if (st.second.byRecovery) {
      const typed = String(recovery.value || '').trim();
      if (!typed) return showError(secondError, 'Enter a recovery code.', recovery);
      return finishSecond({ recovery_code: typed }, secondSubmit);
    }
    const typed = sixDigits(code.value);
    if (!typed) return showError(secondError, 'Enter the 6 digits from your authenticator app.', code);
    return finishSecond({ code: typed }, secondSubmit);
  });

  listen(useRecovery, 'click', () => {
    if (!st.second) return;
    st.second = { ...st.second, byRecovery: true };
    showError(secondError, '');
    paintSecond();
    recovery.focus();
  });

  listen(usePasskey, 'click', async () => {
    if (!st.second || usePasskey.getAttribute('aria-busy') === 'true') return undefined;
    showError(secondError, '');
    let credential;
    setBusy(usePasskey, true, { label: 'Waiting for the passkey…' });
    try {
      credential = await passkeys.get(await auth.signInPasskeyOptions());
    } catch (failure) {
      setBusy(usePasskey, false);
      if (failure && failure.code === 'second_step_expired') return endSecond(failure.message);
      const message = failure && failure.kind ? failure.message : passkeys.failureText(failure);
      return showError(secondError, message || "Couldn't use the passkey.");
    }
    setBusy(usePasskey, false);
    return finishSecond({ passkey: credential }, usePasskey);
  });

  listen(back, 'click', () => {
    st.typed = '';
    password.value = '';
    endSecond();
  });

  listen(signOut, 'click', () => { auth.signOut().catch(() => {}); });

  st.offs.push(app.select((s) => s.account, paint, { immediate: true }));
  st.offs.push(onEvent('auth:signed-out', () => reloadFresh()));
  showKeptNotices();
  return { destroy };
}

/** Stop the sign-in screen. */
export function destroy() {
  if (!st) return;
  for (const off of st.offs.splice(0)) off();
  st = null;
}

/** Back to the module's initial state. */
export function __resetState() {
  destroy();
}
