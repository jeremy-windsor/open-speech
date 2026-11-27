/**
 * Settings › Account: who is signed in, Change password, two-step sign-in (twostep.js), API tokens, the signed-in
 * devices with Sign out for each other one and Sign out everywhere else, and Sign out.
 * - Change password: Current, New and Repeat (12 to 128 characters, matching). The server ends the other sessions
 *   and keeps this one; the device list reloads.
 * - API tokens: GET /api/auth/tokens (the name, the first characters, created, last used, expiry) with Revoke;
 *   Create token asks for a name and an expiry and shows the new token once, with Copy.
 * - Signed-in devices: GET /api/auth/sessions, most recently used first, "This device" for this one; under them the
 *   known browsers (its `devices`: those that signed in before, whose sign-ins skip the wait guesses from many
 *   addresses cause), each with Forget. Sign out everywhere else also forgets the other known browsers.
 * - Sign out: auth.signOut() clears what this browser kept for the person and the shell reloads the page.
 * - withPassword(): a change the server answers 403 reauth_required (the password was last entered over 15
 *   minutes ago) asks for the password once, and with two-step sign-in a second step (proof.js), and runs again.
 * @module views/settings/account
 */
import { html, render, setBusy } from '../../core/dom.js';
import { app } from '../../core/store.js';
import * as auth from '../../core/auth.js';
import { get, del, post } from '../../core/api.js';
import { confirm, prompt } from '../../core/dialogs.js';
import { absoluteTime, plural } from '../../core/format.js';
import { copyText } from '../../core/clipboard.js';
import { toast } from '../../core/toast.js';
import { newPasswordProblem } from '../../shell/signin.js';
import { askSecondStep, methodsOf } from './proof.js';

/** PURE: a short name for the device a session's User-Agent describes: "Firefox on Windows". */
export function deviceName(userAgent) {
  const ua = String(userAgent || '');
  const browser = /Edg\//.test(ua) ? 'Edge' : /Firefox\//.test(ua) ? 'Firefox' : /Chrome\//.test(ua) ? 'Chrome'
    : /Safari\//.test(ua) ? 'Safari' : '';
  const system = /iPhone/.test(ua) ? 'iPhone' : /iPad/.test(ua) ? 'iPad' : /Android/.test(ua) ? 'Android'
    : /Windows/.test(ua) ? 'Windows' : /Mac OS X|Macintosh/.test(ua) ? 'Mac' : /Linux/.test(ua) ? 'Linux' : '';
  if (browser && system) return `${browser} on ${system}`;
  return browser || system || ua.slice(0, 40) || 'Unknown device';
}

/** PURE: the line under a session's name: "This device · 192.168.1.20 · last used 20 Nov 2026, 14:05". */
export function sessionMeta(session) {
  const parts = [];
  if (session.current) parts.push('This device');
  if (session.ip) parts.push(String(session.ip));
  if (session.last_seen_at) parts.push(`last used ${absoluteTime(session.last_seen_at)}`);
  return parts.join(' · ');
}

/** PURE: the line under a known browser's name: "This browser · first signed in … · last used …". */
export function knownDeviceMeta(device) {
  const parts = [];
  if (device.current) parts.push('This browser');
  if (device.created_at) parts.push(`first signed in ${absoluteTime(device.created_at)}`);
  if (device.last_used_at) parts.push(`last used ${absoluteTime(device.last_used_at)}`);
  return parts.join(' · ');
}

/** PURE: the line under a token's name: "os_Ab12cd34 · created … · last used … · expires …". */
export function tokenMeta(token) {
  const parts = [String(token.prefix || '')];
  if (token.created_at) parts.push(`created ${absoluteTime(token.created_at)}`);
  parts.push(token.last_used_at ? `last used ${absoluteTime(token.last_used_at)}` : 'never used');
  parts.push(token.expires_at ? `expires ${absoluteTime(token.expires_at)}` : 'no expiry');
  return parts.join(' · ');
}

/** PURE: the words of a refused request: a field's own message when the server named one. */
export function failureText(error, fallback = 'Something went wrong.') {
  const field = error && Array.isArray(error.fields) && error.fields[0];
  return (field && field.message) || (error && error.message) || fallback;
}

/**
 * Run a change; when the server wants the password again (403 reauth_required), ask for it, send it and run the
 * change once more.
 * @param {() => Promise<*>} run
 * @returns {Promise<*>} run's result, or null when the listener cancelled
 */
export async function withPassword(run) {
  try {
    return await run();
  } catch (error) {
    if (!error || error.code !== 'reauth_required') throw error;
  }
  const password = await prompt({
    title: 'Enter your password', label: 'Password', secret: true, confirmLabel: 'Continue', maxLength: 128,
    hint: 'Changes to accounts ask for it again 15 minutes after you last entered it.',
  });
  if (password === null) return null;
  try {
    await auth.reauthenticate(password);
  } catch (error) {
    if (!error || error.code !== 'second_step_required') throw error;
    const proof = await askSecondStep(methodsOf(error));
    if (!proof) return null;
    await auth.reauthenticate(password, proof);
  }
  return run();
}

/**
 * Bind the Account section.
 * @param {HTMLElement} root the view section
 * @returns {{sync: () => void, show: () => void, destroy: () => void}}
 */
export function bindAccount(root) {
  const $ = (id) => root.querySelector(`#${id}`);
  const section = $('se-account');
  const els = {
    tocAccount: $('se-toc-account'),
    name: $('se-account-name'), role: $('se-account-role'), form: $('se-password-form'),
    current: $('se-password-current'), next: $('se-password-new'), repeat: $('se-password-repeat'),
    error: $('se-password-error'), save: $('se-password-save'), list: $('se-sessions-list'),
    others: $('se-sessions-others'), signOut: $('se-signout'), status: $('se-account-status'),
    devices: $('se-devices'), deviceList: $('se-devices-list'),
    tokenForm: $('se-token-form'), tokenName: $('se-token-name'), tokenExpiry: $('se-token-expiry'),
    tokenError: $('se-token-error'), tokenCreate: $('se-token-create'), tokenList: $('se-tokens-list'),
    tokenNew: $('se-token-new'), tokenValue: $('se-token-value'), tokenCopy: $('se-token-copy'),
    tokenDone: $('se-token-done'),
  };
  let tokenSeq = 0;
  const offs = [];
  let visible = false;
  let loadSeq = 0;
  const listen = (el, type, fn) => {
    if (!el) return;
    el.addEventListener(type, fn);
    offs.push(() => el.removeEventListener(type, fn));
  };
  const say = (text) => { if (els.status.textContent !== text) els.status.textContent = text; };
  const showError = (message, field) => {
    els.error.textContent = message;
    els.error.hidden = !message;
    for (const input of [els.current, els.next, els.repeat]) input.removeAttribute('aria-invalid');
    if (message && field) {
      field.setAttribute('aria-invalid', 'true');
      field.focus();
    }
  };
  const signedIn = () => {
    const { account } = app.get();
    return !!account.user;
  };

  function sync() {
    const { account } = app.get();
    const on = signedIn();
    section.hidden = !on;
    if (els.tocAccount) els.tocAccount.hidden = !on;
    if (!on) return;
    els.name.textContent = account.user.username;
    els.role.textContent = account.user.role === 'admin' ? 'Admin' : 'Member';
  }

  function paintSessions(sessions) {
    render(els.list, html`${sessions.map((s) => {
      const name = deviceName(s.user_agent);
      return html`<li class="se-acct__row"><div class="se-acct__main"><span class="se-acct__name">${name}</span><span class="se-acct__meta">${sessionMeta(s)}</span></div>${s.current ? '' : html`<div class="se-acct__actions"><button type="button" class="btn btn--sm btn--ghost" data-session="${s.id}" aria-label="${`Sign out ${name}`}"><span class="btn__label">Sign out</span></button></div>`}</li>`;
    })}`);
    els.others.hidden = !sessions.some((s) => !s.current);
  }

  function paintDevices(devices) {
    els.devices.hidden = !devices.length;
    render(els.deviceList, html`${devices.map((d) => {
      const name = deviceName(d.user_agent);
      return html`<li class="se-acct__row"><div class="se-acct__main"><span class="se-acct__name">${name}</span><span class="se-acct__meta">${knownDeviceMeta(d)}</span></div><div class="se-acct__actions"><button type="button" class="btn btn--sm btn--ghost" data-device="${String(d.id)}" aria-label="${`Forget ${name}`}"><span class="btn__label">Forget</span></button></div></li>`;
    })}`);
  }

  function paintTokens(tokens) {
    render(els.tokenList, html`${tokens.map((t) => html`<li class="se-acct__row"><div class="se-acct__main"><span class="se-acct__name">${t.name}</span><span class="se-acct__meta">${tokenMeta(t)}</span></div><div class="se-acct__actions"><button type="button" class="btn btn--sm btn--danger-ghost" data-token="${String(t.id)}" aria-label="${`Revoke ${t.name}`}"><span class="btn__label">Revoke</span></button></div></li>`)}`);
  }

  async function loadTokens() {
    const seq = (tokenSeq += 1);
    try {
      const data = await get('/api/auth/tokens');
      if (seq === tokenSeq) paintTokens(Array.isArray(data && data.tokens) ? data.tokens : []);
    } catch (error) {
      if (seq === tokenSeq && error.kind !== 'aborted') say(`Couldn't load the API tokens: ${failureText(error)}`);
    }
  }

  function hideNewToken() {
    els.tokenValue.value = '';
    els.tokenNew.hidden = true;
  }

  async function loadSessions() {
    const seq = (loadSeq += 1);
    try {
      const data = await get('/api/auth/sessions');
      if (seq === loadSeq) {
        paintSessions(Array.isArray(data && data.sessions) ? data.sessions : []);
        paintDevices(Array.isArray(data && data.devices) ? data.devices : []);
      }
    } catch (error) {
      if (seq === loadSeq && error.kind !== 'aborted') say(`Couldn't load the signed-in devices: ${failureText(error)}`);
    }
  }

  listen(els.form, 'submit', async (event) => {
    event.preventDefault();
    if (els.save.getAttribute('aria-busy') === 'true') return;
    if (!els.current.value) return showError('Enter your current password.', els.current);
    const problem = newPasswordProblem(els.next.value, els.repeat.value, els.current.value);
    if (problem) return showError(problem, problem.includes('match') ? els.repeat : els.next);
    showError('');
    setBusy(els.save, true, { label: 'Changing…' });
    try {
      await auth.changePassword(els.current.value, els.next.value);
      for (const input of [els.current, els.next, els.repeat]) input.value = '';
      say('Password changed. Your other devices are signed out.');
      loadSessions();
    } catch (error) {
      showError(failureText(error, "Couldn't change the password."), error && error.code === 'wrong_password' ? els.current : els.next);
    } finally {
      setBusy(els.save, false);
    }
    return undefined;
  });

  listen(els.list, 'click', async (event) => {
    const start = event.target && event.target.nodeType === 3 ? event.target.parentElement : event.target;
    const button = start && start.closest ? start.closest('[data-session]') : null;
    if (!button) return;
    setBusy(button, true);
    try {
      await del(`/api/auth/sessions/${encodeURIComponent(button.getAttribute('data-session'))}`);
      say('That device is signed out.');
    } catch (error) {
      say(`Couldn't sign it out: ${failureText(error)}`);
    }
    loadSessions();
  });

  listen(els.deviceList, 'click', async (event) => {
    const start = event.target && event.target.nodeType === 3 ? event.target.parentElement : event.target;
    const button = start && start.closest ? start.closest('[data-device]') : null;
    if (!button) return;
    setBusy(button, true);
    try {
      await del(`/api/auth/devices/${encodeURIComponent(button.getAttribute('data-device'))}`);
      say('That browser is forgotten.');
    } catch (error) {
      say(`Couldn't forget it: ${failureText(error)}`);
    }
    loadSessions();
  });

  listen(els.tokenForm, 'submit', async (event) => {
    event.preventDefault();
    if (els.tokenCreate.getAttribute('aria-busy') === 'true') return;
    const name = String(els.tokenName.value || '').trim();
    els.tokenError.hidden = true;
    els.tokenName.removeAttribute('aria-invalid');
    if (!name) {
      els.tokenError.textContent = 'Give the token a name, such as the script or device that uses it.';
      els.tokenError.hidden = false;
      els.tokenName.setAttribute('aria-invalid', 'true');
      els.tokenName.focus();
      return;
    }
    const days = Number.parseInt(els.tokenExpiry.value, 10);
    setBusy(els.tokenCreate, true, { label: 'Creating…' });
    try {
      const made = await withPassword(() => post('/api/auth/tokens', { name, expires_days: Number.isFinite(days) ? days : null }));
      if (made && made.token) {
        els.tokenName.value = '';
        els.tokenValue.value = made.token;
        els.tokenNew.hidden = false;
        els.tokenValue.focus();
        if (typeof els.tokenValue.select === 'function') els.tokenValue.select();
        say(`Created the token ${made.name}. Copy it now: it isn't shown again.`);
        loadTokens();
      }
    } catch (error) {
      els.tokenError.textContent = failureText(error, "Couldn't create the token.");
      els.tokenError.hidden = false;
    } finally {
      setBusy(els.tokenCreate, false);
    }
  });

  listen(els.tokenCopy, 'click', async () => {
    if (await copyText(els.tokenValue.value)) toast('Token copied', { kind: 'success' });
    else toast("Couldn't copy: select the token and copy it yourself.", { kind: 'warning' });
  });

  listen(els.tokenDone, 'click', () => hideNewToken());

  listen(els.tokenList, 'click', async (event) => {
    const start = event.target && event.target.nodeType === 3 ? event.target.parentElement : event.target;
    const button = start && start.closest ? start.closest('[data-token]') : null;
    if (!button) return;
    const ok = await confirm({ title: 'Revoke this token?', message: 'Anything that uses it stops working at once.', confirmLabel: 'Revoke', danger: true });
    if (!ok) return;
    try {
      await del(`/api/auth/tokens/${encodeURIComponent(button.getAttribute('data-token'))}`);
      say('The token is revoked.');
    } catch (error) {
      say(`Couldn't revoke it: ${failureText(error)}`);
    }
    loadTokens();
  });

  listen(els.others, 'click', async () => {
    if (els.others.getAttribute('aria-busy') === 'true') return;
    setBusy(els.others, true);
    try {
      const data = await del('/api/auth/sessions');
      const ended = Number(data && data.ended) || 0;
      say(ended ? `Signed out ${plural(ended, 'other device')}.` : 'No other device was signed in.');
    } catch (error) {
      say(`Couldn't sign out the other devices: ${failureText(error)}`);
    } finally {
      setBusy(els.others, false);
    }
    loadSessions();
  });

  listen(els.signOut, 'click', async () => {
    const ok = await confirm({
      title: 'Sign out?', confirmLabel: 'Sign out',
      message: 'This browser forgets your drafts, favorites and choices too. The next person signs in with their own account.',
    });
    if (ok) auth.signOut().catch(() => {});
  });

  offs.push(app.select((s) => s.account, () => {
    sync();
    if (visible && signedIn()) {
      loadSessions();
      loadTokens();
    }
  }));
  sync();

  return {
    sync,
    show() {
      visible = true;
      sync();
      if (signedIn()) {
        loadSessions();
        loadTokens();
      }
    },
    hide() {
      visible = false;
      hideNewToken();
      for (const input of [els.current, els.next, els.repeat]) input.value = '';
      showError('');
    },
    destroy() {
      for (const off of offs.splice(0)) off();
    },
  };
}
