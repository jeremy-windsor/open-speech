/**
 * Settings › Users (admins): every account (GET /api/auth/users) with its role and state,
 * and Add a user. Each row has Make admin or Make member, Disable or Enable, New password (they must change it at
 * their next sign-in), Tokens (their API tokens, each with Revoke), Reset two-step (for another account that has
 * two-step sign-in: it is turned off and they are signed out everywhere) and Delete; your own row has no Delete. The server keeps at least one enabled admin and says
 * so when a change would leave none. Every change asks for the password again when it was last entered over 15
 * minutes ago (account.js withPassword).
 * @module views/settings/users
 */
import { html, render, setBusy } from '../../core/dom.js';
import { app } from '../../core/store.js';
import { get, post, patch, del } from '../../core/api.js';
import { confirm, prompt } from '../../core/dialogs.js';
import { failureText, tokenMeta, withPassword } from './account.js';
import { MIN_PASSWORD, MAX_PASSWORD } from '../../shell/signin.js';

/** PURE: the line under a user's name: "Admin · must choose a new password · disabled". */
export function userMeta(user) {
  const parts = [user.role === 'admin' ? 'Admin' : 'Member'];
  if (user.two_step) parts.push('two-step sign-in');
  if (user.must_change_password) parts.push('must choose a new password');
  if (user.disabled) parts.push('disabled');
  return parts.join(' · ');
}

/** PURE: why a first password can't be used, or null. */
export function passwordProblem(value) {
  const text = String(value || '');
  if (text.length < MIN_PASSWORD) return `The password needs at least ${MIN_PASSWORD} characters.`;
  if (text.length > MAX_PASSWORD) return `The password can have at most ${MAX_PASSWORD} characters.`;
  return null;
}

/**
 * Bind the Users section.
 * @param {HTMLElement} root the view section
 * @returns {{sync: () => void, show: () => void, destroy: () => void}}
 */
export function bindUsers(root) {
  const $ = (id) => root.querySelector(`#${id}`);
  const section = $('se-users');
  const els = {
    toc: $('se-toc-users'), list: $('se-users-list'), form: $('se-user-form'), name: $('se-user-name'),
    password: $('se-user-password'), role: $('se-user-role'), error: $('se-user-error'), add: $('se-user-add'),
    status: $('se-users-status'),
  };
  const offs = [];
  let users = [];
  let visible = false;
  const tokens = new Map();   // user id -> that user's API tokens, while its Tokens list is open
  let loadSeq = 0;
  const listen = (el, type, fn) => {
    if (!el) return;
    el.addEventListener(type, fn);
    offs.push(() => el.removeEventListener(type, fn));
  };
  const say = (text) => { if (els.status.textContent !== text) els.status.textContent = text; };
  const isAdmin = () => {
    const { account } = app.get();
    return !!account.user && account.user.role === 'admin' && !account.mustChange;
  };
  const showError = (message, field) => {
    els.error.textContent = message;
    els.error.hidden = !message;
    els.name.removeAttribute('aria-invalid');
    els.password.removeAttribute('aria-invalid');
    if (message && field) {
      field.setAttribute('aria-invalid', 'true');
      field.focus();
    }
  };

  function sync() {
    const on = isAdmin();
    section.hidden = !on;
    if (els.toc) els.toc.hidden = !on;
  }

  function tokenList(u) {
    const list = tokens.get(u.id) || [];
    if (!list.length) return html`<p class="se-acct__meta se-acct__sub">No API tokens.</p>`;
    return html`<ul class="se-acct__list se-acct__sub" aria-label="${`API tokens of ${u.username}`}">${list.map((t) => html`<li class="se-acct__row"><div class="se-acct__main"><span class="se-acct__name">${t.name}</span><span class="se-acct__meta">${tokenMeta(t)}</span></div><div class="se-acct__actions"><button type="button" class="btn btn--sm btn--danger-ghost" data-user-action="revoke-token" data-user-id="${String(u.id)}" data-token-id="${String(t.id)}" aria-label="${`Revoke ${t.name} of ${u.username}`}"><span class="btn__label">Revoke</span></button></div></li>`)}</ul>`;
  }

  async function loadTokens(user) {
    const data = await get(`/api/auth/users/${encodeURIComponent(String(user.id))}/tokens`);
    tokens.set(user.id, Array.isArray(data && data.tokens) ? data.tokens : []);
  }

  function paint() {
    const me = app.get().account.user;
    render(els.list, html`${users.map((u) => {
      const own = !!me && me.id === u.id;
      const button = (action, label, aria, extra = '') => html`<button type="button" class="btn btn--sm ${extra || 'btn--ghost'}" data-user-action="${action}" data-user-id="${String(u.id)}" aria-label="${`${aria} ${u.username}`}"><span class="btn__label">${label}</span></button>`;
      return html`<li class="se-acct__row"><div class="se-acct__main"><span class="se-acct__name">${own ? `${u.username} (you)` : u.username}</span><span class="se-acct__meta">${userMeta(u)}</span></div><div class="se-acct__actions">${u.role === 'admin' ? button('member', 'Make member', 'Make member:') : button('admin', 'Make admin', 'Make admin:')}${own ? '' : (u.disabled ? button('enable', 'Enable', 'Enable') : button('disable', 'Disable', 'Disable'))}${button('password', 'New password', 'New password for')}${button('tokens', tokens.has(u.id) ? 'Hide tokens' : 'Tokens', 'API tokens of')}${!own && u.two_step ? button('two-step', 'Reset two-step', 'Reset two-step sign-in of') : ''}${own ? '' : button('delete', 'Delete', 'Delete', 'btn--danger-ghost')}</div>${tokens.has(u.id) ? tokenList(u) : ''}</li>`;
    })}`);
  }

  async function load() {
    const seq = (loadSeq += 1);
    try {
      const data = await get('/api/auth/users');
      if (seq !== loadSeq) return;
      users = Array.isArray(data && data.users) ? data.users : [];
      paint();
    } catch (error) {
      if (seq === loadSeq && error.kind !== 'aborted') say(`Couldn't load the users: ${failureText(error)}`);
    }
  }

  async function act(action, user, button) {
    const path = `/api/auth/users/${encodeURIComponent(String(user.id))}`;
    if (action === 'tokens') {
      if (tokens.has(user.id)) tokens.delete(user.id);
      else await loadTokens(user);
      return '';
    }
    if (action === 'revoke-token') {
      if (!(await confirm({ title: 'Revoke this token?', message: 'Anything that uses it stops working at once.', confirmLabel: 'Revoke', danger: true }))) return '';
      // del answers null for a 204, which withPassword also gives for a cancelled prompt.
      if (await withPassword(() => del(`/api/auth/tokens/${encodeURIComponent(button.getAttribute('data-token-id'))}`).then(() => true)) === null) return '';
      await loadTokens(user);
      return `Revoked a token of ${user.username}.`;
    }
    if (action === 'admin' || action === 'member') {
      if (await withPassword(() => patch(path, { role: action })) === null) return '';
      return action === 'admin' ? `${user.username} is now an admin.` : `${user.username} is now a member.`;
    }
    if (action === 'disable' || action === 'enable') {
      const disabling = action === 'disable';
      if (disabling && !(await confirm({ title: `Disable ${user.username}?`, message: 'They are signed out everywhere and can\'t sign in until you enable them again.', confirmLabel: 'Disable', danger: true }))) return '';
      if (await withPassword(() => patch(path, { disabled: disabling })) === null) return '';
      return disabling ? `${user.username} is disabled and signed out.` : `${user.username} can sign in again.`;
    }
    if (action === 'password') {
      const password = await prompt({
        title: `New password for ${user.username}`, label: 'Password', secret: true, confirmLabel: 'Set password',
        maxLength: MAX_PASSWORD, validate: passwordProblem,
        hint: 'They are signed out everywhere, their API tokens stop working, and they choose their own password when they next sign in.',
      });
      if (password === null) return '';
      if (await withPassword(() => patch(path, { password })) === null) return '';
      return `${user.username} has a new password and must choose their own at the next sign-in.`;
    }
    if (action === 'two-step') {
      if (!(await confirm({ title: `Reset two-step sign-in for ${user.username}?`, message: 'Their authenticator app, passkeys and recovery codes stop working, and they are signed out everywhere. Their password signs them in until they set it up again; their API tokens keep working.', confirmLabel: 'Reset', danger: true }))) return '';
      if (await withPassword(() => del(`${path}/two-step`).then(() => true)) === null) return '';
      return `${user.username} signs in with the password alone now and is signed out everywhere.`;
    }
    if (action === 'delete') {
      if (!(await confirm({ title: `Delete ${user.username}?`, message: 'The account and everything it saved go for good: recordings, voices, presets, history, conversations, mixes, Reader documents and AI assistants. To keep them, disable the account instead.', confirmLabel: 'Delete account and data', danger: true }))) return '';
      if (await withPassword(() => del(path).then(() => true)) === null) return '';
      return `${user.username} and everything they saved are deleted.`;
    }
    return '';
  }

  listen(els.list, 'click', async (event) => {
    const start = event.target && event.target.nodeType === 3 ? event.target.parentElement : event.target;
    const button = start && start.closest ? start.closest('[data-user-action]') : null;
    if (!button || button.getAttribute('aria-busy') === 'true') return;
    const user = users.find((u) => String(u.id) === button.getAttribute('data-user-id'));
    if (!user) return;
    setBusy(button, true);
    try {
      const done = await act(button.getAttribute('data-user-action'), user, button);
      if (done) say(done);
    } catch (error) {
      say(failureText(error));
    } finally {
      setBusy(button, false);
    }
    load();
  });

  listen(els.form, 'submit', async (event) => {
    event.preventDefault();
    if (els.add.getAttribute('aria-busy') === 'true') return;
    const username = String(els.name.value || '').trim();
    if (!username) return showError('Enter a user name.', els.name);
    const problem = passwordProblem(els.password.value);
    if (problem) return showError(problem, els.password);
    showError('');
    setBusy(els.add, true, { label: 'Adding…' });
    try {
      const made = await withPassword(() => post('/api/auth/users', { username, password: els.password.value, role: els.role.value === 'admin' ? 'admin' : 'member' }));
      if (made) {
        els.name.value = '';
        els.password.value = '';
        els.role.value = 'member';
        say(`Added ${made.username}. They choose their own password when they first sign in.`);
        load();
      }
    } catch (error) {
      const field = error && error.body && error.body.error && error.body.error.param === 'password' ? els.password : els.name;
      showError(failureText(error, "Couldn't add the user."), field);
    } finally {
      setBusy(els.add, false);
    }
    return undefined;
  });

  offs.push(app.select((s) => s.account, () => {
    sync();
    if (visible && isAdmin()) load();
  }));
  sync();

  return {
    sync,
    show() {
      visible = true;
      sync();
      if (isAdmin()) load();
    },
    hide() {
      visible = false;
      els.password.value = '';
    },
    destroy() {
      for (const off of offs.splice(0)) off();
    },
  };
}
