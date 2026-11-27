/**
 * Settings › Account › Two-step sign-in (GET /api/auth/two-step): off for every account until turned on.
 * - Set up an authenticator app: a QR code (an SVG the server makes) and the key as text, then one code from the
 *   app turns it on. The first second step shows 10 recovery codes once, with Copy and Download as text, and the
 *   other devices are signed out.
 * - Passkeys: the list (name, added, last used) with Rename and Delete, and Add a passkey. A passkey works only on
 *   this server's host name with a trusted certificate; elsewhere (an IP address, a certificate warning) a note says
 *   so and Add is hidden. The only second step can't be deleted: Turn off two-step sign-in removes it.
 * - Turning it on asks for the password; with it on, setting up the app, adding a passkey, New recovery codes and
 *   Turn off two-step sign-in ask for the password and a second step (proof.js withProof). Turning it on also says
 *   to review the API tokens: they keep working without a second step.
 * @module views/settings/twostep
 */
import { html, render, setBusy } from '../../core/dom.js';
import { app } from '../../core/store.js';
import { get, post, patch, del } from '../../core/api.js';
import { confirm, prompt } from '../../core/dialogs.js';
import { absoluteTime, plural } from '../../core/format.js';
import { copyText } from '../../core/clipboard.js';
import { downloadBlob } from '../../core/download.js';
import { toast } from '../../core/toast.js';
import * as passkeys from '../../core/passkeys.js';
import { failureText, withPassword } from './account.js';
import { withProof } from './proof.js';
import { sixDigits } from '../../shell/signin.js';

const PASSKEY_NAME_MAX = 60;

const TURNED_ON = 'Two-step sign-in is on and your other devices are signed out. Review your API tokens: they keep working without a second step.';

/** PURE: the sentence under the heading. */
export function stateText(status) {
  if (!status || !status.enabled) return 'Off: your password alone signs you in.';
  const hasApp = !!status.totp;
  const keys = Array.isArray(status.passkeys) && status.passkeys.length > 0;
  const how = hasApp && keys ? 'a code from your authenticator app or a passkey' : (hasApp ? 'a code from your authenticator app' : 'a passkey');
  const left = Number(status.recovery_codes_left) || 0;
  return `On: after your password, you sign in with ${how}. ${left ? `${plural(left, 'recovery code')} left.` : 'No recovery codes left: make new ones.'}`;
}

/** PURE: the line under a passkey's name: "added … · last used … · works on speech.example.com". */
export function passkeyMeta(key) {
  const parts = [];
  if (key.created_at) parts.push(`added ${absoluteTime(key.created_at)}`);
  parts.push(key.last_used_at ? `last used ${absoluteTime(key.last_used_at)}` : 'never used');
  if (!key.here && key.host) parts.push(`works on ${key.host}`);
  return parts.join(' · ');
}

/** PURE: the recovery codes as the text file Download saves. */
export function recoveryFile(codes, username = '') {
  const head = `Open Speech recovery codes${username ? ` for ${username}` : ''}. Each one works once.`;
  return [head, '', ...codes, ''].join('\n');
}

/** PURE: why a passkey name can't be used, or null. */
export function passkeyNameProblem(value) {
  const text = String(value || '').trim();
  if (!text) return 'Give the passkey a name, such as the key or device it is on.';
  if (text.length > PASSKEY_NAME_MAX) return `The name can have at most ${PASSKEY_NAME_MAX} characters.`;
  return null;
}

/**
 * Bind the Two-step sign-in group of Account.
 * @param {HTMLElement} root the view section
 * @returns {{show: () => void, hide: () => void, destroy: () => void}}
 */
export function bindTwoStep(root) {
  const $ = (id) => root.querySelector(`#${id}`);
  const els = {
    group: $('se-twostep'), state: $('se-twostep-state'), start: $('se-totp-start'), startRow: $('se-totp-off'),
    setup: $('se-totp-setup'), qr: $('se-totp-qr'), secret: $('se-totp-secret'), code: $('se-totp-code'),
    error: $('se-totp-error'), confirmBtn: $('se-totp-confirm'), cancel: $('se-totp-cancel'),
    codesBox: $('se-recovery-new'), codes: $('se-recovery-codes'), copy: $('se-recovery-copy'),
    download: $('se-recovery-download'), done: $('se-recovery-done'), note: $('se-passkeys-note'),
    list: $('se-passkeys-list'), add: $('se-passkey-add'), onRow: $('se-twostep-on'),
    regenerate: $('se-recovery-regenerate'), off: $('se-twostep-turn-off'), status: $('se-account-status'),
  };
  const offs = [];
  let status = null;
  let shownCodes = [];
  let qrUrl = '';
  let visible = false;
  let loadSeq = 0;
  const defaultNote = els.note ? els.note.textContent : '';
  const listen = (el, type, fn) => {
    if (!el) return;
    el.addEventListener(type, fn);
    offs.push(() => el.removeEventListener(type, fn));
  };
  const say = (text) => { if (els.status && els.status.textContent !== text) els.status.textContent = text; };
  const signedIn = () => !!app.get().account.user;

  function paint() {
    const s = status || {};
    els.state.textContent = stateText(s);
    els.startRow.hidden = !!s.totp || !els.setup.hidden;
    els.onRow.hidden = !s.enabled;
    const support = passkeys.support();
    const available = s.passkeys_available !== false && support.available;
    els.note.textContent = available ? defaultNote : (s.passkeys_note || support.reason);
    els.add.hidden = !available;
    const keys = Array.isArray(s.passkeys) ? s.passkeys : [];
    render(els.list, html`${keys.map((k) => html`<li class="se-acct__row"><div class="se-acct__main"><span class="se-acct__name">${k.name}</span><span class="se-acct__meta">${passkeyMeta(k)}</span></div><div class="se-acct__actions"><button type="button" class="btn btn--sm btn--ghost" data-passkey-action="rename" data-passkey-id="${String(k.id)}" aria-label="${`Rename ${k.name}`}"><span class="btn__label">Rename</span></button><button type="button" class="btn btn--sm btn--danger-ghost" data-passkey-action="delete" data-passkey-id="${String(k.id)}" aria-label="${`Delete ${k.name}`}"><span class="btn__label">Delete</span></button></div></li>`)}`);
  }

  async function load() {
    const seq = (loadSeq += 1);
    try {
      const data = await get('/api/auth/two-step');
      if (seq !== loadSeq) return;
      status = data;
      paint();
    } catch (error) {
      if (seq === loadSeq && error.kind !== 'aborted') say(`Couldn't load two-step sign-in: ${failureText(error)}`);
    }
  }

  function apply(data) {
    if (!data) return;
    status = data;
    paint();
    if (Array.isArray(data.recovery_codes) && data.recovery_codes.length) showCodes(data.recovery_codes);
  }

  function showCodes(codes) {
    shownCodes = codes.slice();
    render(els.codes, html`${shownCodes.map((c) => html`<li>${c}</li>`)}`);
    els.codesBox.hidden = false;
    els.copy.focus();
  }

  function hideCodes() {
    shownCodes = [];
    render(els.codes, html``);
    els.codesBox.hidden = true;
  }

  function closeSetup() {
    if (qrUrl) URL.revokeObjectURL(qrUrl);
    qrUrl = '';
    els.qr.removeAttribute('src');
    els.secret.textContent = '';
    els.code.value = '';
    els.error.hidden = true;
    els.setup.hidden = true;
    paint();
  }

  function showSetupError(message) {
    els.error.textContent = message;
    els.error.hidden = !message;
    if (message) {
      els.code.setAttribute('aria-invalid', 'true');
      els.code.focus();
    } else {
      els.code.removeAttribute('aria-invalid');
    }
  }

  listen(els.start, 'click', async () => {
    if (els.start.getAttribute('aria-busy') === 'true') return;
    setBusy(els.start, true);
    try {
      const made = await withProof((proof) => post('/api/auth/two-step/totp', proof), { title: 'Set up an authenticator app' });
      if (!made) return;
      if (qrUrl) URL.revokeObjectURL(qrUrl);
      els.qr.src = URL.createObjectURL(new Blob([String(made.qr_svg || '')], { type: 'image/svg+xml' }));
      qrUrl = els.qr.src;
      els.secret.textContent = String(made.secret || '');
      els.setup.hidden = false;
      showSetupError('');
      paint();
      els.code.focus();
    } catch (error) {
      say(failureText(error, "Couldn't start setting up the app."));
    } finally {
      setBusy(els.start, false);
    }
  });

  listen(els.setup, 'submit', async (event) => {
    event.preventDefault();
    if (els.confirmBtn.getAttribute('aria-busy') === 'true') return;
    const code = sixDigits(els.code.value);
    if (!code) return showSetupError('Enter the 6 digits the app shows.');
    showSetupError('');
    setBusy(els.confirmBtn, true, { label: 'Turning on…' });
    try {
      const data = await withPassword(() => post('/api/auth/two-step/totp/confirm', { code }));
      if (data) {
        closeSetup();
        apply(data);
        say(data.recovery_codes ? TURNED_ON : 'The authenticator app is set up.');
      }
    } catch (error) {
      showSetupError(failureText(error, "Couldn't turn it on."));
    } finally {
      setBusy(els.confirmBtn, false);
    }
  });

  listen(els.cancel, 'click', () => closeSetup());

  listen(els.copy, 'click', async () => {
    if (await copyText(shownCodes.join('\n'))) toast('Recovery codes copied', { kind: 'success' });
    else toast("Couldn't copy: select the codes and copy them yourself.", { kind: 'warning' });
  });

  listen(els.download, 'click', () => {
    const { account } = app.get();
    const name = account.user ? account.user.username : '';
    downloadBlob(new Blob([recoveryFile(shownCodes, name)], { type: 'text/plain' }), 'open-speech-recovery-codes.txt');
  });

  listen(els.done, 'click', () => hideCodes());

  listen(els.regenerate, 'click', async () => {
    if (els.regenerate.getAttribute('aria-busy') === 'true') return;
    setBusy(els.regenerate, true);
    try {
      const data = await withProof((proof) => post('/api/auth/two-step/recovery-codes', proof), {
        title: 'New recovery codes', confirmLabel: 'Make new codes', hint: 'Your old recovery codes stop working.',
      });
      if (!data) return;
      apply(data);
      say('New recovery codes are ready. The old ones no longer work.');
    } catch (error) {
      say(failureText(error, "Couldn't make new recovery codes."));
    } finally {
      setBusy(els.regenerate, false);
    }
  });

  listen(els.add, 'click', async () => {
    if (els.add.getAttribute('aria-busy') === 'true') return;
    const name = await prompt({
      title: 'Add a passkey', label: 'Name', value: 'Passkey', confirmLabel: 'Continue', maxLength: PASSKEY_NAME_MAX,
      validate: passkeyNameProblem, hint: 'Such as the security key, phone or computer it is on.',
    });
    if (name === null) return;
    setBusy(els.add, true, { label: 'Waiting for the passkey…' });
    try {
      const options = await withProof((proof) => post('/api/auth/passkeys/register-options', proof), { title: 'Add a passkey' });
      if (!options) return;
      let credential;
      try {
        credential = await passkeys.create(options);
      } catch (error) {
        say(passkeys.failureText(error));
        return;
      }
      const data = await post('/api/auth/passkeys', { name, passkey: credential });
      apply(data);
      say(data.recovery_codes ? `Added ${name}. ${TURNED_ON}` : `Added ${name}.`);
    } catch (error) {
      say(failureText(error, "Couldn't add the passkey."));
    } finally {
      setBusy(els.add, false);
    }
  });

  listen(els.list, 'click', async (event) => {
    const start = event.target && event.target.nodeType === 3 ? event.target.parentElement : event.target;
    const button = start && start.closest ? start.closest('[data-passkey-action]') : null;
    if (!button || button.getAttribute('aria-busy') === 'true') return;
    const id = button.getAttribute('data-passkey-id');
    const key = ((status && status.passkeys) || []).find((k) => String(k.id) === id);
    if (!key) return;
    const path = `/api/auth/passkeys/${encodeURIComponent(id)}`;
    setBusy(button, true);
    try {
      if (button.getAttribute('data-passkey-action') === 'rename') {
        const name = await prompt({ title: 'Rename passkey', label: 'Name', value: key.name, confirmLabel: 'Rename', maxLength: PASSKEY_NAME_MAX, validate: passkeyNameProblem });
        if (name !== null && name !== key.name) {
          await patch(path, { name });
          say(`Renamed it ${name}.`);
        }
      } else if (await confirm({ title: `Delete ${key.name}?`, message: 'It no longer signs you in.', confirmLabel: 'Delete', danger: true })) {
        if (await withPassword(() => del(path).then(() => true)) !== null) say(`Deleted ${key.name}.`);
      }
    } catch (error) {
      say(failureText(error));
    } finally {
      setBusy(button, false);
    }
    load();
  });

  listen(els.off, 'click', async () => {
    if (els.off.getAttribute('aria-busy') === 'true') return;
    const sure = await confirm({
      title: 'Turn off two-step sign-in?', confirmLabel: 'Turn off', danger: true,
      message: 'Your password alone signs you in again. The authenticator app, your passkeys and your recovery codes stop working.',
    });
    if (!sure) return;
    setBusy(els.off, true);
    try {
      const data = await withProof((proof) => post('/api/auth/two-step/off', proof), { title: 'Turn off two-step sign-in' });
      if (!data) return;
      hideCodes();
      apply(data);
      say('Two-step sign-in is off.');
    } catch (error) {
      say(failureText(error, "Couldn't turn it off."));
    } finally {
      setBusy(els.off, false);
    }
  });

  offs.push(app.select((s) => s.account, () => {
    if (visible && signedIn()) load();
  }));

  return {
    show() {
      visible = true;
      if (signedIn()) load();
    },
    hide() {
      visible = false;
      hideCodes();
      if (!els.setup.hidden) closeSetup();
    },
    destroy() {
      if (qrUrl) URL.revokeObjectURL(qrUrl);
      for (const off of offs.splice(0)) off();
    },
  };
}
