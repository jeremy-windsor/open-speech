/**
 * Settings › Server › HTTPS certificate (admins): the certificate this server serves (GET /api/server/certificate),
 * and Use your own certificate: paste the certificate and its private key as PEM text, or choose their files (each
 * file input sits behind its label, and the file's text goes into the same field), and PUT them. The server checks the pair and serves it to new connections
 * at once; the key fields are emptied and the key is never read back. Use the self-signed certificate again asks
 * first, then DELETEs. A certificate set in the server's .env, or plain HTTP, shows why nothing can be changed here.
 * @module views/settings/certificate
 */
import { setBusy } from '../../core/dom.js';
import { app } from '../../core/store.js';
import { get, request, del } from '../../core/api.js';
import { confirm } from '../../core/dialogs.js';
import { failureText } from './account.js';
import { certificateLines } from './logic.js';

const PEM_MAX_CHARS = 256 * 1024;
/** What an upload that took effect says, and one that waits for the next start. */
export const APPLIED = 'New connections use it now. Reload this page to see it in your browser.';
export const NOT_APPLIED = 'Saved. It is served once the server has restarted.';

/**
 * Bind the HTTPS certificate section.
 * @param {HTMLElement} root the view section
 * @returns {{sync: () => boolean, show: () => void, hide: () => void, destroy: () => void}}
 */
export function bindCertificate(root) {
  const $ = (id) => root.querySelector(`#${id}`);
  const section = $('se-certificate');
  const els = {
    info: $('se-cert-info'), source: $('se-cert-source'), names: $('se-cert-names'), issuer: $('se-cert-issuer'),
    expires: $('se-cert-expires'), print: $('se-cert-print'), warning: $('se-cert-warning'),
    locked: $('se-cert-locked'), form: $('se-cert-form'), pem: $('se-cert-pem'), key: $('se-cert-key'),
    pemFile: $('se-cert-pem-file'), keyFile: $('se-cert-key-file'), pemError: $('se-cert-pem-error'),
    keyError: $('se-cert-key-error'),
    error: $('se-cert-error'), save: $('se-cert-save'), remove: $('se-cert-remove'), status: $('se-cert-status'),
  };
  const offs = [];
  let visible = false;
  let loadSeq = 0;
  const listen = (el, type, fn) => {
    if (!el) return;
    el.addEventListener(type, fn);
    offs.push(() => el.removeEventListener(type, fn));
  };
  const setText = (el, text) => { if (el && el.textContent !== text) el.textContent = text; };
  const say = (text) => setText(els.status, text);
  const isAdmin = () => {
    const { account } = app.get();
    return !!account.user && account.user.role === 'admin' && !account.mustChange;
  };

  function sync() {
    const on = isAdmin();
    section.hidden = !on;
    return on;
  }

  /** Show an error under its field ('certificate', 'private_key') or under the form, and focus the field. */
  function showError(message, param = '') {
    const slots = { certificate: [els.pemError, els.pem], private_key: [els.keyError, els.key] };
    for (const [slot, field] of Object.values(slots)) {
      slot.textContent = '';
      slot.hidden = true;
      field.removeAttribute('aria-invalid');
    }
    els.error.textContent = '';
    els.error.hidden = true;
    if (!message) return;
    const [slot, field] = slots[param] || [els.error, null];
    slot.textContent = message;
    slot.hidden = false;
    if (field) {
      field.setAttribute('aria-invalid', 'true');
      field.focus();
    }
  }

  function paint(view) {
    const lines = certificateLines(view);
    const cert = view && view.certificate;
    els.info.hidden = !cert;
    setText(els.source, lines.source);
    setText(els.names, lines.names);
    setText(els.issuer, lines.issuer);
    setText(els.expires, lines.expires);
    setText(els.print, lines.print);
    setText(els.warning, lines.warning);
    els.warning.hidden = !lines.warning;
    const locked = !!view && !view.can_change;
    setText(els.locked, locked ? String(view.reason || '') : '');
    els.locked.hidden = !locked;
    els.form.hidden = !view || locked;
    els.remove.hidden = !view || view.source !== 'uploaded';
  }

  async function load() {
    const seq = (loadSeq += 1);
    try {
      const view = await get('/api/server/certificate');
      if (seq !== loadSeq) return;
      paint(view);
      say('');
    } catch (error) {
      if (seq === loadSeq && error.kind !== 'aborted') say(`Couldn't load the certificate: ${failureText(error)}`);
    }
  }

  /** A chosen file's text goes into its field: the same text a paste would give. */
  async function readInto(input, field, param) {
    const file = input.files && input.files[0];
    input.value = '';
    if (!file) return;
    if (file.size > PEM_MAX_CHARS) {
      showError('The file is too large for a certificate or a key.', param);
      return;
    }
    try {
      field.value = await file.text();
      showError('');
    } catch {
      showError("The browser couldn't read that file.", param);
    }
  }

  listen(els.pemFile, 'change', () => readInto(els.pemFile, els.pem, 'certificate'));
  listen(els.keyFile, 'change', () => readInto(els.keyFile, els.key, 'private_key'));

  listen(els.form, 'submit', async (event) => {
    event.preventDefault();
    if (els.save.getAttribute('aria-busy') === 'true') return;
    const pem = els.pem.value.trim();
    const key = els.key.value.trim();
    if (!pem) {
      showError('Paste the certificate, or choose its file.', 'certificate');
      return;
    }
    if (!key) {
      showError('Paste the private key, or choose its file.', 'private_key');
      return;
    }
    showError('');
    const form = new FormData();
    form.append('certificate', new Blob([`${pem}\n`], { type: 'application/x-pem-file' }), 'certificate.pem');
    form.append('private_key', new Blob([`${key}\n`], { type: 'application/x-pem-file' }), 'private-key.pem');
    setBusy(els.save, true, { label: 'Checking…' });
    try {
      const view = await request('/api/server/certificate', { method: 'PUT', body: form, accept: 'json' });
      loadSeq += 1;
      els.pem.value = '';
      els.key.value = '';
      paint(view);
      say(view && view.applied === false ? NOT_APPLIED : APPLIED);
    } catch (error) {
      if (error.kind === 'aborted') return;
      // The server names the field in the error's `param` ('certificate' or 'private_key').
      const refused = error.body && error.body.error && typeof error.body.error === 'object' ? error.body.error : {};
      showError(failureText(error, "Couldn't use that certificate."), typeof refused.param === 'string' ? refused.param : '');
    } finally {
      setBusy(els.save, false);
    }
  });

  listen(els.remove, 'click', async () => {
    if (els.remove.getAttribute('aria-busy') === 'true') return;
    const ok = await confirm({
      title: 'Use the self-signed certificate again?',
      message: 'The uploaded certificate and its key are deleted from the server. Browsers and apps that trusted it will warn about the self-signed one.',
      confirmLabel: 'Use self-signed',
      danger: true,
    });
    if (!ok) return;
    setBusy(els.remove, true);
    try {
      const view = await del('/api/server/certificate', { accept: 'json' });
      loadSeq += 1;
      paint(view);
      say(view && view.applied === false ? NOT_APPLIED : 'The self-signed certificate is in use again.');
    } catch (error) {
      if (error.kind !== 'aborted') showError(failureText(error, "Couldn't remove the certificate."));
    } finally {
      setBusy(els.remove, false);
    }
  });

  offs.push(app.select((s) => s.account, () => {
    if (sync() && visible) load();
  }));
  sync();

  return {
    sync,
    show() {
      visible = true;
      if (sync()) load();
    },
    hide() {
      visible = false;
      els.key.value = '';
    },
    destroy() {
      for (const off of offs.splice(0)) off();
    },
  };
}
