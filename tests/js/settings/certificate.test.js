// Settings › Server › HTTPS certificate: an admin sees the certificate in use, uploads one of their own and goes
// back to the self-signed one.
import { describe, it, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { mountSettings, settle, load, json, textOf } from './helpers.js';
import { assertAccessibleNames } from '../harness/a11y.js';

let t;
afterEach(() => t?.env?.restore());

const BOSS = { id: 1, username: 'boss', role: 'admin' };
const MIA = { id: 2, username: 'mia', role: 'member' };
const SELF_SIGNED = {
  https: true, source: 'generated', can_change: true,
  certificate: {
    subject: 'CN=localhost', issuer: 'CN=localhost', names: ['localhost', '127.0.0.1'], not_before: '2026-11-01T00:00:00Z',
    not_after: '2027-11-01T00:00:00Z', days_left: 340, expired: false, self_signed: true, chain_length: 1,
    fingerprint_sha256: 'AB:CD:EF', covers_this_address: true,
  },
};
const UPLOADED = {
  https: true, source: 'uploaded', can_change: true, applied: true,
  certificate: {
    subject: 'CN=speech.example.com', issuer: 'CN=Example CA', names: ['speech.example.com', '*.lan.example.com'],
    not_before: '2026-11-01T00:00:00Z', not_after: '2027-02-01T00:00:00Z', days_left: 67, expired: false,
    self_signed: false, chain_length: 2, fingerprint_sha256: '12:34:56', covers_this_address: false,
  },
};
const PEM = '-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----';
const KEY = '-----BEGIN PRIVATE KEY-----\nMIIE\n-----END PRIVATE KEY-----';

async function as(user, routes = {}) {
  t = await mountSettings({ tab: 'server', routes: {
    'GET /api/server/certificate': () => json(200, SELF_SIGNED),
    ...routes,
  } });
  t.app.set({ account: { checked: true, user, mustChange: false } });
  await settle(t.env);
  await settle(t.env);
  return t;
}

const calls = (key) => t.env.fetch.callsTo(key);
const submit = async () => {
  t.$('se-cert-form').dispatchEvent(new t.env.window.Event('submit', { bubbles: true, cancelable: true }));
  await settle(t.env);
  await settle(t.env);
};

describe('settings: HTTPS certificate', () => {
  it('certificateLines: who it is for, who issued it, when it ends and what to watch', async () => {
    t = await mountSettings();
    const { certificateLines } = await load('views/settings/logic.js');
    assert.deepEqual(certificateLines(SELF_SIGNED), {
      source: 'Self-signed, made by this server', names: 'localhost, 127.0.0.1', issuer: 'Itself (self-signed)',
      expires: '1 Nov 2027 (in 340 days)', print: 'AB:CD:EF', warning: '',
    });
    const uploaded = certificateLines(UPLOADED);
    assert.equal(uploaded.source, 'Uploaded here');
    assert.equal(uploaded.issuer, 'CN=Example CA');
    assert.equal(uploaded.warning, "It isn't for the address you opened this page with, so your browser shows a warning for it.");
    const soon = certificateLines({ ...SELF_SIGNED, certificate: { ...SELF_SIGNED.certificate, days_left: 1 } });
    assert.equal(soon.expires, '1 Nov 2027 (in 1 day)');
    assert.equal(soon.warning, 'This certificate expires soon.');
    const gone = certificateLines({ ...SELF_SIGNED, certificate: { ...SELF_SIGNED.certificate, days_left: -3, expired: true } });
    assert.equal(gone.expires, 'Expired on 1 Nov 2027');
    assert.match(gone.warning, /^This certificate has expired/);
    assert.equal(certificateLines({ source: 'env', certificate: null }).source, "Set in the server's .env");
    const fellBack = certificateLines({ ...SELF_SIGNED, problem: "The uploaded certificate couldn't be loaded." });
    assert.match(fellBack.warning, /^The uploaded certificate couldn't be loaded\./);
    assert.deepEqual(certificateLines(null), { source: '', names: '', issuer: '', expires: '', print: '', warning: '' });
  });

  it('an admin sees the certificate in use on the Server tab, with the form to use their own', async () => {
    await as(BOSS);
    const section = t.$('se-certificate');
    assert.equal(section.hidden, false);
    assert.equal(section.closest('.se-panel').id, 'se-panel-server');
    assert.equal(textOf(t.$('se-certificate-title')), 'HTTPS certificate');
    assert.equal(t.$('se-cert-info').hidden, false);
    assert.equal(textOf(t.$('se-cert-source')), 'Self-signed, made by this server');
    assert.equal(textOf(t.$('se-cert-names')), 'localhost, 127.0.0.1');
    assert.equal(textOf(t.$('se-cert-issuer')), 'Itself (self-signed)');
    assert.equal(textOf(t.$('se-cert-expires')), '1 Nov 2027 (in 340 days)');
    assert.equal(textOf(t.$('se-cert-print')), 'AB:CD:EF');
    assert.equal(t.$('se-cert-warning').hidden, true);
    assert.equal(t.$('se-cert-form').hidden, false);
    assert.equal(t.$('se-cert-remove').hidden, true, 'nothing uploaded: nothing to go back from');
    assert.equal(t.$('se-cert-locked').hidden, true);
    assertAccessibleNames(t.root);
  });

  it('a member never sees it and never asks for it', async () => {
    await as(MIA);
    assert.equal(t.$('se-certificate').hidden, true);
    assert.equal(calls('GET /api/server/certificate').length, 0);
  });

  it('Use this certificate sends both as files, shows the new one, empties the fields and says it is in use', async () => {
    let sent = null;
    await as(BOSS, { 'PUT /api/server/certificate': (req) => { sent = req; return json(200, UPLOADED); } });
    t.$('se-cert-pem').value = `  ${PEM}  `;
    t.$('se-cert-key').value = KEY;
    await submit();
    assert.ok(sent, 'the PUT was sent');
    const form = sent.body;
    assert.deepEqual([...form.keys()], ['certificate', 'private_key']);
    assert.equal(await form.get('certificate').text(), `${PEM}\n`);
    assert.equal(await form.get('private_key').text(), `${KEY}\n`);
    assert.equal(t.$('se-cert-pem').value, '');
    assert.equal(t.$('se-cert-key').value, '', 'the key leaves the page');
    assert.equal(textOf(t.$('se-cert-source')), 'Uploaded here');
    assert.equal(textOf(t.$('se-cert-names')), 'speech.example.com, *.lan.example.com');
    assert.equal(textOf(t.$('se-cert-issuer')), 'CN=Example CA');
    assert.equal(t.$('se-cert-warning').hidden, false);
    assert.match(textOf(t.$('se-cert-warning')), /isn't for the address you opened this page with/);
    assert.equal(textOf(t.$('se-cert-status')), 'New connections use it now. Reload this page to see it in your browser.');
    assert.equal(t.$('se-cert-remove').hidden, false);
  });

  it('an empty field is said before anything is sent; a refusal lands on its field and keeps what was typed', async () => {
    await as(BOSS, { 'PUT /api/server/certificate': () => json(422, { error: {
      message: "The key doesn't belong to this certificate.", code: 'certificate_invalid', param: 'private_key' } }) });
    await submit();
    assert.equal(textOf(t.$('se-cert-pem-error')), 'Paste the certificate, or choose its file.');
    assert.equal(t.$('se-cert-pem').getAttribute('aria-invalid'), 'true');
    assert.equal(t.doc.activeElement, t.$('se-cert-pem'));
    t.$('se-cert-pem').value = PEM;
    await submit();
    assert.equal(textOf(t.$('se-cert-key-error')), 'Paste the private key, or choose its file.');
    assert.equal(calls('PUT /api/server/certificate').length, 0);
    t.$('se-cert-key').value = KEY;
    await submit();
    assert.equal(calls('PUT /api/server/certificate').length, 1);
    assert.equal(textOf(t.$('se-cert-key-error')), "The key doesn't belong to this certificate.");
    assert.equal(t.$('se-cert-key-error').hidden, false);
    assert.equal(t.$('se-cert-pem-error').hidden, true);
    assert.equal(t.doc.activeElement, t.$('se-cert-key'));
    assert.equal(t.$('se-cert-pem').value, PEM);
    assert.equal(t.$('se-cert-key').value, KEY);
    assert.equal(textOf(t.$('se-cert-source')), 'Self-signed, made by this server', 'nothing changed');
  });

  it('Use the self-signed certificate again asks first; Cancel keeps it, the confirm deletes it', async () => {
    await as(BOSS, {
      'GET /api/server/certificate': () => json(200, UPLOADED),
      'DELETE /api/server/certificate': () => json(200, { ...SELF_SIGNED, applied: true }),
    });
    const dialogs = await load('core/dialogs.js');
    assert.equal(t.$('se-cert-remove').hidden, false);
    t.env.click(t.$('se-cert-remove'));
    await settle(t.env);
    assert.equal(textOf(t.$('app-confirm-title')), 'Use the self-signed certificate again?');
    t.env.click(t.$('app-confirm-cancel'));
    await settle(t.env);
    assert.equal(calls('DELETE /api/server/certificate').length, 0);
    t.env.click(t.$('se-cert-remove'));
    await settle(t.env);
    t.env.click(t.$('app-confirm-ok'));
    await settle(t.env);
    await settle(t.env);
    assert.ok(dialogs);
    assert.equal(calls('DELETE /api/server/certificate').length, 1);
    assert.equal(textOf(t.$('se-cert-source')), 'Self-signed, made by this server');
    assert.equal(textOf(t.$('se-cert-status')), 'The self-signed certificate is in use again.');
    assert.equal(t.$('se-cert-remove').hidden, true);
  });

  it('a certificate set in .env, or plain HTTP, shows why nothing can be changed here and offers no form', async () => {
    const reason = "This server's certificate is set in its .env (OS_SSL_CERTFILE and OS_SSL_KEYFILE).";
    await as(BOSS, { 'GET /api/server/certificate': () => json(200, { ...SELF_SIGNED, source: 'env', can_change: false, reason }) });
    assert.equal(textOf(t.$('se-cert-locked')), reason);
    assert.equal(t.$('se-cert-locked').hidden, false);
    assert.equal(t.$('se-cert-form').hidden, true);
    assert.equal(textOf(t.$('se-cert-source')), "Set in the server's .env");
    t.env.restore();
    await as(BOSS, { 'GET /api/server/certificate': () => json(200, {
      https: false, source: 'off', can_change: false, certificate: null, reason: 'HTTPS is off on this server (OS_SSL_ENABLED=false).' }) });
    assert.equal(t.$('se-cert-info').hidden, true);
    assert.equal(textOf(t.$('se-cert-locked')), 'HTTPS is off on this server (OS_SSL_ENABLED=false).');
    assert.equal(t.$('se-cert-form').hidden, true);
  });

  it('a save that waits for a restart says so', async () => {
    await as(BOSS, { 'PUT /api/server/certificate': () => json(200, { ...UPLOADED, applied: false }) });
    t.$('se-cert-pem').value = PEM;
    t.$('se-cert-key').value = KEY;
    await submit();
    assert.equal(textOf(t.$('se-cert-status')), 'Saved. It is served once the server has restarted.');
  });
});
