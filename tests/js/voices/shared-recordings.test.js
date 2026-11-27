// Voices › Recordings › Shared recordings: admins list the recordings every account reads and delete one.
import { describe, it, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { assertAccessibleNames } from '../harness/a11y.js';
import { voicesEnv, json, load } from './helpers.js';

let ctx;
afterEach(() => ctx?.env.restore());

const text = (el) => (el ? el.textContent.replace(/\s+/g, ' ').trim() : '');
const BOSS = { id: 1, username: 'boss', role: 'admin' };
const MIA = { id: 2, username: 'mia', role: 'member' };
const SHARED = [
  { name: 'grandpa', duration_s: 4.24, size_bytes: 203520, shared: true, used_by: [
    { kind: 'preset', id: 'p9', name: 'Grandpa reads' }, { kind: 'voice', id: 'n9', name: 'Grandpa' },
  ] },
  { name: 'spare', label: 'Spare take', size_bytes: 820, shared: true, used_by: [] },
];

async function as(user, routes = {}) {
  ctx = await voicesEnv({ sub: 'recordings', routes: {
    'GET /api/voices/library-shared': () => json(200, { voices: SHARED }),
    'DELETE /api/voices/library-shared/:name': () => json(204),
    ...routes,
  } });
  ctx.app.set({ account: { checked: true, user, mustChange: false } });
  await ctx.settle();
  await ctx.settle();
  return ctx;
}

describe('views/voices shared recordings', () => {
  it('an admin sees each shared recording with its length, size and the shared presets and named voices that use it', async () => {
    await as(BOSS);
    assert.equal(ctx.$('#vo-shared-recs').hidden, false);
    assert.equal(text(ctx.$('#vo-shared-recs-title')), 'Shared recordings');
    const rows = ctx.$$('#vo-shared-recs-list .vo-shared-rec');
    assert.deepEqual(rows.map((r) => text(r.querySelector('.vo-shared-rec__name'))), ['grandpa', 'Spare take']);
    assert.deepEqual([...rows[0].querySelectorAll('.vo-shared-rec__meta')].map(text), [
      '4.2 s · 204 KB', 'Used by the preset Grandpa reads, the named voice Grandpa.']);
    assert.deepEqual([...rows[1].querySelectorAll('.vo-shared-rec__meta')].map(text), [
      'Length unknown · 820 B', 'No shared preset or named voice uses it.']);
    assert.equal(rows[0].querySelector('button').getAttribute('aria-label'), 'Delete the shared recording grandpa');
    assertAccessibleNames(ctx.section);
  });

  it('a member never sees it and never asks for it', async () => {
    await as(MIA);
    assert.equal(ctx.$('#vo-shared-recs').hidden, true);
    assert.equal(ctx.calls('GET /api/voices/library-shared').length, 0);
  });

  it('Delete asks first, naming what stops working; Cancel keeps it, Delete removes it and reloads the list', async () => {
    await as(BOSS);
    ctx.env.click(ctx.$('[data-name="grandpa"]'));
    await ctx.settle();
    assert.deepEqual(ctx.confirmText(), {
      title: 'Delete the shared recording grandpa?',
      message: "These stop working for every account: the preset Grandpa reads, the named voice Grandpa. An account's own recording of that name stays.",
      open: true,
    });
    await ctx.answerConfirm(false);
    assert.equal(ctx.calls('DELETE /api/voices/library-shared/:name').length, 0);
    const before = ctx.calls('GET /api/voices/library-shared').length;
    ctx.env.click(ctx.$('[data-name="grandpa"]'));
    await ctx.settle();
    await ctx.answerConfirm(true);
    assert.equal(ctx.calls('DELETE /api/voices/library-shared/:name')[0].path, '/api/voices/library-shared/grandpa');
    assert.ok(ctx.toasts().includes('Deleted the shared recording grandpa.'));
    assert.equal(ctx.calls('GET /api/voices/library-shared').length, before + 1, 'the list loads again');
  });

  it('a recording nobody uses says so in the confirm; a failed delete or load says why', async () => {
    await as(BOSS, { 'DELETE /api/voices/library-shared/:name': () => json(404, { detail: "Shared voice library entry 'spare' not found" }) });
    ctx.env.click(ctx.$('[data-name="spare"]'));
    await ctx.settle();
    assert.equal(ctx.confirmText().message, "No shared preset or named voice uses it. An account's own recording of that name stays.");
    await ctx.answerConfirm(true);
    assert.ok(ctx.toasts().some((t) => t.startsWith("Couldn't delete it: ")));
  });

  it('an empty list and a list that fails to load', async () => {
    await as(BOSS, { 'GET /api/voices/library-shared': () => json(200, { voices: [] }) });
    assert.equal(text(ctx.$('#vo-shared-recs-list')), 'No shared recordings.');
    ctx.env.restore();
    await as(BOSS, { 'GET /api/voices/library-shared': () => json(500, { detail: 'Broken' }) });
    assert.match(text(ctx.$('#vo-shared-recs-list')), /^Couldn't load the shared recordings: /);
  });

  it('the words, as pure functions', async () => {
    const mod = await load('views/voices/shared-recordings.js');
    assert.equal(mod.sharedMeta({ duration_s: 6, size_bytes: 288044 }), '6.0 s · 288 KB');
    assert.equal(mod.usersText({ used_by: [{ kind: 'voice', name: 'Will' }] }), 'the named voice Will');
    assert.equal(mod.usedByLine({}), 'No shared preset or named voice uses it.');
    assert.equal(mod.sharedName({ name: 'a_b', label: 'A b' }), 'A b');
  });
});
