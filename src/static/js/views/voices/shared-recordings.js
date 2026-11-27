/**
 * Recordings › Shared recordings (admins only; members don't see it): the recordings every account reads, which
 * the shared presets and named voices name (GET /api/voices/library-shared). Each shows its length and size and
 * the shared presets and named voices that use it; Delete asks first, naming those that stop working for every
 * account, then DELETE /api/voices/library-shared/{name}. An account's own recording of the same name stays.
 * @module views/voices/shared-recordings
 */
import { html, render, setBusy } from '../../core/dom.js';
import { app } from '../../core/store.js';
import * as api from '../../core/api.js';
import { confirm } from '../../core/dialogs.js';
import { toast } from '../../core/toast.js';
import { bytes } from '../../core/format.js';
import { isAdminAccount } from './shared.js';

/** PURE: the name a shared recording shows. */
export function sharedName(rec) {
  return String((rec && (rec.label || rec.name)) || '');
}

/** PURE: "6.0 s · 288 KB". */
export function sharedMeta(rec) {
  const parts = [];
  const d = Number(rec && rec.duration_s);
  parts.push(rec && rec.duration_s !== null && rec.duration_s !== undefined && Number.isFinite(d) ? `${d.toFixed(1)} s` : 'Length unknown');
  const size = bytes(rec && rec.size_bytes);
  if (size && rec.size_bytes !== null && rec.size_bytes !== undefined) parts.push(size);
  return parts.join(' · ');
}

/** PURE: "the preset Grandpa reads, the named voice Grandpa": who uses it, in the server's order. */
export function usersText(rec) {
  const users = Array.isArray(rec && rec.used_by) ? rec.used_by : [];
  return users.map((u) => `${u.kind === 'voice' ? 'the named voice' : 'the preset'} ${String(u.name || '')}`).join(', ');
}

/** PURE: the line under its name. */
export function usedByLine(rec) {
  const users = usersText(rec);
  return users ? `Used by ${users}.` : 'No shared preset or named voice uses it.';
}

/** PURE: what the Delete confirm says. */
export function deleteMessage(rec) {
  const users = usersText(rec);
  const own = "An account's own recording of that name stays.";
  return users ? `These stop working for every account: ${users}. ${own}` : `No shared preset or named voice uses it. ${own}`;
}

/**
 * Bind the Shared recordings block of the Recordings panel.
 * @param {HTMLElement} panel the Recordings panel (#vo-recs)
 * @param {{changed?: (what: string) => void}} [ctx]
 * @returns {{actions: object, show: () => void, sync: () => boolean, destroy: () => void}}
 */
export function createSharedRecordings(panel, ctx = {}) {
  const $ = (id) => panel.querySelector(`#${id}`);
  const block = $('vo-shared-recs');
  const list = $('vo-shared-recs-list');
  let items = [];
  let seq = 0;
  let visible = false;

  const isAdmin = () => isAdminAccount(app.get().account);

  function paint(state, error) {
    if (!list) return;
    if (state === 'error') {
      render(list, html`<li class="vo-shared-recs__empty">${`Couldn't load the shared recordings: ${(error && error.message) || 'Something went wrong.'}`}</li>`);
      return;
    }
    if (!items.length) {
      render(list, html`<li class="vo-shared-recs__empty">No shared recordings.</li>`);
      return;
    }
    render(list, html`${items.map((rec) => {
      const name = sharedName(rec);
      return html`<li class="vo-shared-rec"><div class="vo-shared-rec__main"><span class="vo-shared-rec__name">${name}</span><span class="vo-shared-rec__meta">${sharedMeta(rec)}</span><span class="vo-shared-rec__meta">${usedByLine(rec)}</span></div><button type="button" class="btn btn--sm btn--danger-ghost" data-action="delete-shared-recording" data-name="${String(rec.name || '')}" aria-label="${`Delete the shared recording ${name}`}"><span class="btn__label">Delete</span></button></li>`;
    })}`);
  }

  async function load() {
    const mine = (seq += 1);
    try {
      const data = await api.get('/api/voices/library-shared');
      if (mine !== seq) return;
      items = Array.isArray(data && data.voices) ? data.voices : [];
      paint('ready');
    } catch (error) {
      if (mine === seq && !(error && error.kind === 'aborted')) paint('error', error);
    }
  }

  /** Show or hide the block for the account; true when it shows. */
  function sync() {
    const on = isAdmin();
    if (block) block.hidden = !on;
    return on;
  }

  async function remove(button) {
    if (button.getAttribute('aria-busy') === 'true') return;
    const rec = items.find((r) => String(r.name) === button.getAttribute('data-name'));
    if (!rec) return;
    const name = sharedName(rec);
    const ok = await confirm({ title: `Delete the shared recording ${name}?`, message: deleteMessage(rec), confirmLabel: 'Delete', danger: true });
    if (!ok) return;
    setBusy(button, true);
    try {
      await api.del(`/api/voices/library-shared/${encodeURIComponent(String(rec.name))}`);
      toast(`Deleted the shared recording ${name}.`, { kind: 'success' });
      if (typeof ctx.changed === 'function') ctx.changed('recordings');
    } catch (error) {
      toast(`Couldn't delete it: ${(error && error.message) || 'Something went wrong.'}`, { kind: 'error' });
    } finally {
      setBusy(button, false);
    }
    await load();
  }

  const off = app.select((s) => s.account, () => {
    if (sync() && visible) load();
  });
  sync();

  return {
    actions: { 'delete-shared-recording': (button) => remove(button) },
    /** The Recordings panel is shown: load the list for an admin. */
    show() {
      visible = true;
      if (sync()) load();
    },
    hide() {
      visible = false;
    },
    sync,
    destroy() {
      off();
    },
  };
}
