/**
 * Settings: five tabs, each a panel of sections. General ('#settings'): Appearance, Playback, History, Shortcuts.
 * Account ('#settings/account'), AI assistant ('#settings/assistant'), Users ('#settings/users', admins) and
 * Server ('#settings/server': Server, HTTPS certificate for admins, Developer, About). Every control works; all
 * but the AI preset editor and the certificate form apply at once.
 *
 * - Appearance: the theme (System / Light / Dark), reduce motion (System / On / Off), and the reading
 *   appearance summary with "Change in the Reader", which hands off through the frozen `open-appearance`
 *   intent (REV-36): the Reader opens its appearance sheet over the last document.
 * - Playback: playback.js. Account (the password, two-step sign-in, API tokens, signed-in devices) and Users
 *   (admins): account.js, twostep.js and users.js. A member has no AI assistant tab: only an admin may change the
 *   AI connection and the presets. AI assistant: assistant.js (the status and the AI preset editor, with Save,
 *   Preview and Test). HTTPS certificate: certificate.js.
 * - Server and About: read-only, from /health (app.connection) and the model inventory; Check again asks
 *   /health now. History: only working controls (SE-06, BUG-04): the server's two settings by name and a
 *   link to History, where the one Clear all lives.
 * - Shortcuts: the single-key switch (WCAG 2.1.4) and the "?" sheet.
 * - Developer: "Show Speak › Live (a streaming test for developers)" (prefs.showLive, off by default; bound with
 *   the other preference switches in playback.js). Speak follows it at once.
 * - The tab bar is a radio group; choosing one navigates (focus stays on it). A tab the account can't have
 *   (signed out, or a member's AI assistant and Users) opens General instead.
 * - The reading summary follows the reading appearance, and the 960 px breakpoint (the Reader's default size
 *   differs on either side). The default speed follows the Reader's speed shortcuts while Settings shows.
 * - Screenshot hook: `#settings?shot=<section>` (account, playback, …) opens that section's tab at the section.
 * @module views/settings/index
 */
import { setBusy } from '../../core/dom.js';
import { app, setIntent } from '../../core/store.js';
import * as theme from '../../core/theme.js';
import * as prefs from '../../core/prefs.js';
import { navigate } from '../../core/router.js';
import { refreshHealth } from '../../core/status.js';
import { announce } from '../../core/a11y.js';
import { classifyKind, deviceLabel } from '../../core/models.js';
import { openShortcuts } from '../../shell/shortcuts-sheet.js';
import { loadedName } from '../models/cards.js';
import { readingSummary, STATE_WORDS, SECTIONS, TABS, TAB_OF, tabPath } from './logic.js';
import { bindPlayback } from './playback.js';
import { bindAssistant } from './assistant.js';
import { bindAccount } from './account.js';
import { bindUsers } from './users.js';
import { bindTwoStep } from './twostep.js';
import { bindCertificate } from './certificate.js';

/** The loaded models in words: "Kokoro on GPU, whisper base on CPU", or "None". */
export function loadedModelsText(list) {
  const loaded = (list || []).filter((m) => m && m.state === 'loaded');
  if (!loaded.length) return 'None';
  const ordered = [...loaded.filter((m) => classifyKind(m) === 'tts'), ...loaded.filter((m) => classifyKind(m) === 'stt')];
  return ordered.map((m) => {
    const device = deviceLabel(m.device);
    return `${loadedName(m)}${device ? ` on ${device}` : ''}`;
  }).join(', ');
}

/** The desktop breakpoint: the Reader's default size grows from here. */
const DESKTOP_QUERY = '(min-width: 960px)';
function desktopQuery() {
  try {
    return typeof matchMedia === 'function' ? matchMedia(DESKTOP_QUERY) : null;
  } catch {
    return null;
  }
}

/** Listen to a MediaQueryList's change (addListener in older Safari). Returns the remover. */
function onQueryChange(query, fn) {
  if (!query) return () => {};
  if (typeof query.addEventListener === 'function') {
    query.addEventListener('change', fn);
    return () => query.removeEventListener('change', fn);
  }
  if (typeof query.addListener === 'function') {
    query.addListener(fn);
    return () => query.removeListener(fn);
  }
  return () => {};
}

function reducedMotion() {
  try {
    return theme.reducedMotion();
  } catch {
    return true;
  }
}

function createView(root) {
  const $ = (id) => root.querySelector(`#${id}`);
  const desktop = desktopQuery();
  const isDesktop = () => !!desktop && desktop.matches;
  const els = {
    readingSummary: $('se-reading-summary'),
    readingOpen: $('se-reading-open'),
    serverState: $('se-server-state'),
    serverVersion: $('se-server-version'),
    serverRevision: $('se-server-revision'),
    serverModels: $('se-server-models'),
    serverOrigin: $('se-server-origin'),
    serverSecure: $('se-server-secure'),
    serverCheck: $('se-server-check'),
    aboutVersion: $('se-about-version'),
    aboutRevision: $('se-about-revision'),
    shortcutsShow: $('se-shortcuts-show'),
    sub: $('se-sub'),
  };
  // wanted: the tab an address asked for before the account was known (its tabs show once it is).
  const st = { visible: false, offs: [], tab: 'general', wanted: '' };
  const playback = bindPlayback(root);
  const assistant = bindAssistant(root);
  const account = bindAccount(root);
  const users = bindUsers(root);
  const twoStep = bindTwoStep(root);
  const certificate = bindCertificate(root);
  st.offs.push(() => playback.destroy(), () => assistant.destroy(), () => account.destroy(), () => users.destroy(),
    () => twoStep.destroy(), () => certificate.destroy());

  const listen = (el, type, fn) => {
    if (!el) return;
    el.addEventListener(type, fn);
    st.offs.push(() => el.removeEventListener(type, fn));
  };
  const setText = (el, text) => { if (el && el.textContent !== text) el.textContent = text; };
  const assistantTitle = $('se-assistant-title');
  const assistantTab = $('se-tab-assistant');

  /** A member: the AI assistant tab goes (admins define the AI assistants; a member picks one in Talk). */
  function isMember() {
    const { account } = app.get();
    return !!account.user && account.user.role !== 'admin';
  }

  function syncRole() {
    const member = isMember();
    const section = assistantTitle ? assistantTitle.closest('section') : null;
    if (section) section.hidden = member;
    if (assistantTab) assistantTab.hidden = member;
    return member;
  }

  /* ── appearance ── */

  function syncAppearance() {
    const choices = { 'se-theme': theme.getTheme(), 'se-motion': theme.getMotion() };
    for (const [name, value] of Object.entries(choices)) {
      for (const input of root.querySelectorAll(`input[name="${name}"]`)) {
        const want = input.value === value;
        if (input.checked !== want) input.checked = want;
      }
    }
    setText(els.readingSummary, readingSummary(prefs.getReading(), { desktop: isDesktop() }));
  }

  listen(root, 'change', (event) => {
    const input = event.target;
    if (!input || input.type !== 'radio' || !input.checked) return;
    if (input.name === 'se-theme') theme.setTheme(input.value);
    else if (input.name === 'se-motion') theme.setMotion(input.value);
  });

  listen(els.readingOpen, 'click', () => {
    // The frozen hand-off: the Reader takes the intent in show() and opens its appearance sheet.
    setIntent('reader', { type: 'open-appearance' });
    navigate('reader');
  });

  /* ── server and about ── */

  function syncServer() {
    const { connection: conn, models } = app.get();
    setText(els.serverState, STATE_WORDS[conn.state] || STATE_WORDS.connecting);
    setText(els.serverVersion, conn.version ? `v${conn.version}` : 'Unknown');
    setText(els.serverRevision, conn.revision || 'Unknown');
    els.serverRevision.classList.toggle('mono', !!conn.revision);
    setText(els.serverModels, models.fetchedAt ? loadedModelsText(models.list) : 'Unknown');
    setText(els.serverOrigin, typeof location !== 'undefined' ? location.origin : '');
    setText(els.serverSecure, globalThis.isSecureContext ? 'Yes' : 'No · The microphone needs HTTPS');
    setText(els.aboutVersion, conn.version ? `v${conn.version}` : '');
    setText(els.aboutRevision, conn.revision ? `Revision ${conn.revision}` : '');
    els.aboutRevision.hidden = !conn.revision;
  }

  listen(els.serverCheck, 'click', async () => {
    if (els.serverCheck.getAttribute('aria-busy') === 'true') return;
    setBusy(els.serverCheck, true, { label: 'Checking…' });
    try {
      await refreshHealth();
    } finally {
      setBusy(els.serverCheck, false);
    }
    announce(`Server checked: ${(STATE_WORDS[app.get().connection.state] || '').replace(/…$/, '')}`);
  });

  /* ── shortcuts ── */

  listen(els.shortcutsShow, 'click', () => openShortcuts(els.shortcutsShow));

  /* ── tabs ── */

  /** Whether the account has the tab: its entry in the bar shows (account.js, users.js and syncRole() set that). */
  function hasTab(tab) {
    const option = $(`se-tab-${tab}`);
    return TABS.includes(tab) && !!option && !option.hidden;
  }

  /** Show one panel and check its entry in the bar. */
  function setTab(tab) {
    st.tab = hasTab(tab) ? tab : 'general';
    for (const name of TABS) {
      const panel = $(`se-panel-${name}`);
      if (panel) panel.hidden = name !== st.tab;
    }
    if (els.sub) {
      for (const input of els.sub.querySelectorAll('input[name="se-sub"]')) input.checked = input.value === st.tab;
    }
    // A bar that scrolls sideways (a narrow phone with every tab) keeps the open tab's entry in sight.
    const bar = els.sub ? els.sub.parentElement : null;
    const option = $(`se-tab-${st.tab}`);
    if (bar && option && bar.scrollWidth > bar.clientWidth) {
      const left = option.offsetLeft - bar.offsetLeft;
      if (left < bar.scrollLeft) bar.scrollLeft = left;
      else if (left + option.offsetWidth > bar.scrollLeft + bar.clientWidth) bar.scrollLeft = left + option.offsetWidth - bar.clientWidth;
    }
    return st.tab;
  }

  /** Open a section's tab, scroll to the section and focus its heading. */
  function goTo(headingId) {
    const heading = $(headingId);
    if (!heading) return;
    setTab(TAB_OF[headingId.replace(/^se-|-title$/g, '')] || 'general');
    if (!heading.hasAttribute('tabindex')) heading.setAttribute('tabindex', '-1');
    heading.focus({ preventScroll: true });
    // The whole section card comes into view (scroll-padding keeps it clear of the top bar), its heading focused.
    const target = heading.closest('section') || heading;
    if (typeof target.scrollIntoView === 'function') target.scrollIntoView({ block: 'start', behavior: reducedMotion() ? 'auto' : 'smooth' });
  }

  listen(els.sub, 'change', (event) => {
    const input = event.target && event.target.closest ? event.target.closest('input[name="se-sub"]') : null;
    if (!input || !input.checked) return;
    navigate(tabPath(input.value), { focus: 'keep' });
  });

  /* ── sync from the store ── */

  st.offs.push(app.select((s) => s.account, () => {
    const wasHidden = assistantTitle && assistantTitle.closest('section').hidden;
    if (!syncRole() && wasHidden && st.visible) assistant.show({ reason: 'route' });
    // account.js and users.js show and hide their own entries on the same change: a tab that went leaves for General.
    account.sync();
    users.sync();
    const { account: now } = app.get();
    if (st.wanted && hasTab(st.wanted)) {
      setTab(st.wanted);
      st.wanted = '';
    } else if (!hasTab(st.tab) || (st.wanted && now.checked && now.user)) {
      st.wanted = '';
      setTab('general');
      if (st.visible) navigate('settings', { focus: 'keep', replace: true });
    }
  }));
  syncRole();
  st.offs.push(app.select((s) => s.prefs, () => { playback.sync(); syncAppearance(); }));
  st.offs.push(app.select((s) => s.reading, () => syncAppearance()));
  st.offs.push(app.select((s) => [s.connection, s.models], () => syncServer(), { equals: (a, b) => a[0] === b[0] && a[1] === b[1] }));
  st.offs.push(theme.onThemeChange(() => syncAppearance()));
  // Crossing 960 px changes the Reader's default size (19 px / 20 px), so the summary changes with it.
  st.offs.push(onQueryChange(desktop, () => syncAppearance()));
  // The Reader's speed controls (its sheet, the [ and ] shortcuts, from any view) write the same default
  // (KEYS.readerSpeed) and publish the rate in app.player / app.resumable: follow them while shown.
  st.offs.push(app.select((s) => [s.player ? s.player.rate : null, s.resumable ? s.resumable.rate : null], () => {
    if (st.visible) playback.syncSpeed();
  }, { equals: (a, b) => a[0] === b[0] && a[1] === b[1] }));
  setTab('general');

  return {
    show(route, nav) {
      // Another tab of the open view: its panels are loaded already.
      const tabOnly = st.visible && !!nav && nav.focus === 'keep' && nav.reason === 'route';
      st.visible = true;
      if (!tabOnly) {
        playback.sync();
        syncAppearance();
        syncServer();
        if (!syncRole()) assistant.show(nav);
        account.show();
        twoStep.show();
        users.show();
        certificate.show();
      }
      st.wanted = '';
      const shot = route && route.shot;
      if (shot && SECTIONS.includes(shot)) {
        goTo(`se-${shot}-title`);
        return;
      }
      const asked = (route && route.sub) || 'general';
      if (setTab(asked) === asked) return;
      const { account: now } = app.get();
      // Before the account is known its tabs aren't shown yet: the asked one opens when it is.
      if (TABS.includes(asked) && !(now.checked && now.user)) st.wanted = asked;
      // A tab this account doesn't have: General, at its own address.
      else navigate('settings', { focus: 'keep', replace: true });
    },
    hide() {
      st.visible = false;
      st.wanted = '';
      assistant.hide();
      account.hide();
      twoStep.hide();
      users.hide();
      certificate.hide();
    },
    /** Internal state, for inspection. */
    get state() {
      return { visible: st.visible, tab: st.tab };
    },
    goTo,
    assistant,
    account,
    users,
    certificate,
    destroy() {
      for (const off of st.offs.splice(0)) off();
    },
  };
}

export default {
  id: 'settings',
  title: 'Settings',
  partial: '/static/partials/settings.html',
  init(root) {
    return createView(root);
  },
};
