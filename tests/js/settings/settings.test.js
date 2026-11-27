// Settings: the Reader appearance hand-off (REV-36), Appearance, Playback, Server, History,
// Shortcuts, Developer, About, and the tabs.
import { describe, it, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { mountSettings, bootShell, settle, load, json, delay, textOf, announced } from './helpers.js';
import { installBrowserEnv, importFresh } from '../harness/env.js';
import { assertAccessibleNames } from '../harness/a11y.js';

let t;
afterEach(() => t?.env?.restore());

const checked = (root, name) => (root.querySelectorAll(`input[name="${name}"]`).find((i) => i.checked) || {}).value;

/** Signed in as an admin: Account and Users show. */
async function asAdmin(t) {
  t.app.set({ account: { checked: true, user: { id: 1, username: 'boss', role: 'admin' }, mustChange: false } });
  await settle(t.env);
}

describe('settings: pure parts', () => {
  it('readingSummary: face, size (19 px below 960 px, 20 px above when unset), width and paper', async () => {
    installBrowserEnv();
    const { readingSummary } = await importFresh('views/settings/logic.js');
    assert.equal(readingSummary({}), 'Serif · 19 px · Medium width · Match app');
    assert.equal(readingSummary({}, { desktop: true }), 'Serif · 20 px · Medium width · Match app');
    assert.equal(readingSummary({ face: 'legible', size: 6, measure: 'wide', paper: 'sepia' }), 'Legible · 28 px · Wide width · Sepia');
    assert.equal(readingSummary({ face: 'bogus', size: 99, paper: 'night' }), 'Serif · 19 px · Medium width · Night');
  });

  it('storedSpeed and clampSpeed: 0.05 steps within 0.5–3.5; anything else reads as 1', async () => {
    installBrowserEnv();
    const { storedSpeed, clampSpeed, presetIndex, SPEED_PRESETS } = await importFresh('views/settings/logic.js');
    assert.equal(storedSpeed('1.25'), 1.25);
    assert.equal(storedSpeed(null), 1);
    assert.equal(storedSpeed('fast'), 1);
    assert.equal(storedSpeed('9'), 1);
    assert.equal(clampSpeed(1.234), 1.25);
    assert.equal(clampSpeed(0.1), 0.5);
    assert.equal(clampSpeed(5), 3.5);
    assert.equal(clampSpeed(''), null);
    assert.deepEqual(SPEED_PRESETS, [0.75, 1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3]);
    assert.equal(presetIndex(1.25), 3);
    assert.equal(presetIndex(1.3), -1);
  });
});

describe('settings: on screen', () => {
  it('[REV-36] "Change in the Reader" hands off through the frozen open-appearance intent and goes to the Reader', async () => {
    t = await mountSettings();
    const store = await load('core/store.js');
    assert.ok(store.INTENTS.reader.includes('open-appearance'), 'the intent is part of the frozen contract');
    const button = t.$('se-reading-open');
    assert.equal(textOf(button), 'Change in the Reader');
    assert.equal(button.getAttribute('aria-describedby'), 'se-reading-summary');
    assert.equal(textOf(t.$('se-reading-summary')), 'Serif · 19 px · Medium width · Match app');
    t.env.click(button);
    await settle(t.env);
    assert.equal(location.hash, '#reader');
    assert.equal(t.app.get().route.view, 'reader');
    assert.deepEqual(store.takeIntent('reader'), { type: 'open-appearance' });
    assert.equal(store.takeIntent('reader'), null, 'taken once');
  });

  it('[REV-36] the reading summary follows the reading appearance wherever it changes (one global setting)', async () => {
    t = await mountSettings();
    t.prefs.setReading({ face: 'sans', size: 4, measure: 'narrow', paper: 'dusk' });
    await settle(t.env);
    assert.equal(textOf(t.$('se-reading-summary')), 'Sans · 22 px · Narrow width · Dusk');
  });

  it('[REV-36] the reading summary follows the 960 px breakpoint while Settings shows (the Reader\'s default size is 19 px below it, 20 px from it)', async () => {
    t = await mountSettings();
    assert.equal(textOf(t.$('se-reading-summary')), 'Serif · 19 px · Medium width · Match app');
    t.env.setMedia('(min-width: 960px)', true);   // a window widened or a tablet rotated
    assert.equal(textOf(t.$('se-reading-summary')), 'Serif · 20 px · Medium width · Match app');
    t.env.setMedia('(min-width: 960px)', false);
    assert.equal(textOf(t.$('se-reading-summary')), 'Serif · 19 px · Medium width · Match app');
    t.prefs.setReading({ size: 1 });
    t.env.setMedia('(min-width: 960px)', true);
    assert.equal(textOf(t.$('se-reading-summary')), 'Serif · 17 px · Medium width · Match app', 'a size of its own is the same everywhere');
  });

  it('Theme: System | Light | Dark applies at once, persists, and follows a change made elsewhere (the rail, the More sheet)', async () => {
    t = await mountSettings();
    assert.equal(checked(t.root, 'se-theme'), 'system');
    const dark = t.root.querySelector('input[name="se-theme"][value="dark"]');
    t.env.change(dark, true);
    await settle(t.env);
    assert.equal(document.documentElement.getAttribute('data-theme'), 'dark');
    assert.equal(t.env.localStorage.getItem('open-speech-theme'), 'dark');
    t.theme.setTheme('light');
    await settle(t.env);
    assert.equal(checked(t.root, 'se-theme'), 'light');
    const group = t.$('se-theme');
    assert.equal(group.getAttribute('role'), 'radiogroup');
    assert.equal(t.$(group.getAttribute('aria-labelledby')).textContent, 'Theme');
  });

  it('Reduce motion: System | On | Off sets prefs.reduceMotion and data-motion', async () => {
    t = await mountSettings();
    assert.equal(checked(t.root, 'se-motion'), 'system');
    t.env.change(t.root.querySelector('input[name="se-motion"][value="reduce"]'), true);
    await settle(t.env);
    assert.equal(document.documentElement.getAttribute('data-motion'), 'reduce');
    assert.equal(t.prefs.get().reduceMotion, 'reduce');
    t.env.change(t.root.querySelector('input[name="se-motion"][value="full"]'), true);
    assert.equal(document.documentElement.getAttribute('data-motion'), 'full');
    t.env.change(t.root.querySelector('input[name="se-motion"][value="system"]'), true);
    assert.equal(document.documentElement.hasAttribute('data-motion'), false);
    assert.equal(JSON.parse(t.env.localStorage.getItem('open-speech-prefs')).reduceMotion, 'system');
  });

  it('Default reading speed: preset chips (roving radios), a 0.5–3.5× slider and ±0.05 steppers write the global default', async () => {
    t = await mountSettings({ seed: { 'open-speech-reader-speed': '1.25' } });
    const chips = t.$('se-speed-presets').querySelectorAll('[role="radio"]');
    assert.equal(chips.length, 9);
    assert.deepEqual(chips.filter((c) => c.getAttribute('aria-checked') === 'true').map(textOf), ['1.25×']);
    assert.deepEqual(chips.map((c) => c.getAttribute('tabindex')), ['-1', '-1', '-1', '0', '-1', '-1', '-1', '-1', '-1'], 'one tab stop');
    const range = t.$('se-speed');
    assert.equal(range.value, '1.25');
    assert.equal(range.getAttribute('aria-valuetext'), '1.25 times');
    assert.equal(textOf(t.$('se-speed-value')), '1.25×');
    // Arrow keys move and choose (GS-14).
    chips[3].focus();
    t.env.key('ArrowRight');
    await settle(t.env);
    assert.equal(t.env.localStorage.getItem('open-speech-reader-speed'), '1.5');
    assert.equal(t.doc.activeElement, chips[4]);
    t.env.click(chips[8]);
    assert.equal(t.env.localStorage.getItem('open-speech-reader-speed'), '3');
    t.env.input(range, '1.3');
    assert.equal(t.env.localStorage.getItem('open-speech-reader-speed'), '1.3');
    assert.equal(chips.filter((c) => c.getAttribute('aria-checked') === 'true').length, 0, 'between presets no chip is checked');
    t.env.click(t.$('se-speed-inc'));
    assert.equal(t.env.localStorage.getItem('open-speech-reader-speed'), '1.35');
    t.env.input(range, '3.5');
    assert.equal(t.$('se-speed-inc').getAttribute('aria-disabled'), 'true');
    t.env.click(t.$('se-speed-inc'));
    assert.equal(t.env.localStorage.getItem('open-speech-reader-speed'), '3.5', 'nothing past 3.5×');
    t.env.click(t.$('se-speed-dec'));
    assert.equal(t.env.localStorage.getItem('open-speech-reader-speed'), '3.45');
    // The Reader changed the default (its speed sheet writes the same key): Settings shows it on show().
    t.env.localStorage.setItem('open-speech-reader-speed', '0.75');
    t.ctl.show(t.route, { focus: 'none' });
    assert.equal(range.value, '0.75');
    assert.equal(chips[0].getAttribute('aria-checked'), 'true');
  });

  it('Default reading speed follows the Reader while Settings shows (its [ and ] shortcuts and speed sheet change the same default) and another tab', async () => {
    t = await mountSettings({ seed: { 'open-speech-reader-speed': '1.25' } });
    const range = t.$('se-speed');
    const chips = t.$('se-speed-presets').querySelectorAll('[role="radio"]');
    assert.equal(range.value, '1.25');
    // What the Reader engine's setSpeed() does: it writes the default and publishes its rate.
    t.env.localStorage.setItem('open-speech-reader-speed', '1.3');
    t.app.set({ player: { id: 'reader:doc1', owner: 'reader', kind: 'long', playing: true, rate: 1.3 } });
    assert.equal(range.value, '1.3');
    assert.equal(textOf(t.$('se-speed-value')), '1.3×');
    assert.equal(chips.filter((c) => c.getAttribute('aria-checked') === 'true').length, 0);
    t.env.click(t.$('se-speed-inc'));
    assert.equal(t.env.localStorage.getItem('open-speech-reader-speed'), '1.35', 'the stepper steps from what is shown');
    // The Reader paused (resumable) and its rate changed again.
    t.env.localStorage.setItem('open-speech-reader-speed', '1.5');
    t.app.set({ player: null, resumable: { id: 'reader:doc1', owner: 'reader', kind: 'long', playing: false, rate: 1.5 } });
    assert.equal(range.value, '1.5');
    assert.equal(chips[4].getAttribute('aria-checked'), 'true');
    // Another tab changed it.
    t.env.localStorage.setItem('open-speech-reader-speed', '2');
    const event = new Event('storage');
    event.key = 'open-speech-reader-speed';
    window.dispatchEvent(event);
    assert.equal(range.value, '2');
    assert.equal(chips[6].getAttribute('aria-checked'), 'true');
  });

  it('Skip back/forward, the step unit and the lock-screen unit are segmented controls bound to the preferences', async () => {
    t = await mountSettings();
    assert.equal(checked(t.root, 'se-skip-back'), '15');
    assert.equal(checked(t.root, 'se-skip-forward'), '30');
    assert.equal(checked(t.root, 'se-step'), 'paragraph');
    assert.equal(checked(t.root, 'se-track'), 'paragraph');
    t.env.change(t.root.querySelector('input[name="se-skip-back"][value="5"]'), true);
    t.env.change(t.root.querySelector('input[name="se-skip-forward"][value="60"]'), true);
    t.env.change(t.root.querySelector('input[name="se-step"][value="sentence"]'), true);
    t.env.change(t.root.querySelector('input[name="se-track"][value="chapter"]'), true);
    const p = t.prefs.get();
    assert.deepEqual([p.skipBack, p.skipForward, p.stepUnit, p.trackUnit], [5, 60, 'sentence', 'chapter']);
    // A change made elsewhere shows here.
    t.prefs.set({ skipBack: 30, trackUnit: 'paragraph' });
    await settle(t.env);
    assert.equal(checked(t.root, 'se-skip-back'), '30');
    assert.equal(checked(t.root, 'se-track'), 'paragraph');
    // The options are spoken as seconds.
    const five = t.root.querySelector('input[name="se-skip-back"][value="5"]').parentElement;
    assert.match(textOf(five.querySelector('.visually-hidden')), /seconds/);
  });

  it('The switches (snap to sentences, sleep fade, wake lock, single-key shortcuts, Speak › Live) are bound to the preferences', async () => {
    t = await mountSettings();
    const ids = { 'se-snap': 'snapToSentence', 'se-fade': 'sleepFade', 'se-wake': 'wakeLock', 'se-shortcuts': 'shortcuts', 'se-show-live': 'showLive' };
    for (const [id, field] of Object.entries(ids)) {
      const input = t.$(id);
      assert.equal(input.getAttribute('role'), 'switch');
      assert.equal(input.checked, t.prefs.get()[field], `${id} shows the preference`);
      t.env.change(input, !input.checked);
      assert.equal(t.prefs.get()[field], input.checked, `${id} writes the preference`);
    }
    assert.match(textOf(t.$('se-fade-hint')), /Not available on iPhone/);
    assert.equal(textOf(t.$('se-wake-hint')), 'Only while the Reader is open and playing.');
  });

  // Speak › Live, a streaming test for developers, is hidden unless
  // this switch shows it. It is off by default, kept in prefs like the other UI preferences, and Speak follows it
  // at once (tests/js/speak/live-switch.test.js).
  it('Developer: "Show Speak › Live (a streaming test for developers)" is off by default and sets prefs.showLive', async () => {
    t = await mountSettings();
    const input = t.$('se-show-live');
    assert.equal(input.getAttribute('role'), 'switch');
    assert.equal(input.checked, false, 'off by default');
    assert.equal(t.prefs.get().showLive, false);
    assert.equal(textOf(input.closest('label')), 'Show Speak › Live (a streaming test for developers)');
    assert.equal(input.getAttribute('aria-describedby'), 'se-show-live-hint');
    assert.match(textOf(t.$('se-show-live-hint')), /Off, Speak shows Generate only\.$/);
    assert.equal(input.closest('section'), t.$('se-developer-title').closest('section'), 'in the Developer section');
    t.env.change(input, true);
    assert.equal(t.prefs.get().showLive, true);
    const stored = JSON.parse(localStorage.getItem('open-speech-prefs'));
    assert.equal(stored.showLive, true, 'kept in this browser with the other preferences');
    t.prefs.set({ showLive: false });     // changed elsewhere (another view, a test): the switch follows
    await settle(t.env);
    assert.equal(input.checked, false);
  });

  it('The wake-lock hint says when this browser cannot keep the screen on', async () => {
    t = await mountSettings({ show: false });
    Object.defineProperty(navigator, 'wakeLock', { value: undefined, configurable: true });
    t.ctl.show(t.route, { focus: 'none' });
    assert.match(textOf(t.$('se-wake-hint')), /can't keep the screen on/);
  });

  it('Single-key shortcuts off stops single-key shortcuts (WCAG 2.1.4); "Show all shortcuts" opens the ? sheet', async () => {
    t = await mountSettings();
    const shortcuts = await load('core/shortcuts.js');
    let fired = 0;
    shortcuts.register({ id: 'test-single', keys: ['x'], singleKey: true, description: 'Test', handler: () => { fired += 1; } });
    t.env.key('x', {}, document.body);
    assert.equal(fired, 1);
    t.env.change(t.$('se-shortcuts'), false);
    t.env.key('x', {}, document.body);
    assert.equal(fired, 1, 'off: the single-key shortcut no longer fires');
    t.env.click(t.$('se-shortcuts-show'));
    await settle(t.env);
    assert.equal(t.$('app-shortcuts-sheet').open, true);
    assert.match(textOf(t.$('app-shortcuts-body')), /Single-key shortcuts are off/);
  });

  it('Server and About read /health and the inventory; Check again asks /health and says what it found', async () => {
    t = await mountSettings({ routes: { 'GET /health': () => json(200, { status: 'ok', version: '0.9.1', models_loaded: 1, revision: 'f00ba12' }) } });
    assert.equal(textOf(t.$('se-server-state')), 'Connected');
    assert.equal(textOf(t.$('se-server-version')), 'v0.8.0');
    assert.equal(textOf(t.$('se-server-revision')), 'abc1234');
    assert.equal(t.$('se-server-revision').classList.contains('mono'), true, 'a revision is code; "Unknown" is not');
    assert.equal(textOf(t.$('se-server-models')), 'Kokoro on GPU, whisper base on CPU');
    assert.equal(textOf(t.$('se-server-origin')), 'http://127.0.0.1:8100');
    assert.equal(textOf(t.$('se-server-secure')), 'Yes');
    assert.equal(textOf(t.$('se-about-version')), 'v0.8.0');
    assert.equal(textOf(t.$('se-about-revision')), 'Revision abc1234');
    // The API description on this server, with no script: never /docs or /redoc, which load an unpinned CDN
    // script on the origin that keeps the API key.
    const docs = t.$('se-server-docs');
    assert.equal(docs.getAttribute('href'), '/openapi.json');
    assert.equal(docs.getAttribute('target'), '_blank');
    assert.equal(docs.getAttribute('rel'), 'noopener');
    assert.match(textOf(docs), /^API schema \(JSON\) \(opens in a new tab\)$/);
    assert.equal(t.root.querySelectorAll('a[href="/docs"], a[href="/redoc"], a[href^="/docs#"], a[href^="/docs?"]').length, 0);
    const check = t.$('se-server-check');
    t.env.click(check);
    assert.equal(check.getAttribute('aria-busy'), 'true');
    await settle(t.env);
    assert.equal(t.env.fetch.callsTo('GET /health').length, 1);
    assert.equal(textOf(t.$('se-server-version')), 'v0.9.1');
    assert.equal(textOf(t.$('se-about-revision')), 'Revision f00ba12');
    assert.equal(check.hasAttribute('aria-busy'), false);
    assert.equal(announced(t), 'Server checked: Connected');
    t.app.set({ connection: { ...t.app.get().connection, state: 'offline' } });
    await settle(t.env);
    assert.equal(textOf(t.$('se-server-state')), "Can't reach the server");
  });

  it('Over plain HTTP the server section says the microphone needs HTTPS', async () => {
    t = await mountSettings({ env: { secure: false, url: 'http://192.168.1.20:8100/web' } });
    assert.equal(textOf(t.$('se-server-secure')), 'No · The microphone needs HTTPS');
    assert.equal(textOf(t.$('se-server-origin')), 'http://192.168.1.20:8100');
  });

  it('[SE-06] History shows the server settings by name and a link to History (where Clear all lives), and no controls', async () => {
    t = await mountSettings();
    const section = t.$('se-history-title').closest('section');
    assert.match(textOf(section), /OS_HISTORY_ENABLED/);
    assert.match(textOf(section), /OS_HISTORY_MAX_ENTRIES/);
    assert.equal(section.querySelectorAll('input, select, textarea, button').length, 0, 'no toggles for settings only the server can change');
    const link = t.$('se-history-link');
    assert.equal(link.getAttribute('href'), '#history');
    assert.equal(textOf(link), 'Manage history');
  });

  it('Settings is tabs: General first with Appearance, Playback, History and Shortcuts; each tab shows only its own panel', async () => {
    t = await mountSettings();
    const { TABS, TAB_OF, SECTIONS, tabPath } = await load('views/settings/logic.js');
    await asAdmin(t);
    const options = t.$('se-sub').querySelectorAll('.seg__opt').filter((o) => !o.hidden);
    assert.equal(t.$('se-sub').getAttribute('role'), 'radiogroup');
    assert.equal(t.$('se-sub').getAttribute('aria-labelledby'), 'se-title');
    assert.deepEqual(options.map((o) => o.textContent.trim()), ['General', 'Account', 'AI assistant', 'Users', 'Server']);
    assert.equal(checked(t.root, 'se-sub'), 'general');
    assert.deepEqual(TABS.map((tab) => t.$(`se-panel-${tab}`).hidden), [false, true, true, true, true]);
    const titles = (tab) => t.$(`se-panel-${tab}`).querySelectorAll('.se-section__title').map((h) => h.textContent.trim());
    assert.deepEqual(titles('general'), ['Appearance', 'Playback', 'History', 'Shortcuts']);
    assert.deepEqual(titles('account'), ['Account']);
    assert.deepEqual(titles('assistant'), ['AI assistant']);
    assert.deepEqual(titles('users'), ['Users']);
    assert.deepEqual(titles('server'), ['Server', 'HTTPS certificate', 'Developer', 'About']);
    assert.deepEqual(SECTIONS.map((name) => TAB_OF[name]).filter((tab, i, all) => all.indexOf(tab) === i), [...TABS], 'the sections are grouped in tab order');
    for (const tab of TABS) {
      t.ctl.show({ ...t.route, sub: tab === 'general' ? '' : tab }, { focus: 'keep' });
      assert.equal(checked(t.root, 'se-sub'), tab);
      assert.deepEqual(TABS.filter((name) => !t.$(`se-panel-${name}`).hidden), [tab], `${tab}: one panel shows`);
      assert.equal(t.ctl.state.tab, tab);
    }
    assert.equal(tabPath('general'), 'settings');
    assert.equal(tabPath('server'), 'settings/server');
    assert.equal(tabPath('nope'), 'settings');
  });

  for (const tab of ['account', 'users']) {
    it(`Opening #settings/${tab} before the account is known opens that tab once it is`, async () => {
      const me = { user: { id: 1, username: 'boss', role: 'admin' }, via: 'session', must_change_password: false };
      t = await bootShell({ env: { url: `http://127.0.0.1:8100/web#settings/${tab}` }, routes: { 'GET /api/auth/me': () => delay(50, () => json(200, me)) } });
      await settle(t.env, 200);
      await settle(t.env, 200);
      assert.equal(t.env.location.hash, `#settings/${tab}`);
      assert.equal(t.$(`se-panel-${tab}`).hidden, false);
      assert.equal(t.$('se-panel-general').hidden, true);
    });
  }

  it("A member's #settings/users opens General at #settings once the account is known", async () => {
    const me = { user: { id: 2, username: 'kim', role: 'member' }, via: 'session', must_change_password: false };
    t = await bootShell({ env: { url: 'http://127.0.0.1:8100/web#settings/users' }, routes: { 'GET /api/auth/me': () => delay(50, () => json(200, me)) } });
    await settle(t.env, 200);
    await settle(t.env, 200);
    assert.equal(t.env.location.hash, '#settings');
    assert.equal(t.$('se-panel-general').hidden, false);
    assert.equal(t.$('se-panel-users').hidden, true);
  });

  it('Choosing a tab loads nothing again: the open view has its panels', async () => {
    t = await bootShell({ routes: { 'GET /api/auth/me': () => json(200, { user: { id: 1, username: 'boss', role: 'admin' }, via: 'session', must_change_password: false }) } });
    await settle(t.env, 5);
    await settle(t.env, 5);
    const before = t.env.fetch.calls.length;
    const input = t.$('se-sub').querySelectorAll('input[name="se-sub"]').find((i) => i.value === 'server');
    input.checked = true;
    input.dispatchEvent(new t.env.window.Event('change', { bubbles: true }));
    await settle(t.env, 5);
    assert.equal(t.env.location.hash, '#settings/server');
    assert.equal(t.env.fetch.calls.length, before);
  });

  it('Choosing a tab goes to its address (#settings/account) and back to #settings for General, and focus stays on the tab', async () => {
    t = await bootShell({ routes: { 'GET /api/auth/me': () => json(200, { user: { id: 1, username: 'boss', role: 'admin' }, via: 'session', must_change_password: false }) } });
    await settle(t.env, 5);
    const pick = async (value) => {
      const input = t.$('se-sub').querySelectorAll('input[name="se-sub"]').find((i) => i.value === value);
      input.focus();
      input.checked = true;
      input.dispatchEvent(new t.env.window.Event('change', { bubbles: true }));
      await settle(t.env, 5);
      return input;
    };
    assert.equal(t.$('se-panel-general').hidden, false);
    const server = await pick('server');
    assert.equal(t.env.location.hash, '#settings/server');
    assert.equal(t.$('se-panel-server').hidden, false);
    assert.equal(t.$('se-panel-general').hidden, true);
    assert.equal(t.doc.activeElement, server, 'focus stays on the tab');
    await pick('general');
    assert.equal(t.env.location.hash, '#settings');
    assert.equal(t.$('se-panel-general').hidden, false);
  });

  it('A tab the account does not have opens General: a member has no AI assistant and no Users, signed out no Account', async () => {
    t = await mountSettings({ tab: 'users' });
    assert.equal(t.ctl.state.tab, 'general', 'signed out: Users is not theirs');
    assert.equal(t.$('se-panel-general').hidden, false);
    assert.equal(t.$('se-tab-account').hidden, true);
    t.app.set({ account: { checked: true, user: { id: 2, username: 'mia', role: 'member' }, mustChange: false } });
    await settle(t.env);
    assert.deepEqual(t.$('se-sub').querySelectorAll('.seg__opt').filter((o) => !o.hidden).map((o) => o.textContent.trim()), ['General', 'Account', 'Server']);
    t.ctl.show({ ...t.route, sub: 'assistant' }, { focus: 'keep' });
    assert.equal(t.ctl.state.tab, 'general');
    t.ctl.show({ ...t.route, sub: 'account' }, { focus: 'keep' });
    assert.equal(t.ctl.state.tab, 'account');
    // Signing out while on Account: the tab goes, and General shows.
    t.app.set({ account: { checked: true, user: null, mustChange: false } });
    await settle(t.env);
    assert.equal(t.$('se-panel-account').hidden, true);
    assert.equal(t.$('se-panel-general').hidden, false);
  });

  it('The screenshot hook ?shot=server opens the Server tab at the Server section', async () => {
    t = await mountSettings({ shot: 'server' });
    assert.equal(t.doc.activeElement, t.$('se-server-title'));
    assert.equal(t.$('se-panel-server').hidden, false);
    assert.equal(checked(t.root, 'se-sub'), 'server');
  });

  it('every control has a name and a type; the live regions are the Account, Users and certificate lines and the AI assistant\'s four status lines', async () => {
    t = await mountSettings();
    assertAccessibleNames(t.root);
    const regions = t.root.querySelectorAll('[role="status"], [role="alert"], [aria-live]').map((el) => el.id);
    // The AI assistant's are its Assistants, Connection, Test and Save lines.
    // This server has no /api/assistant, which the section says in a plain note, not a live region.
    assert.deepEqual(regions, ['se-account-status', 'se-ai-assts-status', 'se-ai-conn-status', 'se-ai-test-status', 'se-ai-status', 'se-users-status', 'se-cert-status']);
  });
});
