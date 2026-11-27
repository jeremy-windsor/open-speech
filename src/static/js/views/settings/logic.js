/**
 * Settings: the pure parts. No DOM, no storage, no requests.
 * @module views/settings/logic
 */
import { READING_DEFAULTS } from '../../core/prefs.js';

/** Reading speeds (the Reader's speed sheet uses the same range and presets). */
export const MIN_SPEED = 0.5;
export const MAX_SPEED = 3.5;
export const SPEED_STEP = 0.05;
export const SPEED_PRESETS = Object.freeze([0.75, 1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3]);

/** A speed rounded to 0.05 within 0.5–3.5; null for anything that isn't a number. */
export function clampSpeed(value) {
  const n = Number(value);
  if (value === null || value === undefined || value === '' || !Number.isFinite(n)) return null;
  const rounded = Math.round(n / SPEED_STEP) * SPEED_STEP;
  return Number(Math.min(MAX_SPEED, Math.max(MIN_SPEED, rounded)).toFixed(2));
}

/** The stored default reading speed (KEYS.readerSpeed): a missing or out-of-range value reads as 1. */
export function storedSpeed(text) {
  const n = Number(text);
  if (text === null || text === undefined || text === '' || !Number.isFinite(n) || n < MIN_SPEED || n > MAX_SPEED) return 1;
  return clampSpeed(n);
}

/** The preset index for a speed, or -1 between presets (no chip is checked then). */
export function presetIndex(speed) {
  return SPEED_PRESETS.indexOf(clampSpeed(speed));
}

/** Reading text sizes in px for data-rd-size 0…6. */
export const READING_SIZES = Object.freeze([15, 17, 19, 20, 22, 25, 28]);
const FACE_WORDS = { serif: 'Serif', sans: 'Sans', legible: 'Legible' };
const MEASURE_WORDS = { narrow: 'Narrow width', medium: 'Medium width', wide: 'Wide width' };
const PAPER_WORDS = { auto: 'Match app', paper: 'Paper', sepia: 'Sepia', night: 'Night', dusk: 'Dusk' };

/**
 * PURE: the reading-appearance summary, e.g. "Serif · 19 px · Medium width · Match app". With no size of
 * its own the Reader uses 19 px below 960 px and 20 px from 960 px.
 * @param {object} reading prefs.getReading()
 * @param {{desktop?: boolean}} [options]
 */
export function readingSummary(reading, { desktop = false } = {}) {
  const r = { ...READING_DEFAULTS, ...(reading || {}) };
  const step = Number.isInteger(r.size) && r.size >= 0 && r.size < READING_SIZES.length ? r.size : (desktop ? 3 : 2);
  return [FACE_WORDS[r.face] || FACE_WORDS.serif, `${READING_SIZES[step]} px`, MEASURE_WORDS[r.measure] || MEASURE_WORDS.medium, PAPER_WORDS[r.paper] || PAPER_WORDS.auto].join(' · ');
}

/** The connection state in words (the status sheet uses the same words). */
export const STATE_WORDS = Object.freeze({
  connecting: 'Connecting…', online: 'Connected', offline: "Can't reach the server", unauthorized: 'Signed out', locked: 'Locked out',
});

/** The tabs, in order: '#settings' is General, the others '#settings/<tab>'. */
export const TABS = Object.freeze(['general', 'account', 'assistant', 'users', 'server']);

/** Each section's tab, in page order (the sections' h2 ids are se-<name>-title). */
export const TAB_OF = Object.freeze({
  appearance: 'general', playback: 'general', history: 'general', shortcuts: 'general',
  account: 'account', assistant: 'assistant', users: 'users',
  server: 'server', certificate: 'server', developer: 'server', about: 'server',
});
export const SECTIONS = Object.freeze(Object.keys(TAB_OF));

/** PURE: the route path of a tab ('settings' for General). */
export function tabPath(tab) {
  return tab && tab !== 'general' && TABS.includes(tab) ? `settings/${tab}` : 'settings';
}

/**
 * PURE: the certificate's lines for Settings › Server, from GET /api/server/certificate.
 * @param {object|null} view
 * @returns {{source: string, names: string, issuer: string, expires: string, print: string, warning: string}}
 */
export function certificateLines(view) {
  const cert = view && view.certificate;
  const sources = { generated: 'Self-signed, made by this server', uploaded: 'Uploaded here', env: "Set in the server's .env" };
  const problem = String((view && view.problem) || '');
  if (!cert) return { source: (view && sources[view.source]) || '', names: '', issuer: '', expires: '', print: '', warning: problem };
  const day = (iso) => {
    const date = new Date(iso);
    return Number.isNaN(date.getTime()) ? '' : date.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
  };
  const left = Number(cert.days_left);
  const expires = cert.expired
    ? `Expired on ${day(cert.not_after)}`
    : `${day(cert.not_after)} (${left <= 0 ? 'today' : left === 1 ? 'in 1 day' : `in ${left} days`})`;
  const warnings = problem ? [problem] : [];
  if (cert.expired) warnings.push('This certificate has expired: browsers and apps refuse it.');
  else if (left <= 14) warnings.push('This certificate expires soon.');
  if (cert.covers_this_address === false) warnings.push("It isn't for the address you opened this page with, so your browser shows a warning for it.");
  return {
    source: sources[view.source] || '',
    names: (cert.names || []).join(', '),
    issuer: cert.self_signed ? 'Itself (self-signed)' : String(cert.issuer || ''),
    expires,
    print: String(cert.fingerprint_sha256 || ''),
    warning: warnings.join(' '),
  };
}
