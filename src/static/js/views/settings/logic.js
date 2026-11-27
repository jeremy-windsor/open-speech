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

/** The in-page sections, in order (their h2 ids are se-<name>-title). */
export const SECTIONS = Object.freeze(['appearance', 'playback', 'account', 'users', 'server', 'assistant', 'history', 'shortcuts', 'developer', 'about']);
