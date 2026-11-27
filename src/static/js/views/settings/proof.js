/**
 * Proving it is you in Settings (a change after 15 minutes; setting up, adding to or turning off two-step sign-in):
 * the password, and with two-step sign-in on a second step: your passkey where this page can use one, else a code
 * from the authenticator app or a recovery code in one field.
 * @module views/settings/proof
 */
import { post } from '../../core/api.js';
import { confirm, prompt } from '../../core/dialogs.js';
import * as passkeys from '../../core/passkeys.js';
import { sixDigits } from '../../shell/signin.js';

/** PURE: the second step a typed answer is: 6 digits are a code, anything else a recovery code. */
export function codeProof(text) {
  const digits = sixDigits(text);
  return digits ? { code: digits } : { recovery_code: String(text || '').trim() };
}

/** PURE: the methods a refusal (403 second_step_required) lists. */
export function methodsOf(error) {
  const methods = error && error.body && error.body.error && error.body.error.methods;
  return Array.isArray(methods) ? methods : [];
}

/**
 * Ask for a second step.
 * @param {string[]} methods 'totp', 'passkey', 'recovery'
 * @returns {Promise<object|null>} {code}, {recovery_code} or {passkey}; null when the listener cancelled
 * @throws {Error} the passkey's refusal, in words
 */
export async function askSecondStep(methods) {
  const list = Array.isArray(methods) ? methods : [];
  const codes = list.includes('totp') || list.includes('recovery');
  if (list.includes('passkey') && passkeys.support().available) {
    const usePasskey = !codes || await confirm({
      title: 'Confirm it is you', message: 'Use your passkey, or enter a code instead.',
      confirmLabel: 'Use passkey', cancelLabel: 'Enter a code',
    });
    if (usePasskey) {
      const options = await post('/api/auth/passkeys/assert-options');
      try {
        return { passkey: await passkeys.get(options) };
      } catch (error) {
        throw new Error(passkeys.failureText(error));
      }
    }
  }
  if (!codes) return null;
  const typed = await prompt({
    title: 'Enter a code',
    label: list.includes('totp') ? 'Code from your authenticator app, or a recovery code' : 'A recovery code',
    confirmLabel: 'Continue', maxLength: 32,
  });
  return typed === null ? null : codeProof(typed);
}

/**
 * Ask for the password and send it; when the server wants a second step too (403 second_step_required), ask for
 * that and send both.
 * @param {(proof: object) => Promise<*>} send posts {password} or {password, code|recovery_code|passkey}
 * @param {{title: string, confirmLabel?: string, hint?: string}} copy the password prompt's words
 * @returns {Promise<*>} send's answer, or null when the listener cancelled
 */
export async function withProof(send, { title, confirmLabel = 'Continue', hint = '' }) {
  const password = await prompt({ title, label: 'Password', secret: true, confirmLabel, maxLength: 128, hint });
  if (password === null) return null;
  try {
    return await send({ password });
  } catch (error) {
    if (!error || error.code !== 'second_step_required') throw error;
    const proof = await askSecondStep(methodsOf(error));
    if (!proof) return null;
    return send({ ...proof, password });
  }
}
