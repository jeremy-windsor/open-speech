/**
 * Passkeys (WebAuthn) as the second step of signing in: whether this page can use them, and
 * navigator.credentials.create() and get() with the server's options as JSON (base64url) in and the credential as
 * JSON out. Browsers offer passkeys only on this server's host name with a trusted certificate: not on an IP
 * address, and not on a page with a certificate warning, where they refuse with a SecurityError.
 * @module core/passkeys
 */

export const NEEDS_HOST_NAME = "Passkeys need this server's host name with a trusted certificate (such as speech.example.com). Browsers don't offer them on an IP address or a page with a certificate warning.";
export const NOT_IN_THIS_BROWSER = "This browser can't use passkeys.";

/** PURE: whether a page's host name is an IP address (IPv4, or IPv6 in brackets or not). */
export function isIpAddress(hostname) {
  const name = String(hostname || '').replace(/^\[|\]$/g, '');
  return /^\d{1,3}(\.\d{1,3}){3}$/.test(name) || name.includes(':');
}

/**
 * Whether this page can use passkeys.
 * @returns {{available: boolean, reason: string}}
 */
export function support() {
  const hostname = typeof location !== 'undefined' ? location.hostname : '';
  if (typeof isSecureContext !== 'undefined' && !isSecureContext) return { available: false, reason: NEEDS_HOST_NAME };
  if (isIpAddress(hostname)) return { available: false, reason: NEEDS_HOST_NAME };
  const api = typeof navigator !== 'undefined' && navigator.credentials;
  if (typeof PublicKeyCredential === 'undefined' || !api || typeof api.get !== 'function') {
    return { available: false, reason: NOT_IN_THIS_BROWSER };
  }
  return { available: true, reason: '' };
}

/** PURE: base64url text as bytes. */
export function fromBase64url(text) {
  const base64 = String(text || '').replace(/-/g, '+').replace(/_/g, '/');
  const binary = atob(base64 + '='.repeat((4 - (base64.length % 4)) % 4));
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes.buffer;
}

/** PURE: bytes as base64url text without padding. */
export function toBase64url(buffer) {
  const bytes = buffer instanceof ArrayBuffer ? new Uint8Array(buffer) : new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  let binary = '';
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

const descriptors = (list) => (Array.isArray(list) ? list : []).map((d) => ({ ...d, id: fromBase64url(d.id) }));

/** PURE: the server's registration options with their byte fields as bytes. */
export function creationOptions(json) {
  return {
    ...json,
    challenge: fromBase64url(json.challenge),
    user: { ...json.user, id: fromBase64url(json.user.id) },
    excludeCredentials: descriptors(json.excludeCredentials),
  };
}

/** PURE: the server's sign-in options with their byte fields as bytes. */
export function requestOptions(json) {
  return { ...json, challenge: fromBase64url(json.challenge), allowCredentials: descriptors(json.allowCredentials) };
}

/** PURE: a PublicKeyCredential as the JSON the server reads. */
export function credentialJson(credential) {
  const r = credential.response;
  const response = { clientDataJSON: toBase64url(r.clientDataJSON) };
  if (r.attestationObject) response.attestationObject = toBase64url(r.attestationObject);
  if (r.authenticatorData) response.authenticatorData = toBase64url(r.authenticatorData);
  if (r.signature) response.signature = toBase64url(r.signature);
  if (r.userHandle) response.userHandle = toBase64url(r.userHandle);
  if (typeof r.getTransports === 'function') response.transports = r.getTransports();
  const json = { id: credential.id, rawId: toBase64url(credential.rawId), type: credential.type, response };
  if (credential.authenticatorAttachment) json.authenticatorAttachment = credential.authenticatorAttachment;
  return json;
}

/** Make a passkey with the server's registration options; the credential as JSON. */
export async function create(options) {
  return credentialJson(await navigator.credentials.create({ publicKey: creationOptions(options) }));
}

/** Prove it is you with a passkey for the server's options; the credential as JSON. */
export async function get(options) {
  return credentialJson(await navigator.credentials.get({ publicKey: requestOptions(options) }));
}

/** PURE: what to tell the listener when the browser refused a passkey request. */
export function failureText(error) {
  const name = error && error.name;
  if (name === 'NotAllowedError' || name === 'AbortError') return 'The passkey request was canceled or timed out.';
  if (name === 'SecurityError') return NEEDS_HOST_NAME;
  if (name === 'InvalidStateError') return 'That passkey is added already.';
  if (name === 'NotSupportedError') return NOT_IN_THIS_BROWSER;
  return (error && error.message) || "The passkey didn't answer.";
}
