import type { KeyCategory } from '../types';

const MODIFIER_KEYS = new Set([
  'shift',
  'control',
  'ctrl',
  'alt',
  'altgraph',
  'meta',
  'os',
  'super',
  'capslock',
  'numlock',
  'scrolllock',
  'fn',
  'fnlock',
  'hyper',
  'symbol',
]);

const NAVIGATION_KEYS = new Set([
  'arrowup',
  'arrowdown',
  'arrowleft',
  'arrowright',
  'up',
  'down',
  'left',
  'right',
  'home',
  'end',
  'pageup',
  'pagedown',
  'tab',
  'escape',
  'esc',
  'insert',
  'delete',
  'del',
  'clear',
]);

const NAVIGATION_CODES = new Set([
  'ArrowUp',
  'ArrowDown',
  'ArrowLeft',
  'ArrowRight',
  'Home',
  'End',
  'PageUp',
  'PageDown',
  'Tab',
  'Escape',
  'Insert',
  'Delete',
]);

const LETTER_REGEX = /^\p{L}$/u;
const DIGIT_REGEX = /^[0-9]$/;
const PUNCTUATION_REGEX = /^[\p{P}\p{S}]$/u;

function fnv1a32Hex(input: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, '0');
}

function normalizeKeyLabel(key: string, code?: string): string {
  if (key === ' ') {
    return 'space';
  }
  const trimmed = key.trim();
  if (trimmed.length > 0 && trimmed !== 'Unidentified') {
    return trimmed.toLowerCase();
  }
  if (code && code.trim().length > 0) {
    return code.trim().toLowerCase();
  }
  return 'unknown';
}

/**
 * Classifies a keyboard key (and optional physical code) into a coarse KeyCategory.
 */
export function categorizeKey(key: string, code?: string): KeyCategory {
  const lowerKey = key.trim().toLowerCase();

  if (lowerKey === 'backspace' || code === 'Backspace') {
    return 'backspace';
  }

  if (lowerKey === 'enter' || code === 'Enter' || code === 'NumpadEnter') {
    return 'enter';
  }

  if (key === ' ' || lowerKey === 'space' || lowerKey === 'spacebar' || code === 'Space') {
    return 'space';
  }

  if (
    MODIFIER_KEYS.has(lowerKey) ||
    (code !== undefined &&
      (code.startsWith('Shift') ||
        code.startsWith('Control') ||
        code.startsWith('Alt') ||
        code.startsWith('Meta') ||
        code.startsWith('OS')))
  ) {
    return 'modifier';
  }

  if (NAVIGATION_KEYS.has(lowerKey) || (code !== undefined && NAVIGATION_CODES.has(code))) {
    return 'navigation';
  }

  if (LETTER_REGEX.test(key)) {
    return 'alpha';
  }

  if (DIGIT_REGEX.test(key)) {
    return 'digit';
  }

  if (PUNCTUATION_REGEX.test(key)) {
    return 'punctuation';
  }

  if (code !== undefined) {
    if (code.startsWith('Key')) {
      return 'alpha';
    }
    if (/^(Digit[0-9]|Numpad[0-9])$/.test(code)) {
      return 'digit';
    }
  }

  return 'other';
}

/**
 * Produces a privacy-preserving or normalized key identifier along with its KeyCategory.
 * When `privacyMode` is true, raw key text is never stored; instead a salted 32-bit FNV-1a
 * hex digest prefixed with the key category (e.g. `alpha:a1b2c3d4`) is returned.
 */
export function anonymizeKey(
  key: string,
  code: string | undefined,
  privacyMode: boolean,
  salt: string,
): { keyId: string; category: KeyCategory } {
  const category = categorizeKey(key, code);
  const normalizedKey = normalizeKeyLabel(key, code);

  if (privacyMode) {
    const digest = fnv1a32Hex(`${salt}:${category}:${normalizedKey}`);
    return {
      keyId: `${category}:${digest}`,
      category,
    };
  }

  return {
    keyId: `${category}:${normalizedKey}`,
    category,
  };
}

/**
 * Constructs a deterministic digraph identifier from two consecutive key identifiers.
 */
export function buildDigraphId(prevKeyId: string, nextKeyId: string): string {
  return `${prevKeyId}->${nextKeyId}`;
}
