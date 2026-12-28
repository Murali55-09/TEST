import type { KeystrokeEvent, PatternAnalysisResult } from '../types';
import type { TypingPatternAI } from './TypingPatternAI';

/**
 * Minimal structural interface compatible with native DOM KeyboardEvent,
 * React SyntheticEvent, Vue keyboard events, and headless Node event mocks.
 */
export interface KeyboardEventLike {
  key: string;
  code?: string;
  type: string;
  timeStamp?: number;
  repeat?: boolean;
}

/**
 * Minimal structural EventTarget interface compatible with Window, Document,
 * HTMLElement, EventTarget, and custom headless emitters.
 */
export interface EventTargetLike {
  addEventListener(
    type: string,
    listener: (event: unknown) => void,
    options?: boolean | { passive?: boolean; capture?: boolean },
  ): void;
  removeEventListener(
    type: string,
    listener: (event: unknown) => void,
    options?: boolean | { passive?: boolean; capture?: boolean },
  ): void;
}

export interface KeyboardAdapterOptions {
  passive?: boolean;
  onAnalysis?: (result: PatternAnalysisResult) => void;
  now?: () => number;
}

/**
 * Convert a standard DOM/React/Vue or synthetic keyboard event into a headless
 * `KeystrokeEvent`, or return `null` if the event is not a valid keydown/keyup.
 */
export function fromKeyboardEvent(
  event: KeyboardEventLike,
  nowFn?: () => number,
): KeystrokeEvent | null {
  if (!event || (event.type !== 'keydown' && event.type !== 'keyup')) {
    return null;
  }
  if (typeof event.key !== 'string' || event.key.length === 0) {
    return null;
  }

  const timestamp =
    typeof event.timeStamp === 'number' && Number.isFinite(event.timeStamp) && event.timeStamp > 0
      ? event.timeStamp
      : (nowFn ? nowFn() : Date.now());

  return {
    key: event.key,
    code: event.code,
    type: event.type,
    timestamp,
    repeat: event.repeat,
  };
}

/**
 * Attach headless `keydown` and `keyup` listeners to a target (defaults to
 * `globalThis.window` when available) and forward events to `TypingPatternAI`.
 * Returns an `unsubscribe()` cleanup function. Performs zero UI/DOM rendering.
 */
export function attachKeyboardListener(
  ai: TypingPatternAI,
  target?: EventTargetLike,
  options?: KeyboardAdapterOptions,
): () => void {
  const globalWindow =
    typeof globalThis !== 'undefined' && 'window' in globalThis
      ? (globalThis as unknown as { window?: EventTargetLike }).window
      : undefined;
  const resolvedTarget = target ?? globalWindow;

  if (!resolvedTarget || typeof resolvedTarget.addEventListener !== 'function') {
    throw new Error(
      'No EventTarget available to attach keyboard listeners. Pass an explicit target in non-DOM environments.',
    );
  }

  const listenerOptions = { passive: options?.passive ?? true };

  const handler = (rawEvent: unknown): void => {
    const keystroke = fromKeyboardEvent(rawEvent as KeyboardEventLike, options?.now);
    if (!keystroke) {
      return;
    }
    const result = ai.recordEvent(keystroke);
    if (result !== null && options?.onAnalysis) {
      options.onAnalysis(result);
    }
  };

  resolvedTarget.addEventListener('keydown', handler, listenerOptions);
  resolvedTarget.addEventListener('keyup', handler, listenerOptions);

  return () => {
    resolvedTarget.removeEventListener('keydown', handler, listenerOptions);
    resolvedTarget.removeEventListener('keyup', handler, listenerOptions);
  };
}
