import { createSeededRng, type KeystrokeEvent } from '../src/index';

export interface StreamGeneratorOptions {
  keyCount?: number;
  startTime?: number;
  seed?: number;
  phrase?: string;
}

const DEFAULT_PHRASE = 'the quick brown fox jumps over the lazy dog ';

function charToKeyEventMeta(ch: string): { key: string; code: string } {
  if (ch === ' ') {
    return { key: ' ', code: 'Space' };
  }
  if (ch === '\b') {
    return { key: 'Backspace', code: 'Backspace' };
  }
  if (ch === '\n') {
    return { key: 'Enter', code: 'Enter' };
  }
  if (/^[a-z]$/i.test(ch)) {
    return { key: ch, code: `Key${ch.toUpperCase()}` };
  }
  if (/^[0-9]$/.test(ch)) {
    return { key: ch, code: `Digit${ch}` };
  }
  return { key: ch, code: 'Other' };
}

function gaussianLike(rng: () => number): number {
  // Sum of 3 uniforms shifted to zero mean, approx std ~ 0.5
  return (rng() + rng() + rng() - 1.5) * 1.15;
}

function clampMin(val: number, min: number): number {
  return val < min ? min : val;
}

function buildSortedEvents(
  entries: Array<{ key: string; code: string; downTime: number; upTime: number }>,
): KeystrokeEvent[] {
  const events: KeystrokeEvent[] = [];
  for (let i = 0; i < entries.length; i++) {
    const e = entries[i];
    events.push({
      key: e.key,
      code: e.code,
      type: 'keydown',
      timestamp: e.downTime,
      repeat: false,
    });
    events.push({
      key: e.key,
      code: e.code,
      type: 'keyup',
      timestamp: e.upTime,
      repeat: false,
    });
  }

  events.sort((a, b) => {
    if (a.timestamp !== b.timestamp) {
      return a.timestamp - b.timestamp;
    }
    if (a.type === b.type) {
      return 0;
    }
    return a.type === 'keydown' ? -1 : 1;
  });

  return events;
}

function pickKeyFromPhrase(phrase: string, index: number): { key: string; code: string } {
  const ch = phrase[index % phrase.length];
  return charToKeyEventMeta(ch);
}

/**
 * User A: fast typist with frequent overlapping key rollover (udMs < 0) and short dwells.
 */
export function generateUserAStream(options: StreamGeneratorOptions = {}): KeystrokeEvent[] {
  const keyCount = options.keyCount ?? 80;
  const startTime = options.startTime ?? 1000;
  const seed = options.seed ?? 101;
  const phrase = options.phrase ?? DEFAULT_PHRASE;
  const rng = createSeededRng(seed);

  const entries: Array<{ key: string; code: string; downTime: number; upTime: number }> = [];
  let downTime = startTime;

  for (let i = 0; i < keyCount; i++) {
    const { key, code } = pickKeyFromPhrase(phrase, i);
    const dwell = clampMin(88 + gaussianLike(rng) * 14, 45);
    entries.push({ key, code, downTime, upTime: downTime + dwell });

    // DD ~ 105ms with 88ms dwell produces frequent negative UD (rollover)
    const dd = clampMin(105 + gaussianLike(rng) * 24, 55);
    downTime += dd;
  }

  return buildSortedEvents(entries);
}

/**
 * User B: noticeably slower typist with long dwells, wide flight gaps, and near-zero rollover.
 */
export function generateUserBStream(options: StreamGeneratorOptions = {}): KeystrokeEvent[] {
  const keyCount = options.keyCount ?? 80;
  const startTime = options.startTime ?? 1000;
  const seed = options.seed ?? 202;
  const phrase = options.phrase ?? DEFAULT_PHRASE;
  const rng = createSeededRng(seed);

  const entries: Array<{ key: string; code: string; downTime: number; upTime: number }> = [];
  let downTime = startTime;

  for (let i = 0; i < keyCount; i++) {
    const { key, code } = pickKeyFromPhrase(phrase, i);
    const dwell = clampMin(175 + gaussianLike(rng) * 26, 95);
    entries.push({ key, code, downTime, upTime: downTime + dwell });

    const dd = clampMin(315 + gaussianLike(rng) * 55, dwell + 40);
    downTime += dd;
  }

  return buildSortedEvents(entries);
}

/**
 * Steady human typist: balanced cadence (~65 WPM), low pause ratio, minimal errors.
 */
export function generateSteadyStream(options: StreamGeneratorOptions = {}): KeystrokeEvent[] {
  const keyCount = options.keyCount ?? 40;
  const startTime = options.startTime ?? 1000;
  const seed = options.seed ?? 303;
  const phrase = options.phrase ?? DEFAULT_PHRASE;
  const rng = createSeededRng(seed);

  const entries: Array<{ key: string; code: string; downTime: number; upTime: number }> = [];
  let downTime = startTime;

  for (let i = 0; i < keyCount; i++) {
    const { key, code } = pickKeyFromPhrase(phrase, i);
    const dwell = clampMin(100 + gaussianLike(rng) * 22, 50);
    entries.push({ key, code, downTime, upTime: downTime + dwell });

    const dd = clampMin(185 + gaussianLike(rng) * 46, 95);
    downTime += dd;
  }

  return buildSortedEvents(entries);
}

/**
 * Burst typist: rapid rollover clusters separated by deliberate inter-burst pauses.
 */
export function generateBurstStream(options: StreamGeneratorOptions = {}): KeystrokeEvent[] {
  const keyCount = options.keyCount ?? 40;
  const startTime = options.startTime ?? 1000;
  const seed = options.seed ?? 404;
  const phrase = options.phrase ?? DEFAULT_PHRASE;
  const rng = createSeededRng(seed);

  const entries: Array<{ key: string; code: string; downTime: number; upTime: number }> = [];
  let downTime = startTime;

  for (let i = 0; i < keyCount; i++) {
    const { key, code } = pickKeyFromPhrase(phrase, i);
    const dwell = clampMin(92 + gaussianLike(rng) * 16, 48);
    entries.push({ key, code, downTime, upTime: downTime + dwell });

    const isBurstEnd = (i + 1) % 7 === 0;
    const dd = isBurstEnd
      ? clampMin(1500 + gaussianLike(rng) * 220, 950)
      : clampMin(75 + gaussianLike(rng) * 14, 45);
    downTime += dd;
  }

  return buildSortedEvents(entries);
}

/**
 * Hesitant typist: normal key dwell, frequent >600ms pauses, low WPM, zero rollover.
 */
export function generateHesitantStream(options: StreamGeneratorOptions = {}): KeystrokeEvent[] {
  const keyCount = options.keyCount ?? 40;
  const startTime = options.startTime ?? 1000;
  const seed = options.seed ?? 505;
  const phrase = options.phrase ?? DEFAULT_PHRASE;
  const rng = createSeededRng(seed);

  const entries: Array<{ key: string; code: string; downTime: number; upTime: number }> = [];
  let downTime = startTime;

  for (let i = 0; i < keyCount; i++) {
    const { key, code } = pickKeyFromPhrase(phrase, i);
    const dwell = clampMin(105 + gaussianLike(rng) * 20, 60);
    entries.push({ key, code, downTime, upTime: downTime + dwell });

    const isPause = i % 2 === 1;
    const dd = isPause
      ? clampMin(880 + gaussianLike(rng) * 180, 650)
      : clampMin(320 + gaussianLike(rng) * 55, dwell + 60);
    downTime += dd;
  }

  return buildSortedEvents(entries);
}

/**
 * Erratic typist: high backspace rate and extreme dwell/flight variance.
 */
export function generateErraticStream(options: StreamGeneratorOptions = {}): KeystrokeEvent[] {
  const keyCount = options.keyCount ?? 40;
  const startTime = options.startTime ?? 1000;
  const seed = options.seed ?? 606;
  const phrase = options.phrase ?? DEFAULT_PHRASE;
  const rng = createSeededRng(seed);

  const entries: Array<{ key: string; code: string; downTime: number; upTime: number }> = [];
  let downTime = startTime;

  for (let i = 0; i < keyCount; i++) {
    const isBackspace = i % 4 === 2;
    const { key, code } = isBackspace
      ? { key: 'Backspace', code: 'Backspace' }
      : pickKeyFromPhrase(phrase, i);

    const dwell = i % 2 === 0
      ? clampMin(55 + rng() * 25, 35)
      : clampMin(175 + rng() * 45, 130);
    entries.push({ key, code, downTime, upTime: downTime + dwell });

    const dd = i % 3 === 0
      ? clampMin(75 + rng() * 35, 50)
      : clampMin(480 + rng() * 140, 320);
    downTime += dd;
  }

  return buildSortedEvents(entries);
}

/**
 * Fatigued typist: prolonged key dwells (>180ms), slowed flight cadence, mild strain.
 */
export function generateFatiguedStream(options: StreamGeneratorOptions = {}): KeystrokeEvent[] {
  const keyCount = options.keyCount ?? 40;
  const startTime = options.startTime ?? 1000;
  const seed = options.seed ?? 707;
  const phrase = options.phrase ?? DEFAULT_PHRASE;
  const rng = createSeededRng(seed);

  const entries: Array<{ key: string; code: string; downTime: number; upTime: number }> = [];
  let downTime = startTime;

  for (let i = 0; i < keyCount; i++) {
    const isBackspace = i % 11 === 5;
    const { key, code } = isBackspace
      ? { key: 'Backspace', code: 'Backspace' }
      : pickKeyFromPhrase(phrase, i);

    const dwell = clampMin(195 + gaussianLike(rng) * 32, 145);
    entries.push({ key, code, downTime, upTime: downTime + dwell });

    const isMildPause = i % 6 === 4;
    const dd = isMildPause
      ? clampMin(660 + gaussianLike(rng) * 80, 560)
      : clampMin(355 + gaussianLike(rng) * 65, dwell + 55);
    downTime += dd;
  }

  return buildSortedEvents(entries);
}

/**
 * Synthetic/macro bot: ultra-uniform fixed dwell and fixed inter-key interval, zero rollover.
 */
export function generateSyntheticBotStream(
  options: StreamGeneratorOptions & { dwellMs?: number; ddMs?: number } = {},
): KeystrokeEvent[] {
  const keyCount = options.keyCount ?? 40;
  const startTime = options.startTime ?? 1000;
  const phrase = options.phrase ?? DEFAULT_PHRASE;
  const dwellMs = options.dwellMs ?? 45;
  const ddMs = options.ddMs ?? 110;

  const entries: Array<{ key: string; code: string; downTime: number; upTime: number }> = [];
  let downTime = startTime;

  for (let i = 0; i < keyCount; i++) {
    const { key, code } = pickKeyFromPhrase(phrase, i);
    entries.push({ key, code, downTime, upTime: downTime + dwellMs });
    downTime += ddMs;
  }

  return buildSortedEvents(entries);
}
