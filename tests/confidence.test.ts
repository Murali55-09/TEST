import { describe, expect, it } from 'vitest';
import {
  AnswerSessionTracker,
  TypingPatternAI,
  assessAnswerConfidence,
  type KeystrokeEvent,
} from '../src/index';
import {
  generateSteadyStream,
  generateSyntheticBotStream,
  generateUserBStream,
} from './helpers';

function buildEventsFromSpecs(
  specs: Array<{ key: string; code?: string; downTime: number; dwellMs: number }>,
): KeystrokeEvent[] {
  const events: KeystrokeEvent[] = [];
  for (const s of specs) {
    events.push({
      key: s.key,
      code: s.code,
      type: 'keydown',
      timestamp: s.downTime,
      repeat: false,
    });
    events.push({
      key: s.key,
      code: s.code,
      type: 'keyup',
      timestamp: s.downTime + s.dwellMs,
      repeat: false,
    });
  }
  return events.sort(
    (a, b) => a.timestamp - b.timestamp || (a.type === 'keydown' ? -1 : 1),
  );
}

function generateConfidentAnswerStream(startTime = 1800): KeystrokeEvent[] {
  const text = 'Paris is the capital of France';
  const specs: Array<{ key: string; code?: string; downTime: number; dwellMs: number }> = [];
  let t = startTime;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    const dwellMs = 82 + ((i * 7) % 24); // natural 82-105ms dwell
    specs.push({
      key: ch,
      code: ch === ' ' ? 'Space' : `Key${ch.toUpperCase()}`,
      downTime: t,
      dwellMs,
    });
    // DD slightly below or around dwell produces fluid rollover (~100-130ms DD)
    t += 95 + ((i * 11) % 35);
  }
  return buildEventsFromSpecs(specs);
}

function generateNervousAnswerStream(startTime = 6500): KeystrokeEvent[] {
  const specs: Array<{ key: string; code?: string; downTime: number; dwellMs: number }> = [];
  let t = startTime;
  const sequence = [
    ...'maybe it is ',
    'Backspace',
    'Backspace',
    'Backspace',
    'Backspace',
    'ArrowLeft',
    'ArrowLeft',
    ...'no wait ',
    'Backspace',
    'Backspace',
    'Backspace',
    ...'unsure',
  ];

  for (let i = 0; i < sequence.length; i++) {
    const key = sequence[i];
    const isBs = key === 'Backspace';
    const isNav = key === 'ArrowLeft';
    const dwellMs = isBs ? 190 : 175 + ((i * 19) % 75);
    specs.push({
      key,
      code: isBs ? 'Backspace' : isNav ? 'ArrowLeft' : key === ' ' ? 'Space' : `Key${key.toUpperCase()}`,
      downTime: t,
      dwellMs,
    });

    if (i === 5 || i === 18) {
      t += 1650; // deep mid-answer pause
    } else if (i === 15 || i === 29) {
      t += 1350; // post-deletion pause
    } else if (isBs) {
      t += 220;
    } else if (i > sequence.length / 2) {
      t += 480 + ((i * 31) % 180); // decelerating second half
    } else {
      t += 280 + ((i * 17) % 120);
    }
  }
  return buildEventsFromSpecs(specs);
}

describe('AnswerSessionTracker', () => {
  it('tracks TTFK, backspace bursts, navigation edits, tiered pauses, tempo drift, and pre-submit delay without storing raw text', () => {
    const tracker = new AnswerSessionTracker();
    tracker.startAnswer(1000);

    const events = buildEventsFromSpecs([
      { key: 's', code: 'KeyS', downTime: 3200, dwellMs: 90 }, // TTFK = 2200ms
      { key: 'e', code: 'KeyE', downTime: 3350, dwellMs: 90 }, // dd = 150
      { key: 'c', code: 'KeyC', downTime: 4100, dwellMs: 90 }, // dd = 750 (short pause)
      { key: 'Backspace', code: 'Backspace', downTime: 4300, dwellMs: 100 }, // bs run 1
      { key: 'Backspace', code: 'Backspace', downTime: 4450, dwellMs: 100 }, // bs run 2
      { key: 'Backspace', code: 'Backspace', downTime: 4600, dwellMs: 100 }, // bs run 3 (burst!)
      { key: 'ArrowLeft', code: 'ArrowLeft', downTime: 6100, dwellMs: 80 }, // dd = 1500 (deep + post-deletion pause)
      { key: 'r', code: 'KeyR', downTime: 6600, dwellMs: 90 }, // dd = 500
    ]);

    for (const ev of events) {
      tracker.processEvent(ev);
    }

    const metrics = tracker.getMetrics(9100); // last keyup = 6690 -> preSubmit = 2410ms
    expect(metrics.totalKeydowns).toBe(8);
    expect(metrics.timeToFirstKeyMs).toBe(2200);
    expect(metrics.preSubmitDelayMs).toBe(2410);
    expect(metrics.backspaceBurstCount).toBe(1);
    expect(metrics.maxBackspaceBurst).toBe(3);
    expect(metrics.navigationEditCount).toBe(1);
    expect(metrics.shortPauseCount).toBe(1);
    expect(metrics.deepPauseCount).toBe(1);
    expect(metrics.postDeletionPauseCount).toBe(1);
    expect(metrics.maxPauseMs).toBe(1500);
    expect(metrics.tempoDriftRatio).toBeGreaterThan(1.2);

    // Ensure no raw characters leaked
    const serialized = JSON.stringify(metrics);
    expect(serialized).not.toContain('"s"');
    expect(serialized).not.toContain('"e"');
    expect(serialized).not.toContain('"r"');
  });
});

describe('assessAnswerConfidence & TypingPatternAI integration', () => {
  it('returns insufficient_data when fewer than minKeysForConfidence are recorded', () => {
    const res = assessAnswerConfidence(null, { config: { minKeysForConfidence: 8 } });
    expect(res.label).toBe('insufficient_data');
    expect(res.confidenceScore).toBe(0);
    expect(res.nervousnessScore).toBe(0);
    expect(res.reasons).toContain('insufficient_keystrokes');
  });

  it('classifies fluid quick answers as confident and heavily revised/paused answers as nervous', () => {
    const ai = new TypingPatternAI({ minKeysForAnalysis: 8, windowSize: 30 });

    // Confident answer: shown at 1000, starts typing at 1800, submits quickly
    ai.startAnswer(1000);
    const confidentEvents = generateConfidentAnswerStream(1800);
    for (const ev of confidentEvents) {
      ai.recordEvent(ev);
    }
    const lastConfidentUp = confidentEvents[confidentEvents.length - 1].timestamp;
    const confidentRes = ai.finishAnswer(undefined, lastConfidentUp + 600);
    expect(confidentRes.label).toBe('confident');
    expect(confidentRes.confidenceScore).toBeGreaterThan(0.65);
    expect(confidentRes.calibrated).toBe(false);
    expect(confidentRes.botWarning).toBe(false);

    // Nervous answer: shown at 1000, 5.5s TTFK, deep pauses, backspace bursts, arrow edits, 4s pre-submit wait
    ai.startAnswer(1000);
    const nervousEvents = generateNervousAnswerStream(6500);
    for (const ev of nervousEvents) {
      ai.recordEvent(ev);
    }
    const lastNervousUp = nervousEvents[nervousEvents.length - 1].timestamp;
    const nervousRes = ai.finishAnswer(undefined, lastNervousUp + 4200);
    expect(nervousRes.label).toBe('nervous');
    expect(nervousRes.nervousnessScore).toBeGreaterThanOrEqual(0.68);
    expect(nervousRes.reasons).toContain('elevated_thinking_latency');
    expect(nervousRes.reasons).toContain('multiple_backspace_bursts');
    expect(nervousRes.reasons).toContain('pre_submit_hesitation');
  });

  it('calibrates a naturally slow typist against their own calm baseline', () => {
    const ai = new TypingPatternAI({ minKeysForAnalysis: 8, windowSize: 25, seed: 42 });

    // Enroll naturally slow typist (User B: ~175ms dwell, ~315ms DD)
    ai.enroll('slow-user', { events: generateUserBStream({ keyCount: 80, seed: 202 }) });

    // Same slow typist answering calmly at their normal rhythm
    ai.startAnswer(1000);
    const calmSlowEvents = generateUserBStream({ keyCount: 28, startTime: 2000, seed: 209 });
    for (const ev of calmSlowEvents) {
      ai.recordEvent(ev);
    }
    const calmRes = ai.finishAnswer('slow-user', calmSlowEvents[calmSlowEvents.length - 1].timestamp + 700);
    expect(calmRes.calibrated).toBe(true);
    expect(['confident', 'neutral']).toContain(calmRes.label);
    expect(calmRes.subScores.baselineShift).toBeLessThan(0.3);

    // Same slow typist now hesitating/revising heavily
    ai.startAnswer(1000);
    const stressedEvents = generateNervousAnswerStream(6200);
    for (const ev of stressedEvents) {
      ai.recordEvent(ev);
    }
    const stressedRes = ai.finishAnswer(
      'slow-user',
      stressedEvents[stressedEvents.length - 1].timestamp + 3800,
    );
    expect(stressedRes.calibrated).toBe(true);
    expect(stressedRes.nervousnessScore).toBeGreaterThan(calmRes.nervousnessScore + 0.3);
    expect(['hesitant', 'nervous']).toContain(stressedRes.label);
  });

  it('flags synthetic macro bot input with botWarning', () => {
    const ai = new TypingPatternAI({ minKeysForAnalysis: 8, windowSize: 20 });
    ai.startAnswer(1000);
    const botEvents = generateSyntheticBotStream({ keyCount: 24, startTime: 1200, dwellMs: 45, ddMs: 110 });
    for (const ev of botEvents) {
      ai.recordEvent(ev);
    }
    const res = ai.finishAnswer(undefined, botEvents[botEvents.length - 1].timestamp + 200);
    expect(res.botWarning).toBe(true);
    expect(res.reasons).toContain('synthetic_bot_warning');
  });

  it('resets answer tracking cleanly on resetSession()', () => {
    const ai = new TypingPatternAI({ minKeysForAnalysis: 8, windowSize: 20 });
    ai.startAnswer(1000);
    for (const ev of generateSteadyStream({ keyCount: 16, startTime: 2500 })) {
      ai.recordEvent(ev);
    }
    expect(ai.assessConfidence().label).not.toBe('insufficient_data');

    ai.resetSession();
    const afterReset = ai.assessConfidence();
    expect(afterReset.label).toBe('insufficient_data');
    expect(afterReset.sessionMetrics.totalKeydowns).toBe(0);
    expect(afterReset.sessionMetrics.timeToFirstKeyMs).toBeNull();
  });
});
