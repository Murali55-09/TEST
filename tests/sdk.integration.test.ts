import { describe, expect, it } from 'vitest';
import {
  TypingPatternAI,
  attachKeyboardListener,
  fromKeyboardEvent,
  type EventTargetLike,
  type PatternAnalysisResult,
} from '../src/index';
import {
  generateSteadyStream,
  generateSyntheticBotStream,
  generateUserAStream,
  generateUserBStream,
} from './helpers';

class MockEventTarget implements EventTargetLike {
  private listeners = new Map<string, Set<(event: unknown) => void>>();

  addEventListener(type: string, listener: (event: unknown) => void): void {
    let bucket = this.listeners.get(type);
    if (!bucket) {
      bucket = new Set();
      this.listeners.set(type, bucket);
    }
    bucket.add(listener);
  }

  removeEventListener(type: string, listener: (event: unknown) => void): void {
    this.listeners.get(type)?.delete(listener);
  }

  dispatch(type: string, event: unknown): void {
    const bucket = this.listeners.get(type);
    if (!bucket) {
      return;
    }
    for (const listener of bucket) {
      listener(event);
    }
  }

  listenerCount(type: string): number {
    return this.listeners.get(type)?.size ?? 0;
  }
}

describe('TypingPatternAI integration', () => {
  it('supports enroll -> verify (genuine vs impostor) -> analyzePattern -> resetSession', () => {
    const ai = new TypingPatternAI({
      windowSize: 20,
      windowStride: 5,
      minKeysForAnalysis: 8,
      autoencoderEpochs: 50,
      seed: 42,
    });

    const enrollEvents = generateUserAStream({ keyCount: 90, seed: 101 });
    const enrollment = ai.enroll('user-a', { events: enrollEvents });

    expect(enrollment.userId).toBe('user-a');
    expect(enrollment.windowCount).toBeGreaterThanOrEqual(8);
    expect(enrollment.sampleCount).toBe(enrollment.windowCount);
    expect(enrollment.trainingLoss).not.toBeNull();
    expect(enrollment.trainingLoss!.finalLoss).toBeLessThan(
      enrollment.trainingLoss!.initialLoss,
    );
    expect(ai.getActiveUser()).toBe('user-a');

    // Genuine user session
    const genuineEvents = generateUserAStream({ keyCount: 30, seed: 107 });
    const genuineAnalysis = ai.ingestBatch(genuineEvents);
    expect(genuineAnalysis.verification).not.toBeNull();
    expect(genuineAnalysis.verification!.isMatch).toBe(true);
    expect(genuineAnalysis.verification!.status).toBe('verified');
    expect(genuineAnalysis.verification!.matchScore).toBeGreaterThan(0.65);

    const genuineVerify = ai.verify('user-a');
    expect(genuineVerify.isMatch).toBe(true);
    expect(genuineVerify.status).toBe('verified');

    // resetSession clears buffered samples without deleting enrolled user
    ai.resetSession();
    expect(ai.listUsers()).toEqual(['user-a']);
    const emptyAnalysis = ai.analyzePattern('user-a');
    expect(emptyAnalysis.sampleKeyCount).toBe(0);
    expect(emptyAnalysis.features).toBeNull();
    expect(emptyAnalysis.classification.pattern).toBe('insufficient_data');
    expect(emptyAnalysis.verification?.status).toBe('uncertain');

    // Impostor user session
    const impostorEvents = generateUserBStream({ keyCount: 30, seed: 207 });
    const impostorAnalysis = ai.ingestBatch(impostorEvents);
    expect(impostorAnalysis.verification).not.toBeNull();
    expect(impostorAnalysis.verification!.isMatch).toBe(false);
    expect(impostorAnalysis.verification!.status).toBe('anomaly');
    expect(impostorAnalysis.verification!.anomalyScore).toBeGreaterThan(0.55);
  });

  it('fires onPattern on stride boundaries and onAnomaly on impostor / bot anomalies', () => {
    const ai = new TypingPatternAI({
      windowSize: 20,
      windowStride: 5,
      minKeysForAnalysis: 8,
      autoencoderEpochs: 45,
      seed: 42,
    });
    ai.enroll('user-a', { events: generateUserAStream({ keyCount: 90, seed: 101 }) });

    const patternResults: PatternAnalysisResult[] = [];
    const anomalyResults: PatternAnalysisResult[] = [];

    const unsubPattern = ai.onPattern((res) => patternResults.push(res));
    const unsubAnomaly = ai.onAnomaly((res) => anomalyResults.push(res));

    // Genuine user stream (20 keys -> fires at 8, 13, 18)
    for (const ev of generateUserAStream({ keyCount: 20, seed: 112 })) {
      ai.recordEvent(ev);
    }
    expect(patternResults).toHaveLength(3);
    expect(anomalyResults).toHaveLength(0);

    // Switch to synthetic bot stream -> triggers anomaly alerts
    ai.resetSession();
    const botEvents = generateSyntheticBotStream({ keyCount: 20, dwellMs: 45, ddMs: 110 });
    for (const ev of botEvents) {
      ai.recordEvent(ev);
    }

    expect(patternResults.length).toBeGreaterThan(3);
    expect(anomalyResults.length).toBeGreaterThan(0);
    expect(anomalyResults[anomalyResults.length - 1].classification.pattern).toBe('synthetic_bot');

    // Unsubscribe stops further callbacks
    const prevPatternCount = patternResults.length;
    const prevAnomalyCount = anomalyResults.length;
    unsubPattern();
    unsubAnomaly();

    ai.resetSession();
    for (const ev of generateSteadyStream({ keyCount: 20, seed: 303 })) {
      ai.recordEvent(ev);
    }
    expect(patternResults).toHaveLength(prevPatternCount);
    expect(anomalyResults).toHaveLength(prevAnomalyCount);
  });

  it('preserves exact verification across exportJSON() / importJSON() and stores zero raw text in privacyMode', () => {
    const ai = new TypingPatternAI({
      privacyMode: true,
      privacySalt: 'strict-privacy-salt',
      windowSize: 16,
      windowStride: 4,
      minKeysForAnalysis: 8,
      autoencoderEpochs: 40,
      seed: 42,
    });

    const sensitivePhrase = 'mySecretPasswordXYZ123 ';
    const enrollEvents = generateUserAStream({
      keyCount: 72,
      seed: 101,
      phrase: sensitivePhrase,
    });
    ai.enroll('alice', { events: enrollEvents });

    const json = ai.exportJSON();

    // Ensure raw characters / secret text never appear in exported JSON
    expect(json).not.toContain('mySecretPasswordXYZ123');
    expect(json).not.toContain('alpha:s');
    expect(json).not.toContain('alpha:p');
    expect(json).not.toContain('alpha:x');
    expect(json).not.toContain('digit:1');

    const probeGenuine = generateUserAStream({
      keyCount: 24,
      seed: 120,
      phrase: sensitivePhrase,
    });
    const probeImpostor = generateUserBStream({
      keyCount: 24,
      seed: 220,
      phrase: sensitivePhrase,
    });

    ai.ingestBatch(probeGenuine);
    const originalGenuine = ai.verify('alice');
    ai.resetSession();
    ai.ingestBatch(probeImpostor);
    const originalImpostor = ai.verify('alice');

    // Restore into a fresh instance
    const restoredAi = new TypingPatternAI({
      privacyMode: true,
      privacySalt: 'strict-privacy-salt',
      windowSize: 16,
      windowStride: 4,
      minKeysForAnalysis: 8,
      autoencoderEpochs: 40,
      seed: 42,
    });
    restoredAi.importJSON(json);
    expect(restoredAi.listUsers()).toEqual(['alice']);

    restoredAi.ingestBatch(probeGenuine);
    const restoredGenuine = restoredAi.verify('alice');
    restoredAi.resetSession();
    restoredAi.ingestBatch(probeImpostor);
    const restoredImpostor = restoredAi.verify('alice');

    expect(restoredGenuine).toEqual(originalGenuine);
    expect(restoredImpostor).toEqual(originalImpostor);
    expect(restoredGenuine.isMatch).toBe(true);
    expect(restoredImpostor.isMatch).toBe(false);
  });

  it('adapts keyboard events via fromKeyboardEvent and attachKeyboardListener without DOM dependencies', () => {
    expect(fromKeyboardEvent({ key: 'a', type: 'keypress', timeStamp: 100 })).toBeNull();
    expect(fromKeyboardEvent({ key: '', type: 'keydown', timeStamp: 100 })).toBeNull();

    const converted = fromKeyboardEvent(
      { key: 'a', code: 'KeyA', type: 'keydown', repeat: false },
      () => 1234,
    );
    expect(converted).toEqual({
      key: 'a',
      code: 'KeyA',
      type: 'keydown',
      timestamp: 1234,
      repeat: false,
    });

    const target = new MockEventTarget();
    const ai = new TypingPatternAI({ minKeysForAnalysis: 8, windowSize: 12, windowStride: 4 });
    const received: PatternAnalysisResult[] = [];

    const unsubscribe = attachKeyboardListener(ai, target, {
      onAnalysis: (res) => received.push(res),
    });

    expect(target.listenerCount('keydown')).toBe(1);
    expect(target.listenerCount('keyup')).toBe(1);

    const events = generateSteadyStream({ keyCount: 16, seed: 333 });
    for (const ev of events) {
      target.dispatch(ev.type, {
        key: ev.key,
        code: ev.code,
        type: ev.type,
        timeStamp: ev.timestamp,
        repeat: ev.repeat,
      });
    }

    // 16 keys with minKeysForAnalysis=8, stride=4 -> callbacks at 8, 12, 16
    expect(received).toHaveLength(3);
    expect(received[2].classification.pattern).not.toBe('insufficient_data');

    unsubscribe();
    expect(target.listenerCount('keydown')).toBe(0);
    expect(target.listenerCount('keyup')).toBe(0);

    // Further events after unsubscribe must not reach the engine
    const countBefore = ai.analyzePattern().sampleKeyCount;
    for (const ev of generateSteadyStream({ keyCount: 8, startTime: 20000, seed: 444 })) {
      target.dispatch(ev.type, {
        key: ev.key,
        code: ev.code,
        type: ev.type,
        timeStamp: ev.timestamp,
      });
    }
    expect(ai.analyzePattern().sampleKeyCount).toBe(countBefore);
    expect(received).toHaveLength(3);
  });
});
