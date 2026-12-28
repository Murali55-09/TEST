import { describe, expect, it } from 'vitest';
import {
  KeystrokeFeatureExtractor,
  classifyTypingPattern,
  resolveConfig,
  type KeystrokeEvent,
  type TypingFeatureVector,
} from '../src/index';
import {
  generateBurstStream,
  generateErraticStream,
  generateFatiguedStream,
  generateHesitantStream,
  generateSteadyStream,
  generateSyntheticBotStream,
} from './helpers';

function extractLatest(events: KeystrokeEvent[], windowSize = 30): TypingFeatureVector | null {
  const extractor = new KeystrokeFeatureExtractor(
    resolveConfig({
      windowSize,
      minKeysForAnalysis: 8,
      pauseThresholdMs: 600,
      maxFlightMs: 5000,
    }),
  );
  for (const event of events) {
    extractor.processEvent(event);
  }
  return extractor.extractLatestVector();
}

describe('classifyTypingPattern', () => {
  it('returns insufficient_data when features are null or below minKeysForAnalysis', () => {
    const nullResult = classifyTypingPattern(null, 8);
    expect(nullResult.pattern).toBe('insufficient_data');
    expect(nullResult.confidence).toBe(0);
    expect(nullResult.botProbability).toBe(0);
    expect(nullResult.humanScore).toBe(0);
    expect(nullResult.reasons).toContain('insufficient_keystrokes');

    const smallEvents = generateSteadyStream({ keyCount: 6, seed: 10 });
    const smallVec = extractLatest(smallEvents);
    expect(smallVec).toBeNull();

    // Also verify explicit keyCount < minKeysForAnalysis check
    const rawVec = extractLatest(generateSteadyStream({ keyCount: 10, seed: 10 }), 10)!;
    const belowThreshold = classifyTypingPattern(rawVec, 15);
    expect(belowThreshold.pattern).toBe('insufficient_data');
  });

  it('classifies balanced natural human typing as steady', () => {
    const vec = extractLatest(generateSteadyStream({ keyCount: 35, seed: 303 }));
    const res = classifyTypingPattern(vec);

    expect(res.pattern).toBe('steady');
    expect(res.humanScore).toBeGreaterThan(0.75);
    expect(res.botProbability).toBeLessThan(0.25);
    expect(res.confidence).toBeGreaterThan(0.35);
    expect(res.reasons).toContain('balanced_cadence');
  });

  it('classifies clustered fast typing with inter-burst pauses as burst', () => {
    const vec = extractLatest(generateBurstStream({ keyCount: 35, seed: 404 }));
    const res = classifyTypingPattern(vec);

    expect(res.pattern).toBe('burst');
    expect(res.humanScore).toBeGreaterThan(0.7);
    expect(res.botProbability).toBeLessThan(0.3);
    expect(res.reasons).toContain('high_burstiness');
  });

  it('classifies slow typing with frequent long pauses as hesitant', () => {
    const vec = extractLatest(generateHesitantStream({ keyCount: 35, seed: 505 }));
    const res = classifyTypingPattern(vec);

    expect(res.pattern).toBe('hesitant');
    expect(res.humanScore).toBeGreaterThan(0.7);
    expect(res.botProbability).toBeLessThan(0.3);
    expect(res.reasons).toContain('elevated_pause_ratio');
  });

  it('classifies high-backspace, high-variance typing as erratic', () => {
    const vec = extractLatest(generateErraticStream({ keyCount: 35, seed: 606 }));
    const res = classifyTypingPattern(vec);

    expect(res.pattern).toBe('erratic');
    expect(res.humanScore).toBeGreaterThan(0.7);
    expect(res.botProbability).toBeLessThan(0.3);
    expect(res.reasons).toContain('elevated_backspace_rate');
  });

  it('classifies prolonged-dwell, slowed-flight typing as fatigued', () => {
    const vec = extractLatest(generateFatiguedStream({ keyCount: 35, seed: 707 }));
    const res = classifyTypingPattern(vec);

    expect(res.pattern).toBe('fatigued');
    expect(res.humanScore).toBeGreaterThan(0.7);
    expect(res.botProbability).toBeLessThan(0.3);
    expect(res.reasons).toContain('elevated_dwell_duration');
  });

  it('detects robotic fixed-cadence macro input as synthetic_bot', () => {
    const vec = extractLatest(
      generateSyntheticBotStream({ keyCount: 35, dwellMs: 45, ddMs: 110 }),
    );
    const res = classifyTypingPattern(vec);

    expect(res.pattern).toBe('synthetic_bot');
    expect(res.botProbability).toBeGreaterThan(0.85);
    expect(res.humanScore).toBeLessThan(0.15);
    expect(res.confidence).toBe(res.botProbability);
    expect(res.scores.synthetic_bot).toBe(res.botProbability);
    expect(res.reasons).toContain('abnormally_low_timing_entropy');
    expect(res.reasons).toContain('near_zero_dwell_variance');
    expect(res.reasons).toContain('near_zero_flight_variance');
  });
});
