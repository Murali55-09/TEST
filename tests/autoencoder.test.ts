import { describe, expect, it } from 'vitest';
import {
  FEATURE_NAMES,
  KeystrokeFeatureExtractor,
  TypingAutoencoder,
  resolveConfig,
  type KeystrokeEvent,
} from '../src/index';
import { generateUserAStream, generateUserBStream } from './helpers';

function extractWindows(events: KeystrokeEvent[]): number[][] {
  const extractor = new KeystrokeFeatureExtractor(
    resolveConfig({ windowSize: 20, windowStride: 5, minKeysForAnalysis: 8 }),
  );
  for (const event of events) {
    extractor.processEvent(event);
  }
  return extractor.extractSlidingWindows().map((w) => w.vector);
}

describe('TypingAutoencoder', () => {
  it('trains deterministically with a fixed seed and reduces reconstruction loss', () => {
    const userAVectors = extractWindows(generateUserAStream({ keyCount: 90, seed: 111 }));
    expect(userAVectors.length).toBeGreaterThanOrEqual(8);

    const ae1 = new TypingAutoencoder({
      inputSize: FEATURE_NAMES.length,
      hiddenSize: 10,
      bottleneckSize: 4,
      learningRate: 0.02,
      seed: 42,
    });
    const ae2 = new TypingAutoencoder({
      inputSize: FEATURE_NAMES.length,
      hiddenSize: 10,
      bottleneckSize: 4,
      learningRate: 0.02,
      seed: 42,
    });

    const loss1 = ae1.fit(userAVectors, 50);
    const loss2 = ae2.fit(userAVectors, 50);

    expect(loss1.initialLoss).toBeGreaterThan(0);
    expect(loss1.finalLoss).toBeLessThan(loss1.initialLoss);
    expect(loss1.initialLoss).toBeCloseTo(loss2.initialLoss, 12);
    expect(loss1.finalLoss).toBeCloseTo(loss2.finalLoss, 12);

    const score1 = ae1.anomalyScore(userAVectors[0]);
    const score2 = ae2.anomalyScore(userAVectors[0]);
    expect(score1.rawError).toBe(score2.rawError);
    expect(score1.anomalyScore).toBe(score2.anomalyScore);
  });

  it('produces low anomaly scores on in-distribution user vectors and high scores on out-of-distribution vectors', () => {
    const trainVectors = extractWindows(generateUserAStream({ keyCount: 110, seed: 101 }));
    const inDistVectors = extractWindows(generateUserAStream({ keyCount: 60, seed: 109 }));
    const outDistVectors = extractWindows(generateUserBStream({ keyCount: 60, seed: 202 }));

    const ae = new TypingAutoencoder({
      inputSize: FEATURE_NAMES.length,
      hiddenSize: 10,
      bottleneckSize: 4,
      learningRate: 0.02,
      seed: 42,
    });
    ae.fit(trainVectors, 60);

    const avgInScore =
      inDistVectors.reduce((sum, vec) => sum + ae.anomalyScore(vec).anomalyScore, 0) /
      inDistVectors.length;
    const avgOutScore =
      outDistVectors.reduce((sum, vec) => sum + ae.anomalyScore(vec).anomalyScore, 0) /
      outDistVectors.length;

    const avgInError =
      inDistVectors.reduce((sum, vec) => sum + ae.anomalyScore(vec).rawError, 0) /
      inDistVectors.length;
    const avgOutError =
      outDistVectors.reduce((sum, vec) => sum + ae.anomalyScore(vec).rawError, 0) /
      outDistVectors.length;

    expect(avgInScore).toBeLessThan(0.35);
    expect(avgOutScore).toBeGreaterThan(0.8);
    expect(avgOutError).toBeGreaterThan(avgInError * 3);
  });

  it('handles single-vector edge case without NaN or zero-std division errors', () => {
    const singleVector = extractWindows(generateUserAStream({ keyCount: 25, seed: 55 }))[0];
    expect(singleVector).toHaveLength(FEATURE_NAMES.length);

    const ae = new TypingAutoencoder({ inputSize: FEATURE_NAMES.length, seed: 7 });
    const { initialLoss, finalLoss } = ae.fit([singleVector], 30);

    expect(Number.isFinite(initialLoss)).toBe(true);
    expect(Number.isFinite(finalLoss)).toBe(true);
    expect(finalLoss).toBeLessThanOrEqual(initialLoss);

    const sameResult = ae.anomalyScore(singleVector);
    expect(Number.isFinite(sameResult.rawError)).toBe(true);
    expect(Number.isFinite(sameResult.anomalyScore)).toBe(true);
    expect(sameResult.anomalyScore).toBeLessThan(0.3);

    const shiftedVector = singleVector.map((v, idx) => (idx < 9 ? v * 3 + 50 : v));
    const oodResult = ae.anomalyScore(shiftedVector);
    expect(Number.isFinite(oodResult.rawError)).toBe(true);
    expect(oodResult.anomalyScore).toBeGreaterThan(sameResult.anomalyScore);
  });

  it('preserves identical reconstruction errors and anomaly scores across toSnapshot() / fromSnapshot()', () => {
    const trainVectors = extractWindows(generateUserAStream({ keyCount: 90, seed: 12 }));
    const testUserB = extractWindows(generateUserBStream({ keyCount: 40, seed: 34 }));

    const ae = new TypingAutoencoder({
      inputSize: FEATURE_NAMES.length,
      hiddenSize: 10,
      bottleneckSize: 4,
      learningRate: 0.02,
      seed: 99,
    });
    ae.fit(trainVectors, 40);

    const snapshot = ae.toSnapshot();
    const restored = TypingAutoencoder.fromSnapshot(JSON.parse(JSON.stringify(snapshot)));

    for (const vec of [...trainVectors.slice(0, 3), ...testUserB.slice(0, 3)]) {
      expect(restored.reconstructionError(vec)).toBe(ae.reconstructionError(vec));
      expect(restored.anomalyScore(vec)).toEqual(ae.anomalyScore(vec));
    }
  });
});
