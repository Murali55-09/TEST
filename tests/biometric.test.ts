import { describe, expect, it } from 'vitest';
import {
  BiometricProfiler,
  KeystrokeFeatureExtractor,
  resolveConfig,
  type KeystrokeEvent,
  type TypingFeatureVector,
} from '../src/index';
import { generateUserAStream, generateUserBStream } from './helpers';

function extractFeatureWindows(events: KeystrokeEvent[]): TypingFeatureVector[] {
  const extractor = new KeystrokeFeatureExtractor(
    resolveConfig({ windowSize: 20, windowStride: 5, minKeysForAnalysis: 8 }),
  );
  for (const event of events) {
    extractor.processEvent(event);
  }
  return extractor.extractSlidingWindows();
}

describe('BiometricProfiler', () => {
  it('enrolls a user and strongly separates genuine user from impostor', () => {
    const profiler = new BiometricProfiler();
    const userAEnroll = extractFeatureWindows(generateUserAStream({ keyCount: 90, seed: 101 }));
    const userAGenuine = extractFeatureWindows(generateUserAStream({ keyCount: 35, seed: 105 }));
    const userBImpostor = extractFeatureWindows(generateUserBStream({ keyCount: 35, seed: 205 }));

    const profile = profiler.enrollSamples('alice', userAEnroll);
    expect(profile.userId).toBe('alice');
    expect(profile.sampleCount).toBe(userAEnroll.length);
    expect(profiler.hasUser('alice')).toBe(true);
    expect(profiler.listUsers()).toEqual(['alice']);

    const genuineScore = profiler.score('alice', userAGenuine[0])!;
    const impostorScore = profiler.score('alice', userBImpostor[0])!;

    expect(genuineScore).not.toBeNull();
    expect(impostorScore).not.toBeNull();
    expect(genuineScore.matchScore).toBeGreaterThan(0.75);
    expect(impostorScore.matchScore).toBeLessThan(0.45);
    expect(genuineScore.matchScore - impostorScore.matchScore).toBeGreaterThan(0.35);
    expect(impostorScore.statisticalDistance).toBeGreaterThan(genuineScore.statisticalDistance);
  });

  it('incrementally updates profile statistics via updateAdaptive', () => {
    const profiler = new BiometricProfiler();
    const initialWindows = extractFeatureWindows(generateUserAStream({ keyCount: 50, seed: 10 }));
    const extraWindow = extractFeatureWindows(generateUserAStream({ keyCount: 25, seed: 11 }))[0];

    profiler.enrollSamples('alice', initialWindows);
    const before = profiler.getProfile('alice')!;
    expect(before.sampleCount).toBe(initialWindows.length);

    profiler.updateAdaptive('alice', extraWindow);
    const after = profiler.getProfile('alice')!;
    expect(after.sampleCount).toBe(initialWindows.length + 1);
    expect(after.mean).not.toEqual(before.mean);

    expect(() => profiler.updateAdaptive('unknown-user', extraWindow)).toThrow();
  });

  it('removes enrolled users cleanly and returns null when scoring removed/unenrolled users', () => {
    const profiler = new BiometricProfiler();
    const windows = extractFeatureWindows(generateUserAStream({ keyCount: 40, seed: 22 }));
    profiler.enrollSamples('bob', windows);

    expect(profiler.hasUser('bob')).toBe(true);
    expect(profiler.removeUser('bob')).toBe(true);
    expect(profiler.removeUser('bob')).toBe(false);
    expect(profiler.hasUser('bob')).toBe(false);
    expect(profiler.getProfile('bob')).toBeNull();
    expect(profiler.score('bob', windows[0])).toBeNull();
  });

  it('preserves exact scoring across exportProfiles() / importProfiles() round-trip', () => {
    const profiler = new BiometricProfiler();
    const userAWindows = extractFeatureWindows(generateUserAStream({ keyCount: 80, seed: 101 }));
    const userBWindows = extractFeatureWindows(generateUserBStream({ keyCount: 80, seed: 202 }));

    profiler.enrollSamples('alice', userAWindows);
    profiler.enrollSamples('bob', userBWindows);

    const exported = JSON.parse(JSON.stringify(profiler.exportProfiles()));

    const restored = new BiometricProfiler();
    restored.importProfiles(exported);

    expect(restored.listUsers().sort()).toEqual(['alice', 'bob']);

    const probeA = extractFeatureWindows(generateUserAStream({ keyCount: 30, seed: 199 }))[0];
    const probeB = extractFeatureWindows(generateUserBStream({ keyCount: 30, seed: 299 }))[0];

    expect(restored.score('alice', probeA)).toEqual(profiler.score('alice', probeA));
    expect(restored.score('alice', probeB)).toEqual(profiler.score('alice', probeB));
    expect(restored.score('bob', probeB)).toEqual(profiler.score('bob', probeB));
  });
});
