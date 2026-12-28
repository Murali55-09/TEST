import { describe, expect, it } from 'vitest';
import {
  FEATURE_NAMES,
  KeystrokeFeatureExtractor,
  anonymizeKey,
  resolveConfig,
  type KeystrokeEvent,
} from '../src/index';

function feedEvents(extractor: KeystrokeFeatureExtractor, events: KeystrokeEvent[]): void {
  for (const event of events) {
    extractor.processEvent(event);
  }
}

describe('KeystrokeFeatureExtractor', () => {
  it('accurately pairs keydown/keyup events and computes DD, UD, UU, DU metrics', () => {
    const config = resolveConfig({
      minKeysForAnalysis: 3,
      windowSize: 10,
      privacyMode: false,
    });
    const extractor = new KeystrokeFeatureExtractor(config);

    // Key 0 ('a'): down=100, up=180 => dwell=80
    // Key 1 ('b'): down=220, up=320 => dwell=100
    //   DD=120, UD=40, UU=140, DU=220
    // Key 2 ('c'): down=370, up=490 => dwell=120
    //   DD=150, UD=50, UU=170, DU=270
    feedEvents(extractor, [
      { key: 'a', code: 'KeyA', type: 'keydown', timestamp: 100 },
      { key: 'a', code: 'KeyA', type: 'keyup', timestamp: 180 },
      { key: 'b', code: 'KeyB', type: 'keydown', timestamp: 220 },
      { key: 'b', code: 'KeyB', type: 'keyup', timestamp: 320 },
      { key: 'c', code: 'KeyC', type: 'keydown', timestamp: 370 },
      { key: 'c', code: 'KeyC', type: 'keyup', timestamp: 490 },
    ]);

    expect(extractor.getSampleCount()).toBe(3);

    const vec = extractor.extractLatestVector();
    expect(vec).not.toBeNull();
    expect(vec!.vector).toHaveLength(FEATURE_NAMES.length);
    expect(vec!.keyCount).toBe(3);
    expect(vec!.windowStart).toBe(100);
    expect(vec!.windowEnd).toBe(490);

    expect(vec!.metrics.dwellMean).toBeCloseTo(100, 6);
    expect(vec!.metrics.dwellMedian).toBeCloseTo(100, 6);
    expect(vec!.metrics.ddMean).toBeCloseTo(135, 6);
    expect(vec!.metrics.udMean).toBeCloseTo(45, 6);
    expect(vec!.metrics.uuMean).toBeCloseTo(155, 6);
    expect(vec!.metrics.duMean).toBeCloseTo(245, 6);
    expect(vec!.metrics.rolloverRate).toBe(0);
    expect(vec!.digraphStats['alpha:a->alpha:b']).toMatchObject({
      count: 1,
      meanDd: 120,
      meanUd: 40,
    });
    expect(vec!.digraphStats['alpha:b->alpha:c']).toMatchObject({
      count: 1,
      meanDd: 150,
      meanUd: 50,
    });
  });

  it('detects overlapping key rollover (udMs < 0 and rolloverRate > 0) including nested releases', () => {
    const config = resolveConfig({
      minKeysForAnalysis: 3,
      windowSize: 10,
      privacyMode: false,
    });
    const extractor = new KeystrokeFeatureExtractor(config);

    // Key 0 ('a'): down=100, up=250 (dwell=150)
    // Key 1 ('s'): down=170, up=230 (dwell=60) -> released BEFORE 'a'!
    //   a->s: DD=70, UD=170-250=-80 (rollover), UU=-20, DU=130
    // Key 2 ('d'): down=240, up=310 (dwell=70)
    //   s->d: DD=70, UD=240-230=10 (no rollover), UU=80, DU=140
    feedEvents(extractor, [
      { key: 'a', code: 'KeyA', type: 'keydown', timestamp: 100 },
      { key: 's', code: 'KeyS', type: 'keydown', timestamp: 170 },
      { key: 's', code: 'KeyS', type: 'keyup', timestamp: 230 },
      { key: 'd', code: 'KeyD', type: 'keydown', timestamp: 240 },
      { key: 'a', code: 'KeyA', type: 'keyup', timestamp: 250 },
      { key: 'd', code: 'KeyD', type: 'keyup', timestamp: 310 },
    ]);

    expect(extractor.getSampleCount()).toBe(3);
    const vec = extractor.extractLatestVector()!;
    expect(vec.metrics.rolloverRate).toBeCloseTo(0.5, 6);
    expect(vec.metrics.udMean).toBeCloseTo((-80 + 10) / 2, 6);
    expect(vec.digraphStats['alpha:a->alpha:s'].meanUd).toBe(-80);
    expect(vec.digraphStats['alpha:s->alpha:d'].meanUd).toBe(10);
  });

  it('ignores auto-repeat keydown/keyup events', () => {
    const config = resolveConfig({ minKeysForAnalysis: 2, windowSize: 10 });
    const extractor = new KeystrokeFeatureExtractor(config);

    feedEvents(extractor, [
      { key: 'a', code: 'KeyA', type: 'keydown', timestamp: 100, repeat: false },
      { key: 'a', code: 'KeyA', type: 'keydown', timestamp: 250, repeat: true },
      { key: 'a', code: 'KeyA', type: 'keydown', timestamp: 300, repeat: true },
      { key: 'a', code: 'KeyA', type: 'keyup', timestamp: 340, repeat: false },
      { key: 'b', code: 'KeyB', type: 'keydown', timestamp: 440, repeat: false },
      { key: 'b', code: 'KeyB', type: 'keyup', timestamp: 520, repeat: false },
    ]);

    expect(extractor.getSampleCount()).toBe(2);
    const vec = extractor.extractLatestVector()!;
    // Dwell of 'a' must remain 340 - 100 = 240 (not overwritten by repeat keydowns)
    expect(vec.metrics.dwellMean).toBeCloseTo((240 + 80) / 2, 6);
  });

  it('filters out stuck keys exceeding maxDwellMs and non-positive dwells', () => {
    const config = resolveConfig({
      minKeysForAnalysis: 2,
      maxDwellMs: 500,
      windowSize: 10,
    });
    const extractor = new KeystrokeFeatureExtractor(config);

    feedEvents(extractor, [
      { key: 'a', code: 'KeyA', type: 'keydown', timestamp: 100 },
      { key: 'a', code: 'KeyA', type: 'keyup', timestamp: 180 }, // valid (80ms)
      { key: 'b', code: 'KeyB', type: 'keydown', timestamp: 250 },
      { key: 'b', code: 'KeyB', type: 'keyup', timestamp: 1200 }, // stuck (950ms > 500ms) -> filtered
      { key: 'c', code: 'KeyC', type: 'keydown', timestamp: 1300 },
      { key: 'c', code: 'KeyC', type: 'keyup', timestamp: 1300 }, // zero dwell -> filtered
      { key: 'd', code: 'KeyD', type: 'keydown', timestamp: 1400 },
      { key: 'd', code: 'KeyD', type: 'keyup', timestamp: 1500 }, // valid (100ms)
    ]);

    expect(extractor.getSampleCount()).toBe(2);
    const vec = extractor.extractLatestVector()!;
    expect(vec.metrics.dwellMean).toBeCloseTo(90, 6);
  });

  it('tracks pauses > pauseThresholdMs and excludes idle gaps > maxFlightMs from flight metrics', () => {
    const config = resolveConfig({
      minKeysForAnalysis: 4,
      pauseThresholdMs: 500,
      maxFlightMs: 2000,
      windowSize: 10,
      privacyMode: false,
    });
    const extractor = new KeystrokeFeatureExtractor(config);

    feedEvents(extractor, [
      { key: 'a', code: 'KeyA', type: 'keydown', timestamp: 100 },
      { key: 'a', code: 'KeyA', type: 'keyup', timestamp: 180 },
      // DD = 200 (continuous, not pause)
      { key: 'b', code: 'KeyB', type: 'keydown', timestamp: 300 },
      { key: 'b', code: 'KeyB', type: 'keyup', timestamp: 380 },
      // DD = 900 (> pauseThresholdMs 500, <= maxFlightMs 2000) -> pause & valid flight
      { key: 'c', code: 'KeyC', type: 'keydown', timestamp: 1200 },
      { key: 'c', code: 'KeyC', type: 'keyup', timestamp: 1280 },
      // DD = 4000 (> maxFlightMs 2000) -> pause, excluded from flight stats
      { key: 'd', code: 'KeyD', type: 'keydown', timestamp: 5200 },
      { key: 'd', code: 'KeyD', type: 'keyup', timestamp: 5280 },
    ]);

    const vec = extractor.extractLatestVector()!;
    expect(vec.keyCount).toBe(4);
    // 2 out of 3 transitions exceed pauseThresholdMs (900ms and 4000ms)
    expect(vec.metrics.pauseRatio).toBeCloseTo(2 / 3, 6);
    // Flight metrics only average the 2 flights <= maxFlightMs: 200ms and 900ms
    expect(vec.metrics.ddMean).toBeCloseTo((200 + 900) / 2, 6);
    expect(vec.digraphStats['alpha:c->alpha:d']).toBeUndefined();
  });

  it('extracts overlapping sliding windows with configured windowSize and windowStride', () => {
    const config = resolveConfig({
      minKeysForAnalysis: 4,
      windowSize: 6,
      windowStride: 3,
    });
    const extractor = new KeystrokeFeatureExtractor(config);

    const events: KeystrokeEvent[] = [];
    for (let i = 0; i < 12; i++) {
      const down = 1000 + i * 150;
      events.push({ key: 'a', code: 'KeyA', type: 'keydown', timestamp: down });
      events.push({ key: 'a', code: 'KeyA', type: 'keyup', timestamp: down + 80 });
    }
    feedEvents(extractor, events);

    expect(extractor.getSampleCount()).toBe(12);
    const windows = extractor.extractSlidingWindows();
    // Starts at 0, 3, 6 (start=9 would need 15 keys)
    expect(windows).toHaveLength(3);
    expect(windows[0].windowStart).toBe(1000);
    expect(windows[1].windowStart).toBe(1450);
    expect(windows[2].windowStart).toBe(1900);
    for (const w of windows) {
      expect(w.keyCount).toBe(6);
    }

    extractor.reset();
    expect(extractor.getSampleCount()).toBe(0);
    expect(extractor.extractLatestVector()).toBeNull();
    expect(extractor.extractSlidingWindows()).toEqual([]);
  });

  it('never leaks raw letters in keyId or digraphStats when privacyMode is true', () => {
    const secretChars = ['s', 'e', 'c', 'r', 'e', 't', 'p', 'w'];
    const events: KeystrokeEvent[] = secretChars.flatMap((ch, idx) => {
      const down = 500 + idx * 140;
      return [
        { key: ch, code: `Key${ch.toUpperCase()}`, type: 'keydown' as const, timestamp: down },
        { key: ch, code: `Key${ch.toUpperCase()}`, type: 'keyup' as const, timestamp: down + 75 },
      ];
    });

    const privateExtractor = new KeystrokeFeatureExtractor(
      resolveConfig({ privacyMode: true, privacySalt: 'unit-test-salt', minKeysForAnalysis: 4, windowSize: 8 }),
    );
    feedEvents(privateExtractor, events);
    const privateVec = privateExtractor.extractLatestVector()!;
    const privateKeys = Object.keys(privateVec.digraphStats);

    expect(privateKeys.length).toBeGreaterThan(0);
    for (const digraph of privateKeys) {
      expect(digraph).toMatch(/^alpha:[0-9a-f]{8}->alpha:[0-9a-f]{8}$/);
    }
    const serialized = JSON.stringify(privateVec);
    for (const ch of ['s', 'c', 'r', 'w']) {
      expect(serialized).not.toContain(`alpha:${ch}`);
    }

    const anonA = anonymizeKey('z', 'KeyZ', true, 'salt-1');
    const anonB = anonymizeKey('z', 'KeyZ', true, 'salt-2');
    expect(anonA.category).toBe('alpha');
    expect(anonA.keyId).not.toContain(':z');
    expect(anonA.keyId).not.toBe(anonB.keyId);

    const openExtractor = new KeystrokeFeatureExtractor(
      resolveConfig({ privacyMode: false, minKeysForAnalysis: 4, windowSize: 8 }),
    );
    feedEvents(openExtractor, events);
    const openVec = openExtractor.extractLatestVector()!;
    expect(openVec.digraphStats['alpha:s->alpha:e']).toBeDefined();
  });
});
