import type {
  DigraphAggregate,
  DwellSample,
  FlightSample,
  KeyCategory,
  KeystrokeEvent,
  ResolvedTypingPatternAIConfig,
  TypingFeatureVector,
  TypingMetricsSummary,
} from '../types';
import { anonymizeKey, buildDigraphId } from './privacy';
import { computeBurstiness, mean, median, shannonTimingEntropy, stdDev } from './statistics';

/**
 * Ordered 16-element feature names matching `TypingMetricsSummary` keys.
 */
export const FEATURE_NAMES = [
  'dwellMean',
  'dwellStd',
  'dwellMedian',
  'ddMean',
  'ddStd',
  'udMean',
  'udStd',
  'uuMean',
  'duMean',
  'wpm',
  'cpm',
  'rolloverRate',
  'backspaceRate',
  'pauseRatio',
  'burstiness',
  'timingEntropy',
] as const;

interface ActiveKeyEntry {
  downTime: number;
  keyId: string;
  category: KeyCategory;
}

/**
 * Stateful keystroke signal processor and sliding-window feature extractor.
 *
 * Pairs `keydown` and `keyup` events (including overlapping rollover), filters
 * stuck-key dwell outliers and idle pauses, and computes 16-dimensional
 * behavioral and biometric feature vectors.
 */
export class KeystrokeFeatureExtractor {
  private readonly config: ResolvedTypingPatternAIConfig;
  private activeKeys: Map<string, ActiveKeyEntry> = new Map();
  private dwellSamples: DwellSample[] = [];
  private flightSamples: FlightSample[] = [];
  private totalKeydowns = 0;
  private backspaceCount = 0;
  private pauseCount = 0;

  constructor(config: ResolvedTypingPatternAIConfig) {
    this.config = config;
  }

  /**
   * Ingests a single raw keystroke transition event.
   */
  public processEvent(event: KeystrokeEvent): void {
    if (event.repeat === true || !Number.isFinite(event.timestamp)) {
      return;
    }

    if (event.type === 'keydown') {
      this.handleKeyDown(event);
    } else if (event.type === 'keyup') {
      this.handleKeyUp(event);
    }
  }

  /**
   * Extracts a 16-dimensional feature vector over the latest `windowSize`
   * completed keystrokes (or all buffered samples if >= `minKeysForAnalysis`),
   * or returns `null` when fewer than `minKeysForAnalysis` samples exist.
   */
  public extractLatestVector(windowSize?: number): TypingFeatureVector | null {
    if (this.dwellSamples.length < this.config.minKeysForAnalysis) {
      return null;
    }

    const requested = windowSize ?? this.config.windowSize;
    if (!Number.isFinite(requested) || requested <= 0) {
      return null;
    }

    const effectiveSize = Math.min(this.dwellSamples.length, Math.floor(requested));
    const slice = this.dwellSamples.slice(this.dwellSamples.length - effectiveSize);
    return this.buildFeatureVector(slice);
  }

  /**
   * Extracts overlapping sliding feature windows across all buffered keystrokes
   * using `config.windowSize` and `config.windowStride`.
   */
  public extractSlidingWindows(): TypingFeatureVector[] {
    if (this.dwellSamples.length < this.config.minKeysForAnalysis) {
      return [];
    }

    const windowSize = Math.max(1, Math.floor(this.config.windowSize));
    const stride = Math.max(1, Math.floor(this.config.windowStride));

    if (this.dwellSamples.length < windowSize) {
      return [this.buildFeatureVector(this.dwellSamples)];
    }

    const windows: TypingFeatureVector[] = [];
    for (let start = 0; start + windowSize <= this.dwellSamples.length; start += stride) {
      windows.push(this.buildFeatureVector(this.dwellSamples.slice(start, start + windowSize)));
    }
    return windows;
  }

  /**
   * Returns the number of completed (paired keydown/keyup) dwell samples buffered.
   */
  public getSampleCount(): number {
    return this.dwellSamples.length;
  }

  /**
   * Clears all buffered keystroke events, active keys, and counters.
   */
  public reset(): void {
    this.activeKeys.clear();
    this.dwellSamples = [];
    this.flightSamples = [];
    this.totalKeydowns = 0;
    this.backspaceCount = 0;
    this.pauseCount = 0;
  }

  private handleKeyDown(event: KeystrokeEvent): void {
    this.totalKeydowns += 1;
    const { keyId, category } = anonymizeKey(
      event.key,
      event.code,
      this.config.privacyMode,
      this.config.privacySalt,
    );

    if (category === 'backspace') {
      this.backspaceCount += 1;
    }

    const trackingKey = this.getTrackingKey(event.code, keyId);
    const existing = this.activeKeys.get(trackingKey);
    if (existing !== undefined && event.timestamp - existing.downTime <= this.config.maxDwellMs) {
      return;
    }

    this.activeKeys.set(trackingKey, {
      downTime: event.timestamp,
      keyId,
      category,
    });
  }

  private handleKeyUp(event: KeystrokeEvent): void {
    const { keyId } = anonymizeKey(
      event.key,
      event.code,
      this.config.privacyMode,
      this.config.privacySalt,
    );

    let trackingKey = this.getTrackingKey(event.code, keyId);
    let active = this.activeKeys.get(trackingKey);

    if (active === undefined) {
      for (const [candidateKey, candidateEntry] of this.activeKeys.entries()) {
        if (candidateEntry.keyId === keyId) {
          trackingKey = candidateKey;
          active = candidateEntry;
          break;
        }
      }
    }

    if (active === undefined) {
      return;
    }

    this.activeKeys.delete(trackingKey);

    const dwellMs = event.timestamp - active.downTime;
    if (dwellMs <= 0 || dwellMs > this.config.maxDwellMs) {
      return;
    }

    const sample: DwellSample = {
      category: active.category,
      keyId: active.keyId,
      downTime: active.downTime,
      upTime: event.timestamp,
      dwellMs,
    };

    const len = this.dwellSamples.length;
    if (len === 0 || sample.downTime >= this.dwellSamples[len - 1].downTime) {
      if (len > 0) {
        const prev = this.dwellSamples[len - 1];
        const ddMs = sample.downTime - prev.downTime;
        if (ddMs > this.config.pauseThresholdMs) {
          this.pauseCount += 1;
        }
        if (ddMs <= this.config.maxFlightMs) {
          this.flightSamples.push(this.createFlightSample(prev, sample));
        }
      }
      this.dwellSamples.push(sample);
      return;
    }

    // Nested rollover: an earlier-pressed key was released after a later-pressed key.
    let insertIdx = len;
    while (insertIdx > 0 && this.dwellSamples[insertIdx - 1].downTime > sample.downTime) {
      insertIdx -= 1;
    }
    this.dwellSamples.splice(insertIdx, 0, sample);
    this.rebuildFlightsAndPauses();
  }

  private getTrackingKey(code: string | undefined, keyId: string): string {
    return code !== undefined && code.length > 0 ? code : keyId;
  }

  private createFlightSample(prev: DwellSample, curr: DwellSample): FlightSample {
    const ddMs = curr.downTime - prev.downTime;
    const udMs = curr.downTime - prev.upTime;
    const uuMs = curr.upTime - prev.upTime;
    const duMs = curr.upTime - prev.downTime;

    return {
      digraphId: buildDigraphId(prev.keyId, curr.keyId),
      ddMs,
      udMs,
      uuMs,
      duMs,
      rollover: udMs < 0,
    };
  }

  private rebuildFlightsAndPauses(): void {
    this.flightSamples = [];
    this.pauseCount = 0;

    for (let i = 1; i < this.dwellSamples.length; i++) {
      const prev = this.dwellSamples[i - 1];
      const curr = this.dwellSamples[i];
      const ddMs = curr.downTime - prev.downTime;

      if (ddMs > this.config.pauseThresholdMs) {
        this.pauseCount += 1;
      }
      if (ddMs <= this.config.maxFlightMs) {
        this.flightSamples.push(this.createFlightSample(prev, curr));
      }
    }
  }

  private buildFeatureVector(windowDwells: readonly DwellSample[]): TypingFeatureVector {
    const dwells: number[] = [];
    const windowFlights: FlightSample[] = [];
    const dds: number[] = [];
    const uds: number[] = [];
    const uus: number[] = [];
    const dus: number[] = [];

    let windowBackspaces = 0;
    let windowPauses = 0;
    let rolloverCount = 0;
    let activeDurationMs = 0;
    let windowEnd = windowDwells[0].upTime;

    for (let i = 0; i < windowDwells.length; i++) {
      const curr = windowDwells[i];
      dwells.push(curr.dwellMs);
      if (curr.category === 'backspace') {
        windowBackspaces += 1;
      }
      if (curr.upTime > windowEnd) {
        windowEnd = curr.upTime;
      }

      if (i > 0) {
        const prev = windowDwells[i - 1];
        const ddMs = curr.downTime - prev.downTime;
        activeDurationMs += Math.min(ddMs, this.config.maxFlightMs);

        if (ddMs > this.config.pauseThresholdMs) {
          windowPauses += 1;
        }

        if (ddMs <= this.config.maxFlightMs) {
          const flight = this.createFlightSample(prev, curr);
          windowFlights.push(flight);
          dds.push(flight.ddMs);
          uds.push(flight.udMs);
          uus.push(flight.uuMs);
          dus.push(flight.duMs);
          if (flight.rollover) {
            rolloverCount += 1;
          }
        }
      }
    }

    activeDurationMs += windowDwells[windowDwells.length - 1].dwellMs;
    const safeDurationMs = Math.max(1, activeDurationMs);

    const dwellMean = mean(dwells);
    const dwellStd = stdDev(dwells, dwellMean);
    const dwellMedian = median(dwells);
    const ddMean = mean(dds);
    const ddStd = stdDev(dds, ddMean);
    const udMean = mean(uds);
    const udStd = stdDev(uds, udMean);
    const uuMean = mean(uus);
    const duMean = mean(dus);

    const cpm = (windowDwells.length / safeDurationMs) * 60_000;
    const wpm = cpm / 5;
    const rolloverRate = windowFlights.length > 0 ? rolloverCount / windowFlights.length : 0;
    const backspaceRate = windowDwells.length > 0 ? windowBackspaces / windowDwells.length : 0;
    const transitionCount = Math.max(0, windowDwells.length - 1);
    const pauseRatio = transitionCount > 0 ? windowPauses / transitionCount : 0;
    const burstiness = computeBurstiness(dds);
    const timingEntropy = shannonTimingEntropy(dds);

    const metrics: TypingMetricsSummary = {
      dwellMean,
      dwellStd,
      dwellMedian,
      ddMean,
      ddStd,
      udMean,
      udStd,
      uuMean,
      duMean,
      wpm,
      cpm,
      rolloverRate,
      backspaceRate,
      pauseRatio,
      burstiness,
      timingEntropy,
    };

    const vector = [
      metrics.dwellMean,
      metrics.dwellStd,
      metrics.dwellMedian,
      metrics.ddMean,
      metrics.ddStd,
      metrics.udMean,
      metrics.udStd,
      metrics.uuMean,
      metrics.duMean,
      metrics.wpm,
      metrics.cpm,
      metrics.rolloverRate,
      metrics.backspaceRate,
      metrics.pauseRatio,
      metrics.burstiness,
      metrics.timingEntropy,
    ];

    const digraphStats = this.computeDigraphStats(windowFlights);

    return {
      vector,
      featureNames: FEATURE_NAMES,
      windowStart: windowDwells[0].downTime,
      windowEnd,
      keyCount: windowDwells.length,
      metrics,
      digraphStats,
    };
  }

  private computeDigraphStats(flights: readonly FlightSample[]): Record<string, DigraphAggregate> {
    const grouped = new Map<string, { dds: number[]; uds: number[] }>();

    for (let i = 0; i < flights.length; i++) {
      const flight = flights[i];
      let bucket = grouped.get(flight.digraphId);
      if (bucket === undefined) {
        bucket = { dds: [], uds: [] };
        grouped.set(flight.digraphId, bucket);
      }
      bucket.dds.push(flight.ddMs);
      bucket.uds.push(flight.udMs);
    }

    const stats: Record<string, DigraphAggregate> = {};
    for (const [digraphId, bucket] of grouped.entries()) {
      const meanDd = mean(bucket.dds);
      stats[digraphId] = {
        count: bucket.dds.length,
        meanDd,
        stdDd: stdDev(bucket.dds, meanDd),
        meanUd: mean(bucket.uds),
      };
    }
    return stats;
  }
}
