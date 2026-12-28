import type {
  BiometricProfileSnapshot,
  DigraphAggregate,
  TypingFeatureVector,
} from '../types';
import { clamp, cosineSimilarity } from './math';

export interface BiometricScoreResult {
  statisticalDistance: number;
  cosineSimilarity: number;
  digraphDistance: number;
  matchScore: number;
  sampleCount: number;
}

function cloneProfile(profile: BiometricProfileSnapshot): BiometricProfileSnapshot {
  const digraphMeans: Record<string, { count: number; meanDd: number; m2Dd: number }> = {};
  for (const [key, entry] of Object.entries(profile.digraphMeans)) {
    digraphMeans[key] = {
      count: entry.count,
      meanDd: entry.meanDd,
      m2Dd: entry.m2Dd,
    };
  }
  return {
    userId: profile.userId,
    featureCount: profile.featureCount,
    sampleCount: profile.sampleCount,
    mean: profile.mean.slice(),
    m2: profile.m2.slice(),
    digraphMeans,
    enrolledAt: profile.enrolledAt,
    updatedAt: profile.updatedAt,
  };
}

/**
 * Merge a window's per-digraph aggregate into the profile's running Welford
 * accumulator using Chan's parallel variance update.
 */
function mergeDigraphStats(
  target: Record<string, { count: number; meanDd: number; m2Dd: number }>,
  incoming: Record<string, DigraphAggregate>,
): void {
  for (const [digraph, stat] of Object.entries(incoming)) {
    if (!Number.isFinite(stat.meanDd) || stat.count <= 0) {
      continue;
    }
    const nB = stat.count;
    const meanB = stat.meanDd;
    const stdB = Number.isFinite(stat.stdDd) && stat.stdDd >= 0 ? stat.stdDd : 0;
    const m2B = nB > 1 ? stdB * stdB * nB : 0;

    const existing = target[digraph];
    if (!existing || existing.count === 0) {
      target[digraph] = {
        count: nB,
        meanDd: meanB,
        m2Dd: m2B,
      };
      continue;
    }

    const nA = existing.count;
    const nTotal = nA + nB;
    const delta = meanB - existing.meanDd;
    existing.meanDd += delta * (nB / nTotal);
    existing.m2Dd += m2B + delta * delta * ((nA * nB) / nTotal);
    existing.count = nTotal;
  }
}

/**
 * Online biometric keystroke profiler using Welford's incremental statistics,
 * floor-stabilized scaled Manhattan & diagonal Mahalanobis distance,
 * cosine similarity, and per-digraph timing distance.
 */
export class BiometricProfiler {
  private readonly profiles = new Map<string, BiometricProfileSnapshot>();

  /**
   * Enroll (or re-enroll) a user from one or more typing feature windows.
   */
  enrollSamples(userId: string, windows: TypingFeatureVector[]): BiometricProfileSnapshot {
    const trimmedId = userId.trim();
    if (!trimmedId) {
      throw new Error('userId must be a non-empty string');
    }
    if (windows.length === 0) {
      throw new Error('Cannot enroll user with zero feature windows');
    }

    const featureCount = windows[0].vector.length;
    if (featureCount === 0) {
      throw new Error('Feature vectors must have at least one dimension');
    }

    const now = Date.now();
    const profile: BiometricProfileSnapshot = {
      userId: trimmedId,
      featureCount,
      sampleCount: 0,
      mean: new Array<number>(featureCount).fill(0),
      m2: new Array<number>(featureCount).fill(0),
      digraphMeans: {},
      enrolledAt: now,
      updatedAt: now,
    };

    for (let i = 0; i < windows.length; i++) {
      this.applyWelfordUpdate(profile, windows[i], now);
    }

    this.profiles.set(trimmedId, profile);
    return cloneProfile(profile);
  }

  /**
   * Incrementally update an enrolled user's biometric profile using Welford's online algorithm.
   */
  updateAdaptive(userId: string, window: TypingFeatureVector): void {
    const profile = this.profiles.get(userId);
    if (!profile) {
      throw new Error(`Cannot update adaptive profile: user "${userId}" is not enrolled`);
    }
    this.applyWelfordUpdate(profile, window, Date.now());
  }

  /**
   * Score a live typing feature window against an enrolled user's baseline.
   * Returns null if the user is not enrolled.
   */
  score(userId: string, window: TypingFeatureVector): BiometricScoreResult | null {
    const profile = this.profiles.get(userId);
    if (!profile) {
      return null;
    }

    const vec = window.vector;
    if (vec.length !== profile.featureCount) {
      throw new Error(
        `Feature dimension mismatch for user "${userId}": expected ${profile.featureCount}, got ${vec.length}`,
      );
    }

    const d = profile.featureCount;
    let sumAbsZ = 0;
    let sumSqZ = 0;

    for (let i = 0; i < d; i++) {
      const mu = profile.mean[i];
      const empiricalStd =
        profile.sampleCount > 1
          ? Math.sqrt(Math.max(0, profile.m2[i] / (profile.sampleCount - 1)))
          : 0;
      // Relative + absolute floor guards near-zero variance from small/uniform enrollment sets
      const floor =
        profile.sampleCount > 1
          ? Math.max(0.12 * Math.abs(mu), 0.05)
          : Math.max(0.2 * Math.abs(mu), 0.08);
      const scale = Math.max(empiricalStd, floor);
      const absDiff = Math.abs(vec[i] - mu);
      const z = absDiff / scale;
      sumAbsZ += z;
      sumSqZ += z * z;
    }

    const scaledManhattan = sumAbsZ / d;
    const diagonalMahalanobisRms = Math.sqrt(sumSqZ / d);
    const statisticalDistance = 0.5 * scaledManhattan + 0.5 * diagonalMahalanobisRms;

    const cosSim = cosineSimilarity(vec, profile.mean);

    const { digraphDistance, overlapCount } = this.computeDigraphDistance(profile, window);

    // Calibrate individual similarity factors into [0, 1]
    const statSim = Math.exp(-0.45 * statisticalDistance);
    const cosFactor = clamp((cosSim - 0.5) / 0.5, 0, 1);

    let matchScore: number;
    if (overlapCount > 0) {
      const digraphSim = Math.exp(-0.4 * digraphDistance);
      const digraphWeight = Math.min(0.2, 0.05 * overlapCount);
      const statWeight = 0.8 - digraphWeight * 0.5;
      const cosWeight = 0.2 - digraphWeight * 0.5;
      matchScore = clamp(
        statWeight * statSim + cosWeight * cosFactor + digraphWeight * digraphSim,
        0,
        1,
      );
    } else {
      matchScore = clamp(0.8 * statSim + 0.2 * cosFactor, 0, 1);
    }

    return {
      statisticalDistance,
      cosineSimilarity: cosSim,
      digraphDistance,
      matchScore,
      sampleCount: profile.sampleCount,
    };
  }

  getProfile(userId: string): BiometricProfileSnapshot | null {
    const profile = this.profiles.get(userId);
    return profile ? cloneProfile(profile) : null;
  }

  hasUser(userId: string): boolean {
    return this.profiles.has(userId);
  }

  removeUser(userId: string): boolean {
    return this.profiles.delete(userId);
  }

  listUsers(): string[] {
    return Array.from(this.profiles.keys());
  }

  exportProfiles(): Record<string, BiometricProfileSnapshot> {
    const out: Record<string, BiometricProfileSnapshot> = {};
    for (const [userId, profile] of this.profiles.entries()) {
      out[userId] = cloneProfile(profile);
    }
    return out;
  }

  importProfiles(
    profiles: Record<string, BiometricProfileSnapshot>,
    replace = true,
  ): void {
    if (replace) {
      this.profiles.clear();
    }
    for (const [userId, profile] of Object.entries(profiles)) {
      if (!profile || profile.featureCount <= 0 || profile.mean.length !== profile.featureCount) {
        throw new Error(`Invalid BiometricProfileSnapshot for user "${userId}"`);
      }
      const cloned = cloneProfile(profile);
      cloned.userId = userId;
      this.profiles.set(userId, cloned);
    }
  }

  private applyWelfordUpdate(
    profile: BiometricProfileSnapshot,
    window: TypingFeatureVector,
    timestamp: number,
  ): void {
    const vec = window.vector;
    if (vec.length !== profile.featureCount) {
      throw new Error(
        `Feature dimension mismatch for user "${profile.userId}": expected ${profile.featureCount}, got ${vec.length}`,
      );
    }

    profile.sampleCount += 1;
    const n = profile.sampleCount;

    for (let i = 0; i < profile.featureCount; i++) {
      const value = Number.isFinite(vec[i]) ? vec[i] : 0;
      const delta = value - profile.mean[i];
      profile.mean[i] += delta / n;
      const delta2 = value - profile.mean[i];
      profile.m2[i] += delta * delta2;
    }

    mergeDigraphStats(profile.digraphMeans, window.digraphStats);
    profile.updatedAt = timestamp;
  }

  private computeDigraphDistance(
    profile: BiometricProfileSnapshot,
    window: TypingFeatureVector,
  ): { digraphDistance: number; overlapCount: number } {
    let weightedSum = 0;
    let totalWeight = 0;
    let overlapCount = 0;

    for (const [digraph, stat] of Object.entries(window.digraphStats)) {
      if (stat.count <= 0 || !Number.isFinite(stat.meanDd)) {
        continue;
      }
      const baseline = profile.digraphMeans[digraph];
      if (!baseline || baseline.count <= 0) {
        continue;
      }

      const empiricalStd =
        baseline.count > 1
          ? Math.sqrt(Math.max(0, baseline.m2Dd / (baseline.count - 1)))
          : 0;
      const scale = Math.max(empiricalStd, 0.15 * Math.abs(baseline.meanDd), 15);
      const z = Math.abs(stat.meanDd - baseline.meanDd) / scale;
      const weight = Math.min(stat.count, 5);

      weightedSum += z * weight;
      totalWeight += weight;
      overlapCount += 1;
    }

    if (overlapCount === 0 || totalWeight === 0) {
      return { digraphDistance: 0, overlapCount: 0 };
    }

    return {
      digraphDistance: weightedSum / totalWeight,
      overlapCount,
    };
  }
}
