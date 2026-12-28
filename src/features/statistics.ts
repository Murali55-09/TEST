/**
 * Computes the arithmetic mean of a numeric sequence, or 0 if empty.
 */
export function mean(vals: readonly number[]): number {
  if (vals.length === 0) {
    return 0;
  }
  let sum = 0;
  for (let i = 0; i < vals.length; i++) {
    sum += vals[i];
  }
  return sum / vals.length;
}

/**
 * Computes the median of a numeric sequence without mutating the input, or 0 if empty.
 */
export function median(vals: readonly number[]): number {
  if (vals.length === 0) {
    return 0;
  }
  const sorted = [...vals].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  if (sorted.length % 2 === 1) {
    return sorted[mid];
  }
  return (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Computes the population standard deviation of a numeric sequence, or 0 if fewer than 2 values.
 */
export function stdDev(vals: readonly number[], avg?: number): number {
  if (vals.length <= 1) {
    return 0;
  }
  const m = avg !== undefined ? avg : mean(vals);
  let sqSum = 0;
  for (let i = 0; i < vals.length; i++) {
    const diff = vals[i] - m;
    sqSum += diff * diff;
  }
  return Math.sqrt(sqSum / vals.length);
}

/**
 * Computes binned Shannon entropy (in bits) over inter-key timing intervals.
 * Constant/robotic timings collapse into a single bin (entropy = 0).
 */
export function shannonTimingEntropy(
  intervalsMs: readonly number[],
  binWidthMs = 25,
  maxBins = 40,
): number {
  if (intervalsMs.length === 0 || binWidthMs <= 0 || maxBins <= 1) {
    return 0;
  }

  const counts = new Map<number, number>();
  let total = 0;

  for (let i = 0; i < intervalsMs.length; i++) {
    const val = intervalsMs[i];
    if (!Number.isFinite(val)) {
      continue;
    }
    const clamped = val < 0 ? 0 : val;
    const bin = Math.min(maxBins - 1, Math.floor(clamped / binWidthMs));
    counts.set(bin, (counts.get(bin) ?? 0) + 1);
    total += 1;
  }

  if (total === 0) {
    return 0;
  }

  let entropy = 0;
  for (const count of counts.values()) {
    const p = count / total;
    if (p > 0) {
      entropy -= p * Math.log2(p);
    }
  }

  return entropy <= 0 ? 0 : entropy;
}

/**
 * Computes the Goh-Barabasi burstiness parameter `(std - mean) / (std + mean)`
 * clamped to `[-1, 1]`, or `0` when the input is empty or `std + mean <= 0`.
 *
 * Values near -1 indicate periodic/robotic intervals, ~0 indicates Poisson-like
 * randomness, and > 0 indicates bursty human typing clusters.
 */
export function computeBurstiness(intervalsMs: readonly number[]): number {
  if (intervalsMs.length === 0) {
    return 0;
  }
  const avg = mean(intervalsMs);
  const sd = stdDev(intervalsMs, avg);
  const denom = sd + avg;
  if (denom <= 0 || !Number.isFinite(denom)) {
    return 0;
  }
  const raw = (sd - avg) / denom;
  if (raw <= -1) {
    return -1;
  }
  if (raw >= 1) {
    return 1;
  }
  return raw === 0 ? 0 : raw;
}
