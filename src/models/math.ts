/**
 * Deterministic Mulberry32 pseudo-random number generator.
 * Returns a function yielding numbers uniformly distributed in [0, 1).
 */
export function createSeededRng(seed: number): () => number {
  let state = Math.floor(seed) >>> 0;
  return (): number => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Clamp a scalar value into the inclusive range [min, max].
 */
export function clamp(v: number, min: number, max: number): number {
  if (Number.isNaN(v)) {
    return min;
  }
  if (v < min) {
    return min;
  }
  if (v > max) {
    return max;
  }
  return v;
}

/**
 * Numerically stable logistic sigmoid activation.
 */
export function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

/**
 * Rectified Linear Unit activation.
 */
export function relu(x: number): number {
  return x > 0 ? x : 0;
}

/**
 * Leaky ReLU activation.
 */
export function leakyRelu(x: number, alpha = 0.01): number {
  return x >= 0 ? x : alpha * x;
}

/**
 * Derivative of Leaky ReLU with respect to pre-activation x.
 */
export function leakyReluGrad(x: number, alpha = 0.01): number {
  return x >= 0 ? 1 : alpha;
}

/**
 * Dot product of two equal-length numeric vectors.
 */
export function dot(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length) {
    throw new Error(`Vector dimension mismatch in dot(): ${a.length} vs ${b.length}`);
  }
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

/**
 * Cosine similarity between two equal-length vectors, clamped to [-1, 1].
 * Returns 0 if either vector has zero norm.
 */
export function cosineSimilarity(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length) {
    throw new Error(`Vector dimension mismatch in cosineSimilarity(): ${a.length} vs ${b.length}`);
  }
  let dotProd = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const va = a[i];
    const vb = b[i];
    dotProd += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  if (normA === 0 || normB === 0) {
    return 0;
  }
  return clamp(dotProd / (Math.sqrt(normA) * Math.sqrt(normB)), -1, 1);
}

/**
 * Euclidean (L2) distance between two equal-length vectors.
 */
export function euclideanDistance(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length) {
    throw new Error(`Vector dimension mismatch in euclideanDistance(): ${a.length} vs ${b.length}`);
  }
  let sumSq = 0;
  for (let i = 0; i < a.length; i++) {
    const diff = a[i] - b[i];
    sumSq += diff * diff;
  }
  return Math.sqrt(sumSq);
}

/**
 * Z-score normalize a vector using provided per-feature mean and standard deviation.
 */
export function zScoreNormalize(
  vec: readonly number[],
  mean: readonly number[],
  std: readonly number[],
  eps = 1e-6,
): number[] {
  if (vec.length !== mean.length || vec.length !== std.length) {
    throw new Error(
      `Vector dimension mismatch in zScoreNormalize(): vec=${vec.length}, mean=${mean.length}, std=${std.length}`,
    );
  }
  const out = new Array<number>(vec.length);
  for (let i = 0; i < vec.length; i++) {
    const scale = Math.max(std[i], eps);
    out[i] = (vec[i] - mean[i]) / scale;
  }
  return out;
}

/**
 * Compute per-dimension mean and population standard deviation using Welford's algorithm.
 */
export function computeFeatureMeanStd(vectors: readonly (readonly number[])[]): {
  mean: number[];
  std: number[];
} {
  if (vectors.length === 0) {
    return { mean: [], std: [] };
  }
  const dims = vectors[0].length;
  const mean = new Array<number>(dims).fill(0);
  const m2 = new Array<number>(dims).fill(0);

  for (let row = 0; row < vectors.length; row++) {
    const vec = vectors[row];
    if (vec.length !== dims) {
      throw new Error(
        `Inconsistent vector length at index ${row}: expected ${dims}, got ${vec.length}`,
      );
    }
    const count = row + 1;
    for (let j = 0; j < dims; j++) {
      const delta = vec[j] - mean[j];
      mean[j] += delta / count;
      const delta2 = vec[j] - mean[j];
      m2[j] += delta * delta2;
    }
  }

  const std = new Array<number>(dims);
  for (let j = 0; j < dims; j++) {
    std[j] = Math.sqrt(Math.max(0, m2[j] / vectors.length));
  }

  return { mean, std };
}
