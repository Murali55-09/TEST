import type { AutoencoderSnapshot } from '../types';
import {
  clamp,
  computeFeatureMeanStd,
  createSeededRng,
  leakyRelu,
  leakyReluGrad,
  sigmoid,
  zScoreNormalize,
} from './math';

export interface TypingAutoencoderOptions {
  inputSize?: number;
  hiddenSize?: number;
  bottleneckSize?: number;
  learningRate?: number;
  seed?: number;
  leakyAlpha?: number;
}

interface LayerWeights {
  w1: number[][];
  b1: number[];
  w2: number[][];
  b2: number[];
  w3: number[][];
  b3: number[];
  w4: number[][];
  b4: number[];
}

interface ForwardCache {
  z1: number[];
  a1: number[];
  z2: number[];
  a2: number[];
  z3: number[];
  a3: number[];
  z4: number[];
}

const ADAM_BETA1 = 0.9;
const ADAM_BETA2 = 0.999;
const ADAM_EPS = 1e-8;
const GRAD_CLIP = 5.0;

function createZeroMatrix(rows: number, cols: number): number[][] {
  const mat = new Array<number[]>(rows);
  for (let r = 0; r < rows; r++) {
    mat[r] = new Array<number>(cols).fill(0);
  }
  return mat;
}

function cloneMatrix(mat: readonly (readonly number[])[]): number[][] {
  return mat.map((row) => row.slice());
}

function sampleStandardNormal(rng: () => number): number {
  const u1 = Math.max(rng(), 1e-12);
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function initMatrix(
  rows: number,
  cols: number,
  std: number,
  rng: () => number,
): number[][] {
  const mat = createZeroMatrix(rows, cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      mat[r][c] = sampleStandardNormal(rng) * std;
    }
  }
  return mat;
}

function createZeroGradients(
  inputSize: number,
  hiddenSize: number,
  bottleneckSize: number,
): LayerWeights {
  return {
    w1: createZeroMatrix(hiddenSize, inputSize),
    b1: new Array<number>(hiddenSize).fill(0),
    w2: createZeroMatrix(bottleneckSize, hiddenSize),
    b2: new Array<number>(bottleneckSize).fill(0),
    w3: createZeroMatrix(hiddenSize, bottleneckSize),
    b3: new Array<number>(hiddenSize).fill(0),
    w4: createZeroMatrix(inputSize, hiddenSize),
    b4: new Array<number>(inputSize).fill(0),
  };
}

function zeroOutLayerWeights(target: LayerWeights): void {
  const mats = [target.w1, target.w2, target.w3, target.w4];
  for (const mat of mats) {
    for (let r = 0; r < mat.length; r++) {
      mat[r].fill(0);
    }
  }
  target.b1.fill(0);
  target.b2.fill(0);
  target.b3.fill(0);
  target.b4.fill(0);
}

/**
 * Pure-TypeScript 4-layer neural autoencoder trained with Adam and Z-score feature scaling
 * for behavioral keystroke anomaly detection.
 */
export class TypingAutoencoder {
  private readonly inputSize: number;
  private readonly hiddenSize: number;
  private readonly bottleneckSize: number;
  private readonly learningRate: number;
  private readonly seed: number;
  private readonly leakyAlpha: number;

  private featureMean: number[];
  private featureStd: number[];
  private errorBaselineMean = 0;
  private errorBaselineStd = 0;
  private weights: LayerWeights;

  constructor(options: TypingAutoencoderOptions = {}) {
    this.inputSize = options.inputSize ?? 16;
    this.hiddenSize = options.hiddenSize ?? 10;
    this.bottleneckSize = options.bottleneckSize ?? 4;
    this.learningRate = options.learningRate ?? 0.02;
    this.seed = options.seed ?? 42;
    this.leakyAlpha = options.leakyAlpha ?? 0.05;

    if (this.inputSize <= 0 || this.hiddenSize <= 0 || this.bottleneckSize <= 0) {
      throw new Error('Autoencoder layer sizes must be positive integers');
    }

    this.featureMean = new Array<number>(this.inputSize).fill(0);
    this.featureStd = new Array<number>(this.inputSize).fill(1);
    this.weights = this.initializeWeights();
  }

  /**
   * Fit the autoencoder on raw feature vectors using Z-score scaling and Adam optimization.
   */
  fit(vectors: number[][], epochs = 40): { initialLoss: number; finalLoss: number } {
    if (vectors.length === 0) {
      throw new Error('Cannot fit TypingAutoencoder on an empty dataset');
    }
    for (let i = 0; i < vectors.length; i++) {
      if (vectors[i].length !== this.inputSize) {
        throw new Error(
          `Expected vector of length ${this.inputSize} at index ${i}, got ${vectors[i].length}`,
        );
      }
    }

    const { mean, std } = computeFeatureMeanStd(vectors);
    this.featureMean = mean;
    this.featureStd = std.map((s, idx) => {
      const floor =
        vectors.length > 1
          ? Math.max(0.12 * Math.abs(mean[idx]), 0.1)
          : Math.max(0.2 * Math.abs(mean[idx]), 0.12);
      return Math.max(s, floor);
    });

    const normalized = vectors.map((vec) =>
      zScoreNormalize(vec, this.featureMean, this.featureStd),
    );

    this.weights = this.initializeWeights();

    const initialLoss = this.averageMse(normalized);
    const totalEpochs = Math.max(0, Math.floor(epochs));

    if (totalEpochs > 0) {
      this.trainAdam(normalized, totalEpochs);
    }

    const errors = normalized.map((x) => this.mseNormalized(x));
    let sumErr = 0;
    for (let i = 0; i < errors.length; i++) {
      sumErr += errors[i];
    }
    const finalLoss = sumErr / errors.length;
    this.errorBaselineMean = finalLoss;

    if (errors.length > 1) {
      let sumSq = 0;
      for (let i = 0; i < errors.length; i++) {
        const diff = errors[i] - finalLoss;
        sumSq += diff * diff;
      }
      this.errorBaselineStd = Math.sqrt(sumSq / errors.length);
    } else {
      this.errorBaselineStd = 0;
    }

    return { initialLoss, finalLoss };
  }

  /**
   * Compute normalized-space MSE reconstruction error for a single feature vector.
   */
  reconstructionError(vector: number[]): number {
    if (vector.length !== this.inputSize) {
      throw new Error(
        `Expected vector of length ${this.inputSize}, got ${vector.length}`,
      );
    }
    const xNorm = zScoreNormalize(vector, this.featureMean, this.featureStd);
    return this.mseNormalized(xNorm);
  }

  /**
   * Compute reconstruction error and calibrated anomaly score in [0, 1].
   */
  anomalyScore(vector: number[]): { rawError: number; anomalyScore: number } {
    const rawError = this.reconstructionError(vector);
    const scale = Math.max(
      this.errorBaselineStd,
      this.errorBaselineMean * 0.75,
      0.8,
    );
    const thresholdCenter = this.errorBaselineMean + 3.0 * scale;
    const z = (rawError - thresholdCenter) / scale;
    const calibrated = clamp(sigmoid(z), 0, 1);

    return {
      rawError,
      anomalyScore: calibrated,
    };
  }

  /**
   * Serialize the trained model parameters and normalization statistics.
   */
  toSnapshot(): AutoencoderSnapshot {
    return {
      inputSize: this.inputSize,
      hiddenSize: this.hiddenSize,
      bottleneckSize: this.bottleneckSize,
      learningRate: this.learningRate,
      featureMean: this.featureMean.slice(),
      featureStd: this.featureStd.slice(),
      errorBaselineMean: this.errorBaselineMean,
      errorBaselineStd: this.errorBaselineStd,
      weights: {
        w1: cloneMatrix(this.weights.w1),
        b1: this.weights.b1.slice(),
        w2: cloneMatrix(this.weights.w2),
        b2: this.weights.b2.slice(),
        w3: cloneMatrix(this.weights.w3),
        b3: this.weights.b3.slice(),
        w4: cloneMatrix(this.weights.w4),
        b4: this.weights.b4.slice(),
      },
    };
  }

  /**
   * Restore a TypingAutoencoder instance from a serialized snapshot.
   */
  static fromSnapshot(snapshot: AutoencoderSnapshot): TypingAutoencoder {
    const instance = new TypingAutoencoder({
      inputSize: snapshot.inputSize,
      hiddenSize: snapshot.hiddenSize,
      bottleneckSize: snapshot.bottleneckSize,
      learningRate: snapshot.learningRate,
    });

    if (
      snapshot.featureMean.length !== snapshot.inputSize ||
      snapshot.featureStd.length !== snapshot.inputSize
    ) {
      throw new Error('Invalid AutoencoderSnapshot: feature scaling dimension mismatch');
    }

    instance.featureMean = snapshot.featureMean.slice();
    instance.featureStd = snapshot.featureStd.slice();
    instance.errorBaselineMean = snapshot.errorBaselineMean;
    instance.errorBaselineStd = snapshot.errorBaselineStd;
    instance.weights = {
      w1: cloneMatrix(snapshot.weights.w1),
      b1: snapshot.weights.b1.slice(),
      w2: cloneMatrix(snapshot.weights.w2),
      b2: snapshot.weights.b2.slice(),
      w3: cloneMatrix(snapshot.weights.w3),
      b3: snapshot.weights.b3.slice(),
      w4: cloneMatrix(snapshot.weights.w4),
      b4: snapshot.weights.b4.slice(),
    };

    return instance;
  }

  private initializeWeights(): LayerWeights {
    const rng = createSeededRng(this.seed);
    const heGain = Math.sqrt(2 / (1 + this.leakyAlpha * this.leakyAlpha));

    return {
      w1: initMatrix(this.hiddenSize, this.inputSize, heGain / Math.sqrt(this.inputSize), rng),
      b1: new Array<number>(this.hiddenSize).fill(0),
      w2: initMatrix(
        this.bottleneckSize,
        this.hiddenSize,
        heGain / Math.sqrt(this.hiddenSize),
        rng,
      ),
      b2: new Array<number>(this.bottleneckSize).fill(0),
      w3: initMatrix(
        this.hiddenSize,
        this.bottleneckSize,
        heGain / Math.sqrt(this.bottleneckSize),
        rng,
      ),
      b3: new Array<number>(this.hiddenSize).fill(0),
      w4: initMatrix(
        this.inputSize,
        this.hiddenSize,
        Math.sqrt(2 / (this.hiddenSize + this.inputSize)),
        rng,
      ),
      b4: new Array<number>(this.inputSize).fill(0),
    };
  }

  private forward(x: readonly number[]): ForwardCache {
    const z1 = this.linearLayer(x, this.weights.w1, this.weights.b1);
    const a1 = z1.map((v) => leakyRelu(v, this.leakyAlpha));

    const z2 = this.linearLayer(a1, this.weights.w2, this.weights.b2);
    const a2 = z2.map((v) => leakyRelu(v, this.leakyAlpha));

    const z3 = this.linearLayer(a2, this.weights.w3, this.weights.b3);
    const a3 = z3.map((v) => leakyRelu(v, this.leakyAlpha));

    const z4 = this.linearLayer(a3, this.weights.w4, this.weights.b4);

    return { z1, a1, z2, a2, z3, a3, z4 };
  }

  private linearLayer(
    input: readonly number[],
    w: readonly (readonly number[])[],
    b: readonly number[],
  ): number[] {
    const outSize = w.length;
    const out = new Array<number>(outSize);
    for (let o = 0; o < outSize; o++) {
      const row = w[o];
      let sum = b[o];
      for (let i = 0; i < input.length; i++) {
        sum += row[i] * input[i];
      }
      out[o] = sum;
    }
    return out;
  }

  private mseNormalized(xNorm: readonly number[]): number {
    const { z4 } = this.forward(xNorm);
    let sumSq = 0;
    for (let i = 0; i < this.inputSize; i++) {
      const diff = z4[i] - xNorm[i];
      sumSq += diff * diff;
    }
    return sumSq / this.inputSize;
  }

  private averageMse(normalizedVectors: readonly (readonly number[])[]): number {
    let total = 0;
    for (let i = 0; i < normalizedVectors.length; i++) {
      total += this.mseNormalized(normalizedVectors[i]);
    }
    return total / normalizedVectors.length;
  }

  private trainAdam(normalizedVectors: readonly (readonly number[])[], epochs: number): void {
    const n = normalizedVectors.length;
    const batchSize = Math.min(8, n);
    const rng = createSeededRng(this.seed + 101);

    const m = createZeroGradients(this.inputSize, this.hiddenSize, this.bottleneckSize);
    const v = createZeroGradients(this.inputSize, this.hiddenSize, this.bottleneckSize);
    const grads = createZeroGradients(this.inputSize, this.hiddenSize, this.bottleneckSize);

    const indices = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      indices[i] = i;
    }

    let step = 0;

    for (let epoch = 0; epoch < epochs; epoch++) {
      // Fisher-Yates shuffle for deterministic mini-batch order
      for (let i = n - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
      }

      for (let start = 0; start < n; start += batchSize) {
        const end = Math.min(start + batchSize, n);
        const count = end - start;
        zeroOutLayerWeights(grads);

        for (let idx = start; idx < end; idx++) {
          this.accumulateSampleGradients(normalizedVectors[indices[idx]], grads);
        }

        step += 1;
        this.applyAdamStep(grads, m, v, count, step);
      }
    }
  }

  private accumulateSampleGradients(x: readonly number[], grads: LayerWeights): void {
    const cache = this.forward(x);
    const invD = 2 / this.inputSize;

    // Layer 4 (linear output): dL/dz4
    const d4 = new Array<number>(this.inputSize);
    for (let i = 0; i < this.inputSize; i++) {
      d4[i] = invD * (cache.z4[i] - x[i]);
    }
    const da3 = this.backpropLinear(d4, cache.a3, this.weights.w4, grads.w4, grads.b4);

    // Layer 3 (LeakyReLU)
    const d3 = new Array<number>(this.hiddenSize);
    for (let i = 0; i < this.hiddenSize; i++) {
      d3[i] = da3[i] * leakyReluGrad(cache.z3[i], this.leakyAlpha);
    }
    const da2 = this.backpropLinear(d3, cache.a2, this.weights.w3, grads.w3, grads.b3);

    // Layer 2 (LeakyReLU)
    const d2 = new Array<number>(this.bottleneckSize);
    for (let i = 0; i < this.bottleneckSize; i++) {
      d2[i] = da2[i] * leakyReluGrad(cache.z2[i], this.leakyAlpha);
    }
    const da1 = this.backpropLinear(d2, cache.a1, this.weights.w2, grads.w2, grads.b2);

    // Layer 1 (LeakyReLU)
    const d1 = new Array<number>(this.hiddenSize);
    for (let i = 0; i < this.hiddenSize; i++) {
      d1[i] = da1[i] * leakyReluGrad(cache.z1[i], this.leakyAlpha);
    }
    this.backpropLinear(d1, x, this.weights.w1, grads.w1, grads.b1);
  }

  private backpropLinear(
    deltaOut: readonly number[],
    aPrev: readonly number[],
    w: readonly (readonly number[])[],
    gradW: number[][],
    gradB: number[],
  ): number[] {
    const outSize = deltaOut.length;
    const inSize = aPrev.length;
    const daPrev = new Array<number>(inSize).fill(0);

    for (let o = 0; o < outSize; o++) {
      const d = deltaOut[o];
      gradB[o] += d;
      const wRow = w[o];
      const gwRow = gradW[o];
      for (let i = 0; i < inSize; i++) {
        gwRow[i] += d * aPrev[i];
        daPrev[i] += wRow[i] * d;
      }
    }

    return daPrev;
  }

  private applyAdamStep(
    grads: LayerWeights,
    m: LayerWeights,
    v: LayerWeights,
    batchSize: number,
    step: number,
  ): void {
    const biasCorr1 = 1 - Math.pow(ADAM_BETA1, step);
    const biasCorr2 = 1 - Math.pow(ADAM_BETA2, step);
    const invBatch = 1 / batchSize;

    const updateMatrix = (param: number[][], grad: number[][], mMat: number[][], vMat: number[][]) => {
      for (let r = 0; r < param.length; r++) {
        const pRow = param[r];
        const gRow = grad[r];
        const mRow = mMat[r];
        const vRow = vMat[r];
        for (let c = 0; c < pRow.length; c++) {
          const g = clamp(gRow[c] * invBatch, -GRAD_CLIP, GRAD_CLIP);
          mRow[c] = ADAM_BETA1 * mRow[c] + (1 - ADAM_BETA1) * g;
          vRow[c] = ADAM_BETA2 * vRow[c] + (1 - ADAM_BETA2) * g * g;
          const mHat = mRow[c] / biasCorr1;
          const vHat = vRow[c] / biasCorr2;
          pRow[c] -= (this.learningRate * mHat) / (Math.sqrt(vHat) + ADAM_EPS);
        }
      }
    };

    const updateVector = (param: number[], grad: number[], mVec: number[], vVec: number[]) => {
      for (let i = 0; i < param.length; i++) {
        const g = clamp(grad[i] * invBatch, -GRAD_CLIP, GRAD_CLIP);
        mVec[i] = ADAM_BETA1 * mVec[i] + (1 - ADAM_BETA1) * g;
        vVec[i] = ADAM_BETA2 * vVec[i] + (1 - ADAM_BETA2) * g * g;
        const mHat = mVec[i] / biasCorr1;
        const vHat = vVec[i] / biasCorr2;
        param[i] -= (this.learningRate * mHat) / (Math.sqrt(vHat) + ADAM_EPS);
      }
    };

    updateMatrix(this.weights.w1, grads.w1, m.w1, v.w1);
    updateVector(this.weights.b1, grads.b1, m.b1, v.b1);
    updateMatrix(this.weights.w2, grads.w2, m.w2, v.w2);
    updateVector(this.weights.b2, grads.b2, m.b2, v.b2);
    updateMatrix(this.weights.w3, grads.w3, m.w3, v.w3);
    updateVector(this.weights.b3, grads.b3, m.b3, v.b3);
    updateMatrix(this.weights.w4, grads.w4, m.w4, v.w4);
    updateVector(this.weights.b4, grads.b4, m.b4, v.b4);
  }
}
