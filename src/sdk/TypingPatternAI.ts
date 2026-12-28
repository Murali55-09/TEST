import { AnswerSessionTracker } from '../features/answerSession';
import { FEATURE_NAMES, KeystrokeFeatureExtractor } from '../features/extractor';
import { TypingAutoencoder } from '../models/autoencoder';
import { BiometricProfiler } from '../models/biometric';
import { classifyTypingPattern } from '../models/classifier';
import { assessAnswerConfidence } from '../models/confidence';
import { clamp } from '../models/math';
import type {
  AnswerConfidenceAssessment,
  AnswerConfidenceConfig,
  AutoencoderSnapshot,
  BiometricProfileSnapshot,
  EnrolledUserSnapshot,
  EnrollmentOptions,
  KeystrokeEvent,
  ModelSnapshot,
  PatternAnalysisResult,
  ResolvedTypingPatternAIConfig,
  TypingFeatureVector,
  TypingPatternAIConfig,
  VerificationResult,
} from '../types';

export interface EnrollmentResult {
  userId: string;
  windowCount: number;
  sampleCount: number;
  trainingLoss: { initialLoss: number; finalLoss: number } | null;
}

export const DEFAULT_CONFIG: ResolvedTypingPatternAIConfig = {
  windowSize: 20,
  windowStride: 5,
  minKeysForAnalysis: 8,
  maxDwellMs: 2000,
  maxFlightMs: 5000,
  pauseThresholdMs: 600,
  privacyMode: true,
  privacySalt: 'typing-pattern-ai-v1',
  matchThreshold: 0.62,
  anomalyThreshold: 0.55,
  autoencoderHiddenSize: 10,
  autoencoderBottleneckSize: 4,
  autoencoderLearningRate: 0.02,
  autoencoderEpochs: 40,
  seed: 42,
  adaptiveLearning: false,
};

function positiveInt(value: number | undefined, fallback: number, min = 1): number {
  if (value === undefined || !Number.isFinite(value)) {
    return fallback;
  }
  return Math.max(min, Math.floor(value));
}

function positiveFinite(value: number | undefined, fallback: number): number {
  if (value === undefined || !Number.isFinite(value) || value <= 0) {
    return fallback;
  }
  return value;
}

export function resolveConfig(config?: TypingPatternAIConfig): ResolvedTypingPatternAIConfig {
  const c = config ?? {};
  return {
    windowSize: positiveInt(c.windowSize, DEFAULT_CONFIG.windowSize, 1),
    windowStride: positiveInt(c.windowStride, DEFAULT_CONFIG.windowStride, 1),
    minKeysForAnalysis: positiveInt(c.minKeysForAnalysis, DEFAULT_CONFIG.minKeysForAnalysis, 1),
    maxDwellMs: positiveFinite(c.maxDwellMs, DEFAULT_CONFIG.maxDwellMs),
    maxFlightMs: positiveFinite(c.maxFlightMs, DEFAULT_CONFIG.maxFlightMs),
    pauseThresholdMs: positiveFinite(c.pauseThresholdMs, DEFAULT_CONFIG.pauseThresholdMs),
    privacyMode: c.privacyMode ?? DEFAULT_CONFIG.privacyMode,
    privacySalt: c.privacySalt ?? DEFAULT_CONFIG.privacySalt,
    matchThreshold: clamp(c.matchThreshold ?? DEFAULT_CONFIG.matchThreshold, 0, 1),
    anomalyThreshold: clamp(c.anomalyThreshold ?? DEFAULT_CONFIG.anomalyThreshold, 0, 1),
    autoencoderHiddenSize: positiveInt(
      c.autoencoderHiddenSize,
      DEFAULT_CONFIG.autoencoderHiddenSize,
      1,
    ),
    autoencoderBottleneckSize: positiveInt(
      c.autoencoderBottleneckSize,
      DEFAULT_CONFIG.autoencoderBottleneckSize,
      1,
    ),
    autoencoderLearningRate: positiveFinite(
      c.autoencoderLearningRate,
      DEFAULT_CONFIG.autoencoderLearningRate,
    ),
    autoencoderEpochs: positiveInt(c.autoencoderEpochs, DEFAULT_CONFIG.autoencoderEpochs, 0),
    seed:
      c.seed !== undefined && Number.isFinite(c.seed) ? Math.floor(c.seed) : DEFAULT_CONFIG.seed,
    adaptiveLearning: c.adaptiveLearning ?? DEFAULT_CONFIG.adaptiveLearning,
  };
}

/**
 * Headless, framework-agnostic keystroke dynamics AI engine combining
 * real-time behavioral classification, bot detection, statistical biometric
 * profiling, and a pure-TypeScript neural autoencoder.
 */
export class TypingPatternAI {
  private readonly config: ResolvedTypingPatternAIConfig;
  private readonly extractor: KeystrokeFeatureExtractor;
  private readonly answerTracker: AnswerSessionTracker;
  private readonly profiler: BiometricProfiler;
  private readonly autoencoders = new Map<string, TypingAutoencoder>();
  private activeUserId: string | null = null;
  private readonly patternListeners = new Set<(result: PatternAnalysisResult) => void>();
  private readonly anomalyListeners = new Set<(result: PatternAnalysisResult) => void>();
  private lastAnalyzedSampleCount = 0;

  constructor(config?: TypingPatternAIConfig) {
    this.config = resolveConfig(config);
    this.extractor = new KeystrokeFeatureExtractor(this.config);
    this.answerTracker = new AnswerSessionTracker({
      shortPauseThresholdMs: this.config.pauseThresholdMs,
      maxFlightMs: this.config.maxFlightMs,
    });
    this.profiler = new BiometricProfiler();
  }

  /**
   * Subscribe to pattern analysis updates emitted when a stride boundary is reached.
   */
  public onPattern(cb: (result: PatternAnalysisResult) => void): () => void {
    this.patternListeners.add(cb);
    return () => {
      this.patternListeners.delete(cb);
    };
  }

  /**
   * Subscribe to anomaly alerts triggered by biometric verification mismatch
   * or high-confidence synthetic_bot / erratic classification.
   */
  public onAnomaly(cb: (result: PatternAnalysisResult) => void): () => void {
    this.anomalyListeners.add(cb);
    return () => {
      this.anomalyListeners.delete(cb);
    };
  }

  /**
   * Record a single keystroke event. Returns a PatternAnalysisResult when enough
   * samples are buffered and a stride boundary is crossed, otherwise null.
   */
  public recordEvent(event: KeystrokeEvent): PatternAnalysisResult | null {
    this.extractor.processEvent(event);
    this.answerTracker.processEvent(event);

    if (event.type !== 'keyup') {
      return null;
    }

    const sampleCount = this.extractor.getSampleCount();
    if (sampleCount < this.config.minKeysForAnalysis) {
      return null;
    }

    const isFirstAnalysis = this.lastAnalyzedSampleCount === 0;
    const crossedStride = sampleCount - this.lastAnalyzedSampleCount >= this.config.windowStride;

    if (!isFirstAnalysis && !crossedStride) {
      return null;
    }

    this.lastAnalyzedSampleCount = sampleCount;
    const result = this.analyzePattern();

    for (const listener of this.patternListeners) {
      listener(result);
    }

    if (this.isAnomalyResult(result)) {
      for (const listener of this.anomalyListeners) {
        listener(result);
      }
    }

    return result;
  }

  /**
   * Ingest a batch of keystroke events and return the resulting PatternAnalysisResult.
   */
  public ingestBatch(events: readonly KeystrokeEvent[]): PatternAnalysisResult {
    for (let i = 0; i < events.length; i++) {
      this.extractor.processEvent(events[i]);
      this.answerTracker.processEvent(events[i]);
    }
    const sampleCount = this.extractor.getSampleCount();
    if (sampleCount >= this.config.minKeysForAnalysis) {
      this.lastAnalyzedSampleCount = sampleCount;
    }
    return this.analyzePattern();
  }

  /**
   * Enroll (or re-enroll) a user biometric profile and train a per-user autoencoder
   * from either explicit `options.events` or currently buffered keystrokes.
   */
  public enroll(userId: string, options?: EnrollmentOptions): EnrollmentResult {
    const trimmedId = userId.trim();
    if (!trimmedId) {
      throw new Error('userId must be a non-empty string');
    }

    const windows = this.extractEnrollmentWindows(options);
    if (windows.length === 0) {
      throw new Error(
        `Insufficient typing data to enroll user "${trimmedId}": at least ${this.config.minKeysForAnalysis} completed keystrokes are required.`,
      );
    }

    const profile = this.profiler.enrollSamples(trimmedId, windows);

    const autoencoder = new TypingAutoencoder({
      inputSize: FEATURE_NAMES.length,
      hiddenSize: this.config.autoencoderHiddenSize,
      bottleneckSize: this.config.autoencoderBottleneckSize,
      learningRate: this.config.autoencoderLearningRate,
      seed: this.config.seed,
    });
    const epochs = options?.epochs ?? this.config.autoencoderEpochs;
    const trainingLoss = autoencoder.fit(
      windows.map((w) => w.vector),
      epochs,
    );
    this.autoencoders.set(trimmedId, autoencoder);

    if (this.activeUserId === null) {
      this.activeUserId = trimmedId;
    }

    return {
      userId: trimmedId,
      windowCount: windows.length,
      sampleCount: profile.sampleCount,
      trainingLoss,
    };
  }

  /**
   * Verify the current live typing session against an enrolled user profile.
   */
  public verify(userId?: string): VerificationResult {
    const targetUserId = (userId ?? this.activeUserId ?? '').trim();
    if (!targetUserId || !this.profiler.hasUser(targetUserId)) {
      return {
        userId: targetUserId,
        isMatch: false,
        matchScore: 0,
        anomalyScore: 1,
        statisticalDistance: Infinity,
        autoencoderError: 0,
        cosineSimilarity: 0,
        sampleCount: 0,
        confidence: 0,
        status: 'unenrolled',
      };
    }

    const features = this.extractor.extractLatestVector();
    const profile = this.profiler.getProfile(targetUserId);
    if (!features) {
      return {
        userId: targetUserId,
        isMatch: false,
        matchScore: 0,
        anomalyScore: 0,
        statisticalDistance: 0,
        autoencoderError: 0,
        cosineSimilarity: 0,
        sampleCount: profile?.sampleCount ?? 0,
        confidence: 0,
        status: 'uncertain',
      };
    }

    const bioScore = this.profiler.score(targetUserId, features);
    if (!bioScore) {
      return {
        userId: targetUserId,
        isMatch: false,
        matchScore: 0,
        anomalyScore: 1,
        statisticalDistance: Infinity,
        autoencoderError: 0,
        cosineSimilarity: 0,
        sampleCount: 0,
        confidence: 0,
        status: 'unenrolled',
      };
    }

    const autoencoder = this.autoencoders.get(targetUserId);
    let combinedMatchScore = bioScore.matchScore;
    let autoencoderError = 0;

    if (autoencoder) {
      const aeResult = autoencoder.anomalyScore(features.vector);
      autoencoderError = aeResult.rawError;
      combinedMatchScore = clamp(
        0.65 * bioScore.matchScore + 0.35 * (1 - aeResult.anomalyScore),
        0,
        1,
      );
    } else {
      combinedMatchScore = clamp(bioScore.matchScore, 0, 1);
    }

    const anomalyScore = clamp(1 - combinedMatchScore, 0, 1);
    const isMatch =
      combinedMatchScore >= this.config.matchThreshold &&
      anomalyScore < this.config.anomalyThreshold;

    const status: VerificationResult['status'] = isMatch
      ? 'verified'
      : anomalyScore >= this.config.anomalyThreshold
        ? 'anomaly'
        : 'uncertain';

    const confidence =
      status === 'verified'
        ? combinedMatchScore
        : status === 'anomaly'
          ? anomalyScore
          : clamp(1 - Math.abs(combinedMatchScore - this.config.matchThreshold), 0, 1);

    if (
      this.config.adaptiveLearning &&
      status === 'verified' &&
      combinedMatchScore >= Math.max(0.78, this.config.matchThreshold + 0.1)
    ) {
      this.profiler.updateAdaptive(targetUserId, features);
    }

    return {
      userId: targetUserId,
      isMatch,
      matchScore: combinedMatchScore,
      anomalyScore,
      statisticalDistance: bioScore.statisticalDistance,
      autoencoderError,
      cosineSimilarity: bioScore.cosineSimilarity,
      sampleCount: bioScore.sampleCount,
      confidence,
      status,
    };
  }

  /**
   * Perform on-demand behavioral classification and (if an enrolled user is targeted)
   * biometric verification on the latest buffered typing window.
   */
  public analyzePattern(userId?: string): PatternAnalysisResult {
    const features = this.extractor.extractLatestVector();
    const classification = classifyTypingPattern(features, this.config.minKeysForAnalysis);
    const targetUserId = (userId ?? this.activeUserId ?? '').trim();
    const verification =
      targetUserId && this.profiler.hasUser(targetUserId) ? this.verify(targetUserId) : null;

    return {
      timestamp: features?.windowEnd ?? Date.now(),
      sampleKeyCount: this.extractor.getSampleCount(),
      features,
      classification,
      verification,
    };
  }

  public setActiveUser(userId: string | null): void {
    if (userId === null) {
      this.activeUserId = null;
      return;
    }
    const trimmed = userId.trim();
    this.activeUserId = trimmed.length > 0 ? trimmed : null;
  }

  public getActiveUser(): string | null {
    return this.activeUserId;
  }

  public listUsers(): string[] {
    return this.profiler.listUsers();
  }

  public removeUser(userId: string): boolean {
    const removedProfile = this.profiler.removeUser(userId);
    const removedAutoencoder = this.autoencoders.delete(userId);
    if (this.activeUserId === userId) {
      this.activeUserId = null;
    }
    return removedProfile || removedAutoencoder;
  }

  /**
   * Reset the live session and begin tracking a new answer, optionally recording
   * the timestamp when the question/prompt was shown to measure thinking latency (TTFK).
   */
  public startAnswer(shownAt?: number): void {
    this.resetSession();
    this.answerTracker.startAnswer(shownAt);
  }

  /**
   * Assess behavioral confidence vs. hesitation/nervousness for the current answer
   * without finalizing the session. Uses the target/active user's baseline profile
   * when enrolled for personal calibration.
   */
  public assessConfidence(
    userId?: string,
    options?: { submittedAt?: number; config?: AnswerConfidenceConfig },
  ): AnswerConfidenceAssessment {
    const features = this.extractor.extractLatestVector();
    const targetUserId = (userId ?? this.activeUserId ?? '').trim();
    const baselineProfile =
      targetUserId && this.profiler.hasUser(targetUserId)
        ? this.profiler.getProfile(targetUserId)
        : null;
    const sessionMetrics = this.answerTracker.getMetrics(options?.submittedAt);

    return assessAnswerConfidence(features, {
      sessionMetrics,
      baselineProfile,
      config: {
        minKeysForConfidence: this.config.minKeysForAnalysis,
        shortPauseThresholdMs: this.config.pauseThresholdMs,
        maxFlightMs: this.config.maxFlightMs,
        ...options?.config,
      },
    });
  }

  /**
   * Finalize and assess the current answer, including optional pre-submit delay
   * measured from the final keyup to `submittedAt`.
   */
  public finishAnswer(
    userId?: string,
    submittedAt?: number,
    config?: AnswerConfidenceConfig,
  ): AnswerConfidenceAssessment {
    return this.assessConfidence(userId, { submittedAt, config });
  }

  /**
   * Clear live buffered keystrokes without deleting enrolled user profiles.
   */
  public resetSession(): void {
    this.extractor.reset();
    this.answerTracker.reset();
    this.lastAnalyzedSampleCount = 0;
  }

  public getConfig(): ResolvedTypingPatternAIConfig {
    return { ...this.config };
  }

  /**
   * Export all enrolled biometric profiles and trained autoencoders as a serializable snapshot.
   */
  public exportModel(): ModelSnapshot {
    const biometricProfiles = this.profiler.exportProfiles();
    const users: Record<string, EnrolledUserSnapshot> = {};

    for (const [userId, biometric] of Object.entries(biometricProfiles)) {
      const ae = this.autoencoders.get(userId);
      users[userId] = {
        userId,
        biometric,
        autoencoder: ae ? ae.toSnapshot() : null,
      };
    }

    return {
      version: '1.0.0',
      createdAt: Date.now(),
      config: { ...this.config },
      users,
    };
  }

  /**
   * Restore enrolled user profiles and trained autoencoders from a ModelSnapshot.
   */
  public importModel(snapshot: ModelSnapshot): void {
    if (!snapshot || typeof snapshot !== 'object' || !snapshot.users || typeof snapshot.users !== 'object') {
      throw new Error('Invalid ModelSnapshot: missing users map');
    }

    const profiles: Record<string, BiometricProfileSnapshot> = {};
    const restoredAutoencoders = new Map<string, TypingAutoencoder>();

    for (const [userId, entry] of Object.entries(snapshot.users)) {
      if (!entry || !entry.biometric) {
        throw new Error(`Invalid EnrolledUserSnapshot for user "${userId}"`);
      }
      profiles[userId] = entry.biometric;
      if (entry.autoencoder !== null && entry.autoencoder !== undefined) {
        const aeSnapshot: AutoencoderSnapshot = entry.autoencoder;
        restoredAutoencoders.set(userId, TypingAutoencoder.fromSnapshot(aeSnapshot));
      }
    }

    this.profiler.importProfiles(profiles, true);
    this.autoencoders.clear();
    for (const [userId, ae] of restoredAutoencoders.entries()) {
      this.autoencoders.set(userId, ae);
    }

    if (this.activeUserId !== null && !this.profiler.hasUser(this.activeUserId)) {
      this.activeUserId = null;
    }
  }

  public exportJSON(): string {
    return JSON.stringify(this.exportModel());
  }

  public importJSON(json: string): void {
    let parsed: unknown;
    try {
      parsed = JSON.parse(json);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      throw new Error(`Invalid model JSON: ${message}`);
    }
    this.importModel(parsed as ModelSnapshot);
  }

  private extractEnrollmentWindows(options?: EnrollmentOptions): TypingFeatureVector[] {
    if (options?.events && options.events.length > 0) {
      const tempExtractor = new KeystrokeFeatureExtractor(this.config);
      for (let i = 0; i < options.events.length; i++) {
        tempExtractor.processEvent(options.events[i]);
      }
      const windows = tempExtractor.extractSlidingWindows();
      if (windows.length > 0) {
        return windows;
      }
      const fallback = tempExtractor.extractLatestVector();
      return fallback ? [fallback] : [];
    }

    if (options?.useBufferedSamples ?? true) {
      const windows = this.extractor.extractSlidingWindows();
      if (windows.length > 0) {
        return windows;
      }
      const fallback = this.extractor.extractLatestVector();
      return fallback ? [fallback] : [];
    }

    return [];
  }

  private isAnomalyResult(result: PatternAnalysisResult): boolean {
    if (result.verification?.status === 'anomaly') {
      return true;
    }
    const { pattern, botProbability, confidence } = result.classification;
    if (pattern === 'synthetic_bot' && botProbability >= this.config.anomalyThreshold) {
      return true;
    }
    if (pattern === 'erratic' && confidence >= this.config.anomalyThreshold) {
      return true;
    }
    return false;
  }
}
