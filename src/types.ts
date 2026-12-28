export type KeyEventType = 'keydown' | 'keyup';

export type KeyCategory =
  | 'alpha'
  | 'digit'
  | 'space'
  | 'backspace'
  | 'punctuation'
  | 'modifier'
  | 'navigation'
  | 'enter'
  | 'other';

export interface KeystrokeEvent {
  /** Key label (e.g. KeyboardEvent.key) or physical key code. */
  key: string;
  /** Optional physical key code (e.g. KeyboardEvent.code). */
  code?: string;
  /** Event transition type. */
  type: KeyEventType;
  /** Timestamp in milliseconds (epoch ms or performance.now()). */
  timestamp: number;
  /** Ignore auto-repeat keydown events when true. */
  repeat?: boolean;
}

export interface DwellSample {
  category: KeyCategory;
  /** Privacy-safe identifier (hashed/categorized in privacyMode). */
  keyId: string;
  downTime: number;
  upTime: number;
  dwellMs: number;
}

export interface FlightSample {
  digraphId: string;
  /** Keydown[i] - Keydown[i - 1] in ms. */
  ddMs: number;
  /** Keydown[i] - Keyup[i - 1] in ms (negative when keys overlap/rollover). */
  udMs: number;
  /** Keyup[i] - Keyup[i - 1] in ms. */
  uuMs: number;
  /** Keyup[i] - Keydown[i - 1] in ms. */
  duMs: number;
  /** True when next key is pressed before previous key is released. */
  rollover: boolean;
}

export interface TypingMetricsSummary {
  dwellMean: number;
  dwellStd: number;
  dwellMedian: number;
  ddMean: number;
  ddStd: number;
  udMean: number;
  udStd: number;
  uuMean: number;
  duMean: number;
  wpm: number;
  cpm: number;
  rolloverRate: number;
  backspaceRate: number;
  pauseRatio: number;
  burstiness: number;
  timingEntropy: number;
}

export interface DigraphAggregate {
  count: number;
  meanDd: number;
  stdDd: number;
  meanUd: number;
}

export interface TypingFeatureVector {
  /** Fixed 16-dimensional normalized/raw feature vector consumed by ML models. */
  vector: number[];
  featureNames: readonly string[];
  windowStart: number;
  windowEnd: number;
  keyCount: number;
  metrics: TypingMetricsSummary;
  digraphStats: Record<string, DigraphAggregate>;
}

export type TypingPatternLabel =
  | 'steady'
  | 'burst'
  | 'hesitant'
  | 'erratic'
  | 'fatigued'
  | 'synthetic_bot'
  | 'insufficient_data';

export type ActivePatternLabel = Exclude<TypingPatternLabel, 'insufficient_data'>;

export interface PatternClassification {
  pattern: TypingPatternLabel;
  /** Confidence in the winning pattern label (0..1). */
  confidence: number;
  /** Likelihood that input originates from synthetic/macro/bot typing (0..1). */
  botProbability: number;
  /** Likelihood that input originates from natural human typing (0..1). */
  humanScore: number;
  /** Per-class probability/activation scores (0..1). */
  scores: Record<ActivePatternLabel, number>;
  /** Human-readable diagnostic factors explaining the decision. */
  reasons: string[];
}

export interface VerificationResult {
  userId: string;
  isMatch: boolean;
  /** Overall similarity/match score (0..1). */
  matchScore: number;
  /** Overall anomaly score (0..1). */
  anomalyScore: number;
  /** Biometric statistical distance (scaled Manhattan / diagonal Mahalanobis). */
  statisticalDistance: number;
  /** Autoencoder reconstruction error (normalized MSE). */
  autoencoderError: number;
  /** Cosine similarity between live feature vector and user baseline (-1..1). */
  cosineSimilarity: number;
  /** Number of feature windows used during user enrollment. */
  sampleCount: number;
  confidence: number;
  status: 'verified' | 'uncertain' | 'anomaly' | 'unenrolled';
}

export interface PatternAnalysisResult {
  timestamp: number;
  sampleKeyCount: number;
  features: TypingFeatureVector | null;
  classification: PatternClassification;
  verification: VerificationResult | null;
}

export interface TypingPatternAIConfig {
  /** Number of completed keystrokes per sliding feature window. Default: 20. */
  windowSize?: number;
  /** Stride in completed keystrokes between consecutive feature windows. Default: 5. */
  windowStride?: number;
  /** Minimum completed keystrokes before producing classification/verification. Default: 8. */
  minKeysForAnalysis?: number;
  /** Maximum valid dwell duration (ms); longer holds are clipped/ignored as stuck keys. Default: 2000. */
  maxDwellMs?: number;
  /** Maximum flight gap (ms) treated as continuous typing rather than an idle pause. Default: 5000. */
  maxFlightMs?: number;
  /** Inter-key gap (ms) above which an event counts as a hesitation pause. Default: 600. */
  pauseThresholdMs?: number;
  /** When true, raw characters are hashed/categorized and never stored verbatim. Default: true. */
  privacyMode?: boolean;
  /** Optional salt used in privacyMode key hashing. Default: 'typing-pattern-ai-v1'. */
  privacySalt?: string;
  /** Minimum combined matchScore (0..1) to verify an enrolled user. Default: 0.62. */
  matchThreshold?: number;
  /** Minimum anomalyScore (0..1) to trigger an anomaly alert. Default: 0.55. */
  anomalyThreshold?: number;
  /** Hidden layer width for the pure-TS neural autoencoder. Default: 10. */
  autoencoderHiddenSize?: number;
  /** Bottleneck latent width for the pure-TS neural autoencoder. Default: 4. */
  autoencoderBottleneckSize?: number;
  /** Adam learning rate for the neural autoencoder. Default: 0.02. */
  autoencoderLearningRate?: number;
  /** Training epochs per enrollment call. Default: 40. */
  autoencoderEpochs?: number;
  /** Optional deterministic PRNG seed for reproducible training. */
  seed?: number;
  /** Whether high-confidence verified windows adaptively refine the biometric profile. Default: false. */
  adaptiveLearning?: boolean;
}

export interface ResolvedTypingPatternAIConfig {
  windowSize: number;
  windowStride: number;
  minKeysForAnalysis: number;
  maxDwellMs: number;
  maxFlightMs: number;
  pauseThresholdMs: number;
  privacyMode: boolean;
  privacySalt: string;
  matchThreshold: number;
  anomalyThreshold: number;
  autoencoderHiddenSize: number;
  autoencoderBottleneckSize: number;
  autoencoderLearningRate: number;
  autoencoderEpochs: number;
  seed: number;
  adaptiveLearning: boolean;
}

export interface BiometricProfileSnapshot {
  userId: string;
  featureCount: number;
  sampleCount: number;
  mean: number[];
  m2: number[];
  digraphMeans: Record<string, { count: number; meanDd: number; m2Dd: number }>;
  enrolledAt: number;
  updatedAt: number;
}

export interface AutoencoderSnapshot {
  inputSize: number;
  hiddenSize: number;
  bottleneckSize: number;
  learningRate: number;
  featureMean: number[];
  featureStd: number[];
  errorBaselineMean: number;
  errorBaselineStd: number;
  weights: {
    w1: number[][];
    b1: number[];
    w2: number[][];
    b2: number[];
    w3: number[][];
    b3: number[];
    w4: number[][];
    b4: number[];
  };
}

export interface EnrolledUserSnapshot {
  userId: string;
  biometric: BiometricProfileSnapshot;
  autoencoder: AutoencoderSnapshot | null;
}

export interface ModelSnapshot {
  version: string;
  createdAt: number;
  config: ResolvedTypingPatternAIConfig;
  users: Record<string, EnrolledUserSnapshot>;
}

export interface EnrollmentOptions {
  /** Override autoencoder training epochs for this enrollment. */
  epochs?: number;
  /** Use currently buffered events inside the engine. Default: true. */
  useBufferedSamples?: boolean;
  /** Optional explicit batch of keystroke events to enroll from. */
  events?: KeystrokeEvent[];
}

export type AnswerConfidenceLabel =
  | 'confident'
  | 'neutral'
  | 'hesitant'
  | 'nervous'
  | 'insufficient_data';

export interface AnswerSessionMetrics {
  /** Total non-modifier keydown events recorded during this answer session. */
  totalKeydowns: number;
  /** Latency (ms) between question display and the first non-modifier keydown, if known. */
  timeToFirstKeyMs: number | null;
  /** Delay (ms) between the final keyup and answer submission, if known. */
  preSubmitDelayMs: number | null;
  /** Number of consecutive backspace runs reaching the burst threshold (default >= 3). */
  backspaceBurstCount: number;
  /** Longest consecutive backspace run observed in this answer. */
  maxBackspaceBurst: number;
  /** Number of arrow/Home/End/Delete navigation edit keypresses. */
  navigationEditCount: number;
  /** Inter-key gaps between short and deep pause thresholds (default 600–1200 ms). */
  shortPauseCount: number;
  /** Inter-key gaps exceeding the deep pause threshold (default > 1200 ms). */
  deepPauseCount: number;
  /** Pauses occurring immediately after a backspace keypress. */
  postDeletionPauseCount: number;
  /** Longest valid inter-key gap (ms) observed (capped by maxFlightMs). */
  maxPauseMs: number;
  /** Ratio of second-half mean DD to first-half mean DD (> 1.15 means slowing down). */
  tempoDriftRatio: number;
}

export interface AnswerConfidenceSubScores {
  /** Tier-weighted pause frequency, depth, and post-deletion pauses (0..1). */
  pauseBurden: number;
  /** Backspace rate, burst deletions, and cursor navigation edits (0..1). */
  revisionBurden: number;
  /** Elevated dwell, slowed inter-key flight, low rollover, and tempo deceleration (0..1). */
  motorTension: number;
  /** Relative timing variance / instability (0..1). */
  instability: number;
  /** Thinking latency (TTFK) and pre-submit delay burden (0..1). */
  latencyBurden: number;
  /** Positive deviation toward hesitation/tension vs. the user's calm baseline (0..1). */
  baselineShift: number;
}

export interface AnswerConfidenceConfig {
  /** Minimum completed keystrokes before returning an active confidence label. Default: 8. */
  minKeysForConfidence?: number;
  /** Short hesitation pause threshold in ms. Default: 600. */
  shortPauseThresholdMs?: number;
  /** Deep hesitation pause threshold in ms. Default: 1200. */
  deepPauseThresholdMs?: number;
  /** Maximum valid inter-key flight gap in ms. Default: 5000. */
  maxFlightMs?: number;
  /** Minimum consecutive backspaces counted as a revision burst. Default: 3. */
  backspaceBurstMinLength?: number;
  /** Upper nervousnessScore bound for 'confident'. Default: 0.30. */
  confidentMaxScore?: number;
  /** Upper nervousnessScore bound for 'neutral'. Default: 0.48. */
  neutralMaxScore?: number;
  /** Upper nervousnessScore bound for 'hesitant'; >= this is 'nervous'. Default: 0.68. */
  hesitantMaxScore?: number;
}

export interface AnswerConfidenceAssessment {
  label: AnswerConfidenceLabel;
  /** Estimated behavioral confidence score (0..1), complementary to nervousnessScore. */
  confidenceScore: number;
  /** Estimated behavioral hesitation / nervousness score (0..1). */
  nervousnessScore: number;
  /** Strength/reliability of the assessment itself (0..1). */
  assessmentConfidence: number;
  /** True when evaluated relative to an enrolled personal baseline profile. */
  calibrated: boolean;
  /** True when synthetic/macro/bot input is detected (guarding false 'confident' reads). */
  botWarning: boolean;
  subScores: AnswerConfidenceSubScores;
  sessionMetrics: AnswerSessionMetrics;
  reasons: string[];
}
