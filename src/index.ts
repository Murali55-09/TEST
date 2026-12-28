export {
  DEFAULT_CONFIG,
  TypingPatternAI,
  resolveConfig,
  type EnrollmentResult,
} from './sdk/TypingPatternAI';

export {
  attachKeyboardListener,
  fromKeyboardEvent,
  type EventTargetLike,
  type KeyboardAdapterOptions,
  type KeyboardEventLike,
} from './sdk/adapters';

export {
  AnswerSessionTracker,
  type AnswerSessionTrackerOptions,
} from './features/answerSession';
export { FEATURE_NAMES, KeystrokeFeatureExtractor } from './features/extractor';
export { anonymizeKey, buildDigraphId, categorizeKey } from './features/privacy';
export {
  computeBurstiness,
  mean,
  median,
  shannonTimingEntropy,
  stdDev,
} from './features/statistics';

export { BiometricProfiler, type BiometricScoreResult } from './models/biometric';
export { TypingAutoencoder, type TypingAutoencoderOptions } from './models/autoencoder';
export { classifyTypingPattern } from './models/classifier';
export {
  assessAnswerConfidence,
  type AssessAnswerConfidenceOptions,
} from './models/confidence';
export {
  clamp,
  computeFeatureMeanStd,
  cosineSimilarity,
  createSeededRng,
  dot,
  euclideanDistance,
  leakyRelu,
  leakyReluGrad,
  relu,
  sigmoid,
  zScoreNormalize,
} from './models/math';

export type {
  ActivePatternLabel,
  AnswerConfidenceAssessment,
  AnswerConfidenceConfig,
  AnswerConfidenceLabel,
  AnswerConfidenceSubScores,
  AnswerSessionMetrics,
  AutoencoderSnapshot,
  BiometricProfileSnapshot,
  DigraphAggregate,
  DwellSample,
  EnrolledUserSnapshot,
  EnrollmentOptions,
  FlightSample,
  KeyCategory,
  KeyEventType,
  KeystrokeEvent,
  ModelSnapshot,
  PatternAnalysisResult,
  PatternClassification,
  ResolvedTypingPatternAIConfig,
  TypingFeatureVector,
  TypingMetricsSummary,
  TypingPatternAIConfig,
  TypingPatternLabel,
  VerificationResult,
} from './types';
