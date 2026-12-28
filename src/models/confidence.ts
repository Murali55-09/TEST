import type {
  AnswerConfidenceAssessment,
  AnswerConfidenceConfig,
  AnswerConfidenceLabel,
  AnswerConfidenceSubScores,
  AnswerSessionMetrics,
  BiometricProfileSnapshot,
  TypingFeatureVector,
} from '../types';
import { classifyTypingPattern } from './classifier';
import { clamp } from './math';

export interface AssessAnswerConfidenceOptions {
  sessionMetrics?: AnswerSessionMetrics;
  baselineProfile?: BiometricProfileSnapshot | null;
  config?: AnswerConfidenceConfig;
}

const DEFAULT_CONFIDENCE_CONFIG = {
  minKeysForConfidence: 8,
  shortPauseThresholdMs: 600,
  deepPauseThresholdMs: 1200,
  maxFlightMs: 5000,
  backspaceBurstMinLength: 3,
  confidentMaxScore: 0.3,
  neutralMaxScore: 0.48,
  hesitantMaxScore: 0.68,
} as const;

const EMPTY_SESSION_METRICS: AnswerSessionMetrics = {
  totalKeydowns: 0,
  timeToFirstKeyMs: null,
  preSubmitDelayMs: null,
  backspaceBurstCount: 0,
  maxBackspaceBurst: 0,
  navigationEditCount: 0,
  shortPauseCount: 0,
  deepPauseCount: 0,
  postDeletionPauseCount: 0,
  maxPauseMs: 0,
  tempoDriftRatio: 1,
};

// Indices matching FEATURE_NAMES in src/features/extractor.ts
const IDX_DWELL_MEAN = 0;
const IDX_DWELL_STD = 1;
const IDX_DD_MEAN = 3;
const IDX_DD_STD = 4;
const IDX_ROLLOVER_RATE = 11;
const IDX_BACKSPACE_RATE = 12;
const IDX_PAUSE_RATIO = 13;

function computeBaselineShift(
  features: TypingFeatureVector,
  profile: BiometricProfileSnapshot,
): number {
  if (profile.sampleCount <= 0 || profile.featureCount !== features.vector.length) {
    return 0;
  }

  // Only positive deviations in hesitation/tension direction increase shift.
  // sign = +1 means higher than baseline is more hesitant; -1 means lower is more hesitant.
  const directionalChecks: ReadonlyArray<{ idx: number; sign: 1 | -1; weight: number }> = [
    { idx: IDX_DWELL_MEAN, sign: 1, weight: 0.16 },
    { idx: IDX_DWELL_STD, sign: 1, weight: 0.1 },
    { idx: IDX_DD_MEAN, sign: 1, weight: 0.24 },
    { idx: IDX_DD_STD, sign: 1, weight: 0.12 },
    { idx: IDX_ROLLOVER_RATE, sign: -1, weight: 0.08 },
    { idx: IDX_BACKSPACE_RATE, sign: 1, weight: 0.15 },
    { idx: IDX_PAUSE_RATIO, sign: 1, weight: 0.15 },
  ];

  let weightedPosZ = 0;
  let totalWeight = 0;

  for (const check of directionalChecks) {
    const mu = profile.mean[check.idx];
    const empiricalStd =
      profile.sampleCount > 1
        ? Math.sqrt(Math.max(0, profile.m2[check.idx] / (profile.sampleCount - 1)))
        : 0;
    const floor =
      check.idx === IDX_BACKSPACE_RATE || check.idx === IDX_PAUSE_RATIO || check.idx === IDX_ROLLOVER_RATE
        ? 0.05
        : Math.max(0.12 * Math.abs(mu), 8);
    const scale = Math.max(empiricalStd, floor);
    const rawZ = ((features.vector[check.idx] - mu) * check.sign) / scale;
    const posZ = clamp(rawZ, 0, 4);
    weightedPosZ += posZ * check.weight;
    totalWeight += check.weight;
  }

  const avgPosZ = totalWeight > 0 ? weightedPosZ / totalWeight : 0;
  return clamp(avgPosZ / 2.2, 0, 1);
}

/**
 * Assess behavioral confidence vs. hesitation/nervousness for an answer window.
 *
 * Combines existing 16-dimensional keystroke features with optional answer-level
 * session signals (TTFK, backspace bursts, navigation edits, tiered pauses,
 * tempo drift, pre-submit delay) and optional personal baseline calibration.
 */
export function assessAnswerConfidence(
  features: TypingFeatureVector | null,
  options?: AssessAnswerConfidenceOptions,
): AnswerConfidenceAssessment {
  const cfg = {
    ...DEFAULT_CONFIDENCE_CONFIG,
    ...options?.config,
  };
  const session = options?.sessionMetrics ?? EMPTY_SESSION_METRICS;
  const profile = options?.baselineProfile ?? null;
  const calibrated =
    profile !== null &&
    profile.sampleCount > 0 &&
    features !== null &&
    profile.featureCount === features.vector.length;

  const emptySubScores: AnswerConfidenceSubScores = {
    pauseBurden: 0,
    revisionBurden: 0,
    motorTension: 0,
    instability: 0,
    latencyBurden: 0,
    baselineShift: 0,
  };

  if (features === null || features.keyCount < cfg.minKeysForConfidence) {
    return {
      label: 'insufficient_data',
      confidenceScore: 0,
      nervousnessScore: 0,
      assessmentConfidence: 0,
      calibrated,
      botWarning: false,
      subScores: emptySubScores,
      sessionMetrics: { ...session },
      reasons: ['insufficient_keystrokes'],
    };
  }

  const m = features.metrics;
  const dwellCv = m.dwellMean > 1e-3 ? m.dwellStd / m.dwellMean : 0;
  const ddCv = m.ddMean > 1e-3 ? m.ddStd / m.ddMean : 0;
  const transitions = Math.max(1, features.keyCount - 1);

  const classification = classifyTypingPattern(features, cfg.minKeysForConfidence);
  const botWarning = classification.botProbability >= 0.65;

  // 1. Pause burden
  const pauseRatioScore = clamp((m.pauseRatio - 0.06) / 0.3, 0, 1);
  const deepPauseRateScore = clamp(session.deepPauseCount / Math.max(1, transitions * 0.16), 0, 1);
  const postDelPauseScore = clamp(session.postDeletionPauseCount / 2, 0, 1);
  const maxPauseScore = clamp((session.maxPauseMs - 900) / 1900, 0, 1);
  const hasSessionPauses =
    session.deepPauseCount > 0 || session.shortPauseCount > 0 || session.maxPauseMs > 0;
  const pauseBurden = hasSessionPauses
    ? clamp(
        0.4 * pauseRatioScore +
          0.3 * deepPauseRateScore +
          0.15 * postDelPauseScore +
          0.15 * maxPauseScore,
        0,
        1,
      )
    : pauseRatioScore;

  // 2. Revision burden
  const bsRateScore = clamp((m.backspaceRate - 0.04) / 0.18, 0, 1);
  const bsBurstScore = clamp(session.backspaceBurstCount / 2, 0, 1);
  const maxBurstScore =
    session.maxBackspaceBurst >= cfg.backspaceBurstMinLength
      ? clamp((session.maxBackspaceBurst - (cfg.backspaceBurstMinLength - 1)) / 4, 0, 1)
      : 0;
  const navEditScore = clamp(session.navigationEditCount / 3, 0, 1);
  const revisionBurden = clamp(
    0.45 * bsRateScore + 0.25 * bsBurstScore + 0.15 * maxBurstScore + 0.15 * navEditScore,
    0,
    1,
  );

  // 3. Motor tension / slowness
  const dwellTension = clamp((m.dwellMean - 115) / 95, 0, 1);
  const ddSlowness = clamp((m.ddMean - 220) / 280, 0, 1);
  const lowRollover = clamp((0.22 - m.rolloverRate) / 0.22, 0, 1);
  const deceleration = clamp((session.tempoDriftRatio - 1.1) / 0.5, 0, 1);
  const motorTension = clamp(
    0.34 * dwellTension + 0.34 * ddSlowness + 0.18 * lowRollover + 0.14 * deceleration,
    0,
    1,
  );

  // 4. Timing instability
  const ddInstability = clamp((ddCv - 0.3) / 0.4, 0, 1);
  const dwellInstability = clamp((dwellCv - 0.28) / 0.35, 0, 1);
  const udInstability = clamp((m.udStd - 95) / 160, 0, 1);
  const instability = clamp(
    0.45 * ddInstability + 0.35 * dwellInstability + 0.2 * udInstability,
    0,
    1,
  );

  // 5. Boundary latency burden (TTFK & pre-submit delay)
  const hasTtfk = session.timeToFirstKeyMs !== null;
  const hasPreSubmit = session.preSubmitDelayMs !== null;
  const ttfkScore = hasTtfk ? clamp((session.timeToFirstKeyMs! - 1500) / 5000, 0, 1) : 0;
  const preSubmitScore = hasPreSubmit
    ? clamp((session.preSubmitDelayMs! - 1500) / 4500, 0, 1)
    : 0;
  let latencyBurden = 0;
  if (hasTtfk && hasPreSubmit) {
    latencyBurden = clamp(0.55 * ttfkScore + 0.45 * preSubmitScore, 0, 1);
  } else if (hasTtfk) {
    latencyBurden = ttfkScore;
  } else if (hasPreSubmit) {
    latencyBurden = preSubmitScore;
  }

  // 6. Personal baseline shift
  const baselineShift = calibrated && profile ? computeBaselineShift(features, profile) : 0;

  // Combine into nervousnessScore
  const hasLatency = hasTtfk || hasPreSubmit;
  const rawNervousness = hasLatency
    ? clamp(
        0.26 * pauseBurden +
          0.26 * revisionBurden +
          0.18 * motorTension +
          0.14 * instability +
          0.16 * latencyBurden,
        0,
        1,
      )
    : clamp(
        0.31 * pauseBurden +
          0.31 * revisionBurden +
          0.22 * motorTension +
          0.16 * instability,
        0,
        1,
      );

  const nervousnessScore = calibrated
    ? clamp(
        0.55 * baselineShift +
          0.25 * rawNervousness +
          0.2 * Math.max(revisionBurden, pauseBurden * 0.85, latencyBurden * 0.8),
        0,
        1,
      )
    : rawNervousness;

  const confidenceScore = clamp(1 - nervousnessScore, 0, 1);

  let label: AnswerConfidenceLabel;
  let distanceToBoundary: number;
  if (nervousnessScore < cfg.confidentMaxScore) {
    label = 'confident';
    distanceToBoundary = cfg.confidentMaxScore - nervousnessScore;
  } else if (nervousnessScore < cfg.neutralMaxScore) {
    label = 'neutral';
    distanceToBoundary = Math.min(
      nervousnessScore - cfg.confidentMaxScore,
      cfg.neutralMaxScore - nervousnessScore,
    );
  } else if (nervousnessScore < cfg.hesitantMaxScore) {
    label = 'hesitant';
    distanceToBoundary = Math.min(
      nervousnessScore - cfg.neutralMaxScore,
      cfg.hesitantMaxScore - nervousnessScore,
    );
  } else {
    label = 'nervous';
    distanceToBoundary = nervousnessScore - cfg.hesitantMaxScore;
  }

  const sampleFactor = clamp((features.keyCount - cfg.minKeysForConfidence + 4) / 20, 0.4, 1);
  const boundaryFactor = clamp(0.45 + distanceToBoundary * 2.2, 0.45, 1);
  const calibrationBonus = calibrated ? 0.08 : 0;
  const assessmentConfidence = clamp(sampleFactor * boundaryFactor + calibrationBonus, 0, 1);

  const reasons = collectConfidenceReasons({
    label,
    calibrated,
    botWarning,
    m,
    session,
    subScores: {
      pauseBurden,
      revisionBurden,
      motorTension,
      instability,
      latencyBurden,
      baselineShift,
    },
  });

  return {
    label,
    confidenceScore,
    nervousnessScore,
    assessmentConfidence,
    calibrated,
    botWarning,
    subScores: {
      pauseBurden,
      revisionBurden,
      motorTension,
      instability,
      latencyBurden,
      baselineShift,
    },
    sessionMetrics: { ...session },
    reasons,
  };
}

function collectConfidenceReasons(input: {
  label: AnswerConfidenceLabel;
  calibrated: boolean;
  botWarning: boolean;
  m: TypingFeatureVector['metrics'];
  session: AnswerSessionMetrics;
  subScores: AnswerConfidenceSubScores;
}): string[] {
  const { label, calibrated, botWarning, m, session, subScores } = input;
  const reasons: string[] = [];

  if (botWarning) {
    reasons.push('synthetic_bot_warning');
  }
  if (calibrated && subScores.baselineShift >= 0.45) {
    reasons.push('slower_or_more_hesitant_than_baseline');
  } else if (calibrated && subScores.baselineShift <= 0.15) {
    reasons.push('consistent_with_personal_baseline');
  }
  if (session.timeToFirstKeyMs !== null && session.timeToFirstKeyMs >= 2500) {
    reasons.push('elevated_thinking_latency');
  }
  if (session.preSubmitDelayMs !== null && session.preSubmitDelayMs >= 2500) {
    reasons.push('pre_submit_hesitation');
  }
  if (session.deepPauseCount > 0) {
    reasons.push('deep_mid_answer_pauses');
  } else if (m.pauseRatio >= 0.18) {
    reasons.push('elevated_pause_ratio');
  }
  if (session.postDeletionPauseCount > 0) {
    reasons.push('pause_after_deletion');
  }
  if (session.backspaceBurstCount > 0) {
    reasons.push('multiple_backspace_bursts');
  } else if (m.backspaceRate >= 0.1) {
    reasons.push('elevated_backspace_rate');
  }
  if (session.navigationEditCount > 0) {
    reasons.push('cursor_revision_edits');
  }
  if (session.tempoDriftRatio >= 1.25) {
    reasons.push('decelerating_tempo');
  }
  if (subScores.instability >= 0.45) {
    reasons.push('erratic_keystroke_rhythm');
  }
  if (label === 'confident') {
    if (m.rolloverRate >= 0.15) {
      reasons.push('fluid_rollover_cadence');
    }
    if (m.pauseRatio < 0.1 && m.backspaceRate < 0.06) {
      reasons.push('minimal_pauses_and_revisions');
    }
    if (session.timeToFirstKeyMs !== null && session.timeToFirstKeyMs <= 1500) {
      reasons.push('quick_initial_response');
    }
  }

  if (reasons.length === 0) {
    reasons.push(`assessed_${label}`);
  }

  return Array.from(new Set(reasons));
}
