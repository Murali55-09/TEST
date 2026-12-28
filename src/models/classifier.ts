import type {
  ActivePatternLabel,
  PatternClassification,
  TypingFeatureVector,
} from '../types';
import { clamp, sigmoid } from './math';

const HUMAN_LABELS: readonly Exclude<ActivePatternLabel, 'synthetic_bot'>[] = [
  'steady',
  'burst',
  'hesitant',
  'erratic',
  'fatigued',
];

function gaussianBell(value: number, center: number, width: number): number {
  const z = (value - center) / width;
  return Math.exp(-0.5 * z * z);
}

function softmaxHuman(
  logits: Record<Exclude<ActivePatternLabel, 'synthetic_bot'>, number>,
): Record<Exclude<ActivePatternLabel, 'synthetic_bot'>, number> {
  let maxLogit = -Infinity;
  for (const label of HUMAN_LABELS) {
    if (logits[label] > maxLogit) {
      maxLogit = logits[label];
    }
  }

  const exps: Record<Exclude<ActivePatternLabel, 'synthetic_bot'>, number> = {
    steady: 0,
    burst: 0,
    hesitant: 0,
    erratic: 0,
    fatigued: 0,
  };

  let sumExp = 0;
  for (const label of HUMAN_LABELS) {
    const val = Math.exp(logits[label] - maxLogit);
    exps[label] = val;
    sumExp += val;
  }

  if (sumExp <= 0) {
    for (const label of HUMAN_LABELS) {
      exps[label] = 1 / HUMAN_LABELS.length;
    }
    return exps;
  }

  for (const label of HUMAN_LABELS) {
    exps[label] /= sumExp;
  }
  return exps;
}

/**
 * Classify a typing feature window into one of six active behavioral/bot
 * patterns (or 'insufficient_data' when keyCount is below threshold).
 */
export function classifyTypingPattern(
  features: TypingFeatureVector | null,
  minKeysForAnalysis = 8,
): PatternClassification {
  if (features === null || features.keyCount < minKeysForAnalysis) {
    return {
      pattern: 'insufficient_data',
      confidence: 0,
      botProbability: 0,
      humanScore: 0,
      scores: {
        steady: 0,
        burst: 0,
        hesitant: 0,
        erratic: 0,
        fatigued: 0,
        synthetic_bot: 0,
      },
      reasons: ['insufficient_keystrokes'],
    };
  }

  const m = features.metrics;
  const dwellCv = m.dwellMean > 1e-3 ? m.dwellStd / m.dwellMean : 0;
  const ddCv = m.ddMean > 1e-3 ? m.ddStd / m.ddMean : 0;

  // 1. Synthetic / macro / bot detection
  const lowEntropyScore = clamp((0.85 - m.timingEntropy) / 0.75, 0, 1);
  const uniformDwellScore = Math.max(
    clamp((0.06 - dwellCv) / 0.055, 0, 1),
    m.dwellStd < 3 ? clamp((3 - m.dwellStd) / 3, 0.5, 1) : 0,
  );
  const uniformDdScore = Math.max(
    clamp((0.07 - ddCv) / 0.06, 0, 1),
    m.ddStd < 4 ? clamp((4 - m.ddStd) / 4, 0.5, 1) : 0,
  );
  const instantKeyScore = m.dwellMean < 10 ? clamp((10 - m.dwellMean) / 10, 0, 1) : 0;
  const superhumanSpeedScore =
    m.wpm > 240
      ? 1
      : m.wpm > 160 && (ddCv < 0.15 || dwellCv < 0.15)
        ? clamp((m.wpm - 150) / 80, 0.45, 1)
        : 0;
  const noRolloverUniformBonus =
    m.rolloverRate <= 0.01 && (ddCv < 0.08 || m.timingEntropy < 0.9) ? 1 : 0;

  const botLogit =
    -3.2 +
    2.6 * lowEntropyScore +
    2.2 * uniformDwellScore +
    2.4 * uniformDdScore +
    1.4 * noRolloverUniformBonus +
    2.8 * instantKeyScore +
    2.6 * superhumanSpeedScore;

  const botProbability = clamp(sigmoid(botLogit), 0, 1);
  const humanScore = clamp(1 - botProbability, 0, 1);

  // 2. Human behavioral pattern logits
  // Steady: balanced WPM (25-110), low pause ratio, low backspace rate, healthy CV (0.12-0.45)
  const wpmFit =
    m.wpm >= 25 && m.wpm <= 110
      ? 1
      : m.wpm < 25
        ? clamp(m.wpm / 25, 0, 1)
        : clamp(1 - (m.wpm - 110) / 60, 0.2, 1);
  const steadyPauseFit = clamp(1 - m.pauseRatio / 0.28, 0, 1);
  const steadyErrFit = clamp(1 - m.backspaceRate / 0.2, 0, 1);
  const steadyCvFit =
    0.6 * gaussianBell(ddCv, 0.26, 0.18) + 0.4 * gaussianBell(dwellCv, 0.22, 0.15);
  const steadyBurstFit = clamp(1 - Math.max(0, m.burstiness - 0.1) / 0.3, 0, 1);
  const steadyEnergyFit = clamp(1 - Math.max(0, m.dwellMean - 135) / 90, 0.25, 1);
  const steadyLogit =
    3.4 *
    (0.28 * wpmFit +
      0.22 * steadyPauseFit +
      0.18 * steadyErrFit +
      0.2 * steadyCvFit +
      0.12 * steadyBurstFit) *
    steadyEnergyFit;

  // Burst: high burstiness (> 0.2), high speed/rollover in active bursts mixed with pauses
  const burstMagnitude = clamp((m.burstiness - 0.05) / 0.4, 0, 1);
  const burstActivity = Math.max(
    clamp((m.wpm - 40) / 50, 0, 1),
    clamp(m.rolloverRate / 0.32, 0, 1),
  );
  const burstContrast = Math.max(
    clamp(m.pauseRatio / 0.24, 0, 1),
    clamp((ddCv - 0.25) / 0.4, 0, 1),
  );
  const burstLogit =
    3.4 * (0.54 * burstMagnitude + 0.26 * burstActivity + 0.2 * burstContrast) +
    (m.burstiness > 0.2 ? 0.55 : 0);

  // Hesitant: high pauseRatio, elevated ddMean/udMean, lower WPM, normal dwell
  const hesitantPauses = clamp((m.pauseRatio - 0.08) / 0.32, 0, 1);
  const hesitantFlight = Math.max(
    clamp((m.ddMean - 220) / 340, 0, 1),
    clamp((m.udMean - 150) / 290, 0, 1),
  );
  const hesitantLowWpm = clamp((45 - m.wpm) / 30, 0, 1);
  const hesitantLowRoll = clamp((0.18 - m.rolloverRate) / 0.18, 0, 1);
  const hesitantDwellPenalty = clamp(1 - Math.max(0, m.dwellMean - 145) / 100, 0.45, 1);
  const hesitantLogit =
    3.4 *
    (0.38 * hesitantPauses +
      0.32 * hesitantFlight +
      0.2 * hesitantLowWpm +
      0.1 * hesitantLowRoll) *
    hesitantDwellPenalty;

  // Erratic: high backspaceRate, very high ddStd/dwellStd (CV > 0.65)
  const erraticBs = clamp((m.backspaceRate - 0.05) / 0.2, 0, 1);
  const erraticVar = Math.max(
    clamp((ddCv - 0.4) / 0.4, 0, 1),
    clamp((dwellCv - 0.35) / 0.4, 0, 1),
  );
  const erraticUd = clamp((m.udStd - 100) / 180, 0, 1);
  const erraticBurstDampen =
    m.burstiness > 0.22 && m.backspaceRate < 0.08 && dwellCv < 0.35 ? 0.55 : 1;
  const erraticLogit =
    3.4 * (0.45 * erraticBs + 0.42 * erraticVar + 0.13 * erraticUd) * erraticBurstDampen;

  // Fatigued: elevated dwellMean + elevated ddMean + rising variance / pauses / corrections
  const fatiguedDwell = clamp((m.dwellMean - 125) / 90, 0, 1);
  const fatiguedDd = clamp((m.ddMean - 230) / 240, 0, 1);
  const fatiguedStrain =
    0.4 * clamp((ddCv - 0.22) / 0.38, 0, 1) +
    0.3 * clamp(m.pauseRatio / 0.32, 0, 1) +
    0.3 * clamp(m.backspaceRate / 0.18, 0, 1);
  const fatiguedBothBonus = m.dwellMean > 140 && m.ddMean > 260 ? 0.55 : 0;
  const fatiguedLogit =
    3.4 * (0.46 * fatiguedDwell + 0.3 * fatiguedDd + 0.24 * fatiguedStrain) +
    fatiguedBothBonus;

  const humanProbs = softmaxHuman({
    steady: steadyLogit,
    burst: burstLogit,
    hesitant: hesitantLogit,
    erratic: erraticLogit,
    fatigued: fatiguedLogit,
  });

  const scores: Record<ActivePatternLabel, number> = {
    steady: humanProbs.steady * humanScore,
    burst: humanProbs.burst * humanScore,
    hesitant: humanProbs.hesitant * humanScore,
    erratic: humanProbs.erratic * humanScore,
    fatigued: humanProbs.fatigued * humanScore,
    synthetic_bot: botProbability,
  };

  let pattern: ActivePatternLabel;
  let confidence: number;

  if (botProbability >= 0.65) {
    pattern = 'synthetic_bot';
    confidence = botProbability;
  } else {
    let bestLabel: Exclude<ActivePatternLabel, 'synthetic_bot'> = 'steady';
    let bestScore = -1;
    for (const label of HUMAN_LABELS) {
      if (scores[label] > bestScore) {
        bestScore = scores[label];
        bestLabel = label;
      }
    }
    pattern = bestLabel;
    confidence = scores[bestLabel];
  }

  const reasons = collectReasons(pattern, m, dwellCv, ddCv, {
    lowEntropyScore,
    uniformDwellScore,
    uniformDdScore,
    instantKeyScore,
    superhumanSpeedScore,
    noRolloverUniformBonus,
  });

  return {
    pattern,
    confidence: clamp(confidence, 0, 1),
    botProbability,
    humanScore,
    scores,
    reasons,
  };
}

function collectReasons(
  pattern: ActivePatternLabel,
  m: TypingFeatureVector['metrics'],
  dwellCv: number,
  ddCv: number,
  botSignals: {
    lowEntropyScore: number;
    uniformDwellScore: number;
    uniformDdScore: number;
    instantKeyScore: number;
    superhumanSpeedScore: number;
    noRolloverUniformBonus: number;
  },
): string[] {
  const reasons: string[] = [];

  if (m.timingEntropy < 0.65 || botSignals.lowEntropyScore >= 0.4) {
    reasons.push('abnormally_low_timing_entropy');
  }
  if (dwellCv < 0.05 || m.dwellStd < 3 || botSignals.uniformDwellScore >= 0.4) {
    reasons.push('near_zero_dwell_variance');
  }
  if (ddCv < 0.05 || m.ddStd < 4 || botSignals.uniformDdScore >= 0.4) {
    reasons.push('near_zero_flight_variance');
  }
  if (botSignals.instantKeyScore > 0) {
    reasons.push('instantaneous_key_injection');
  }
  if (botSignals.superhumanSpeedScore > 0) {
    reasons.push('superhuman_uniform_speed');
  }
  if (botSignals.noRolloverUniformBonus > 0) {
    reasons.push('zero_rollover_with_uniform_cadence');
  }

  if (pattern === 'steady') {
    reasons.push('balanced_cadence');
    if (ddCv >= 0.1 && ddCv <= 0.45) {
      reasons.push('consistent_human_variance');
    }
    if (m.pauseRatio < 0.15) {
      reasons.push('low_pause_ratio');
    }
  } else if (pattern === 'burst') {
    if (m.burstiness > 0.2) {
      reasons.push('high_burstiness');
    }
    if (m.rolloverRate > 0.2) {
      reasons.push('high_key_rollover');
    }
    if (m.pauseRatio > 0.1) {
      reasons.push('inter_burst_pauses');
    }
  } else if (pattern === 'hesitant') {
    if (m.pauseRatio > 0.15) {
      reasons.push('elevated_pause_ratio');
    }
    if (m.ddMean > 250 || m.udMean > 180) {
      reasons.push('elevated_inter_key_latency');
    }
    if (m.wpm < 40) {
      reasons.push('low_typing_speed');
    }
  } else if (pattern === 'erratic') {
    if (m.backspaceRate > 0.1) {
      reasons.push('elevated_backspace_rate');
    }
    if (ddCv > 0.55 || dwellCv > 0.45) {
      reasons.push('high_timing_variance');
    }
  } else if (pattern === 'fatigued') {
    if (m.dwellMean > 135) {
      reasons.push('elevated_dwell_duration');
    }
    if (m.ddMean > 250) {
      reasons.push('slowed_flight_cadence');
    }
    if (m.backspaceRate > 0.1 || m.pauseRatio > 0.18) {
      reasons.push('fatigue_strain_indicators');
    }
  }

  if (reasons.length === 0) {
    reasons.push(`classified_${pattern}`);
  }

  return Array.from(new Set(reasons));
}
