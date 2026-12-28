import type { AnswerConfidenceConfig, AnswerSessionMetrics, KeystrokeEvent } from '../types';
import { mean } from './statistics';
import { categorizeKey } from './privacy';

const NON_EDIT_NAV_KEYS = new Set(['tab', 'escape', 'esc']);

export interface AnswerSessionTrackerOptions {
  shortPauseThresholdMs?: number;
  deepPauseThresholdMs?: number;
  maxFlightMs?: number;
  backspaceBurstMinLength?: number;
}

/**
 * Privacy-preserving tracker for answer-scoped typing behavior.
 *
 * Stores only key categories and timing counters — never raw characters —
 * to capture thinking latency (TTFK), deletion bursts, cursor navigation edits,
 * tiered pauses, tempo drift, and pre-submit hesitation.
 */
export class AnswerSessionTracker {
  private readonly shortPauseThresholdMs: number;
  private readonly deepPauseThresholdMs: number;
  private readonly maxFlightMs: number;
  private readonly backspaceBurstMinLength: number;

  private questionShownAt: number | null = null;
  private timeToFirstKeyMs: number | null = null;
  private lastKeyDownTime: number | null = null;
  private lastKeyUpTime: number | null = null;
  private lastKeyWasBackspace = false;
  private totalKeydowns = 0;

  private currentBackspaceRun = 0;
  private backspaceBurstCount = 0;
  private maxBackspaceBurst = 0;
  private navigationEditCount = 0;

  private shortPauseCount = 0;
  private deepPauseCount = 0;
  private postDeletionPauseCount = 0;
  private maxPauseMs = 0;
  private ddIntervals: number[] = [];

  constructor(options?: AnswerSessionTrackerOptions | AnswerConfidenceConfig) {
    this.shortPauseThresholdMs =
      options?.shortPauseThresholdMs !== undefined &&
      Number.isFinite(options.shortPauseThresholdMs) &&
      options.shortPauseThresholdMs > 0
        ? options.shortPauseThresholdMs
        : 600;
    this.deepPauseThresholdMs =
      options?.deepPauseThresholdMs !== undefined &&
      Number.isFinite(options.deepPauseThresholdMs) &&
      options.deepPauseThresholdMs > this.shortPauseThresholdMs
        ? options.deepPauseThresholdMs
        : Math.max(1200, this.shortPauseThresholdMs + 400);
    this.maxFlightMs =
      options?.maxFlightMs !== undefined &&
      Number.isFinite(options.maxFlightMs) &&
      options.maxFlightMs > 0
        ? options.maxFlightMs
        : 5000;
    this.backspaceBurstMinLength =
      options?.backspaceBurstMinLength !== undefined &&
      Number.isFinite(options.backspaceBurstMinLength) &&
      options.backspaceBurstMinLength >= 2
        ? Math.floor(options.backspaceBurstMinLength)
        : 3;
  }

  /**
   * Begin tracking a new answer session, optionally supplying the timestamp
   * when the prompt/question was displayed to measure Time-to-First-Key (TTFK).
   */
  public startAnswer(shownAt?: number): void {
    this.reset();
    if (shownAt !== undefined && Number.isFinite(shownAt)) {
      this.questionShownAt = shownAt;
    }
  }

  /**
   * Ingest a single raw keystroke transition event.
   */
  public processEvent(event: KeystrokeEvent): void {
    if (event.repeat === true || !Number.isFinite(event.timestamp)) {
      return;
    }

    if (event.type === 'keyup') {
      if (this.lastKeyUpTime === null || event.timestamp > this.lastKeyUpTime) {
        this.lastKeyUpTime = event.timestamp;
      }
      return;
    }

    if (event.type !== 'keydown') {
      return;
    }

    const category = categorizeKey(event.key, event.code);
    if (category === 'modifier') {
      return;
    }

    this.totalKeydowns += 1;

    if (this.timeToFirstKeyMs === null && this.questionShownAt !== null) {
      this.timeToFirstKeyMs = Math.max(0, event.timestamp - this.questionShownAt);
    }

    if (this.lastKeyDownTime !== null) {
      const dd = event.timestamp - this.lastKeyDownTime;
      if (dd > 0 && dd <= this.maxFlightMs) {
        this.ddIntervals.push(dd);
        if (dd > this.maxPauseMs) {
          this.maxPauseMs = dd;
        }
        if (dd > this.deepPauseThresholdMs) {
          this.deepPauseCount += 1;
          if (this.lastKeyWasBackspace) {
            this.postDeletionPauseCount += 1;
          }
        } else if (dd > this.shortPauseThresholdMs) {
          this.shortPauseCount += 1;
          if (this.lastKeyWasBackspace) {
            this.postDeletionPauseCount += 1;
          }
        }
      }
    }

    if (category === 'backspace') {
      this.currentBackspaceRun += 1;
      if (this.currentBackspaceRun > this.maxBackspaceBurst) {
        this.maxBackspaceBurst = this.currentBackspaceRun;
      }
      if (this.currentBackspaceRun === this.backspaceBurstMinLength) {
        this.backspaceBurstCount += 1;
      }
      this.lastKeyWasBackspace = true;
    } else {
      this.currentBackspaceRun = 0;
      this.lastKeyWasBackspace = false;
    }

    if (category === 'navigation' && !NON_EDIT_NAV_KEYS.has(event.key.trim().toLowerCase())) {
      this.navigationEditCount += 1;
    }

    this.lastKeyDownTime = event.timestamp;
  }

  /**
   * Compute an immutable snapshot of answer-level metrics.
   * Pass `submittedAt` when the user submits the answer to compute `preSubmitDelayMs`.
   */
  public getMetrics(submittedAt?: number): AnswerSessionMetrics {
    let tempoDriftRatio = 1;
    if (this.ddIntervals.length >= 4) {
      const mid = Math.floor(this.ddIntervals.length / 2);
      const firstMean = mean(this.ddIntervals.slice(0, mid));
      const secondMean = mean(this.ddIntervals.slice(mid));
      if (firstMean > 1e-3 && Number.isFinite(secondMean)) {
        tempoDriftRatio = secondMean / firstMean;
      }
    }

    let preSubmitDelayMs: number | null = null;
    if (
      submittedAt !== undefined &&
      Number.isFinite(submittedAt) &&
      this.lastKeyUpTime !== null
    ) {
      preSubmitDelayMs = Math.max(0, submittedAt - this.lastKeyUpTime);
    }

    return {
      totalKeydowns: this.totalKeydowns,
      timeToFirstKeyMs: this.timeToFirstKeyMs,
      preSubmitDelayMs,
      backspaceBurstCount: this.backspaceBurstCount,
      maxBackspaceBurst: this.maxBackspaceBurst,
      navigationEditCount: this.navigationEditCount,
      shortPauseCount: this.shortPauseCount,
      deepPauseCount: this.deepPauseCount,
      postDeletionPauseCount: this.postDeletionPauseCount,
      maxPauseMs: this.maxPauseMs,
      tempoDriftRatio,
    };
  }

  /**
   * Reset all tracked counters and timestamps for the next answer.
   */
  public reset(): void {
    this.questionShownAt = null;
    this.timeToFirstKeyMs = null;
    this.lastKeyDownTime = null;
    this.lastKeyUpTime = null;
    this.lastKeyWasBackspace = false;
    this.totalKeydowns = 0;
    this.currentBackspaceRun = 0;
    this.backspaceBurstCount = 0;
    this.maxBackspaceBurst = 0;
    this.navigationEditCount = 0;
    this.shortPauseCount = 0;
    this.deepPauseCount = 0;
    this.postDeletionPauseCount = 0;
    this.maxPauseMs = 0;
    this.ddIntervals = [];
  }
}
