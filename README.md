# typing-pattern-ai

Framework-agnostic, zero-dependency TypeScript AI module for real-time keyboard typing pattern classification, synthetic/bot detection, and biometric keystroke verification.

Purely headless — **zero UI, zero DOM rendering, zero runtime dependencies**. Works seamlessly in browsers (Vanilla JS/TS, React, Vue, Svelte, Angular), Web Workers, Electron, and Node.js / Deno / Bun backends.

## Capabilities

- **16-Dimensional Keystroke Feature Extraction (`KeystrokeFeatureExtractor`)**: Computes dwell times, flight latencies (DD, UD, UU, DU), key rollover rate, WPM/CPM, backspace rate, pause ratio, Goh-Barabasi burstiness, Shannon timing entropy, and per-digraph timing statistics.
- **Behavioral Pattern & Bot Classification (`classifyTypingPattern`)**: Classifies live typing windows into `steady`, `burst`, `hesitant`, `erratic`, `fatigued`, or `synthetic_bot` (macro/scripted injection), plus `insufficient_data` when below threshold.
- **Biometric User Profiling (`BiometricProfiler`)**: Online Welford statistics with floor-stabilized scaled Manhattan & diagonal Mahalanobis distance, cosine similarity, digraph timing distance, and optional adaptive learning.
- **Neural Autoencoder Anomaly Detection (`TypingAutoencoder`)**: Pure-TypeScript 4-layer neural autoencoder trained with Adam optimization and Z-score scaling for per-user behavioral anomaly scoring.
- **Serializable Snapshots**: Export and import enrolled user models and trained autoencoder weights as plain JSON (`exportModel`/`importModel`, `exportJSON`/`importJSON`).

## Installation

```bash
npm install typing-pattern-ai
```

## Quick Start

```ts
import { TypingPatternAI, attachKeyboardListener } from 'typing-pattern-ai';

const ai = new TypingPatternAI({
  windowSize: 20,
  windowStride: 5,
  minKeysForAnalysis: 8,
  privacyMode: true,
});

// Subscribe to stride updates and anomaly alerts
const offPattern = ai.onPattern((result) => {
  console.log(result.classification.pattern, result.classification.confidence);
});

const offAnomaly = ai.onAnomaly((result) => {
  console.warn('Anomaly detected:', result.classification, result.verification);
});

// Attach headless keyboard listener (browser Window/Document/HTMLElement)
const detach = attachKeyboardListener(ai, window);

// After user types enough keys, enroll their baseline profile
const enrollment = ai.enroll('alice');
console.log('Enrolled windows:', enrollment.windowCount);

// Verify live typing against the active/specified user
const verification = ai.verify('alice');
console.log(verification.status, verification.matchScore, verification.anomalyScore);

// On-demand analysis
const analysis = ai.analyzePattern('alice');

// Persist and restore models
const serialized = ai.exportJSON();
ai.importJSON(serialized);

// Clean up listeners
detach();
offPattern();
offAnomaly();
```

## API Reference

### `new TypingPatternAI(config?: TypingPatternAIConfig)`
Key configuration options (with defaults from `DEFAULT_CONFIG`):
- `windowSize` (`20`): Completed keystrokes per sliding feature window.
- `windowStride` (`5`): Keystrokes between automatic stride analyses in `recordEvent`.
- `minKeysForAnalysis` (`8`): Minimum completed keystrokes before producing analysis.
- `privacyMode` (`true`): Hashes key identities using salted FNV-1a (raw text is never stored).
- `privacySalt` (`'typing-pattern-ai-v1'`): Salt used when hashing keys in privacy mode.
- `matchThreshold` (`0.62`): Minimum combined similarity score (`0..1`) to verify a user.
- `anomalyThreshold` (`0.55`): Minimum anomaly score (`0..1`) to flag an anomaly.
- `adaptiveLearning` (`false`): Adaptively refines enrolled user baselines on high-confidence matches.

### Core Methods
- `recordEvent(event: KeystrokeEvent): PatternAnalysisResult | null` — Ingests a single `keydown`/`keyup` event and returns a `PatternAnalysisResult` when a stride boundary is crossed.
- `ingestBatch(events: readonly KeystrokeEvent[]): PatternAnalysisResult` — Ingests an array of events and returns `analyzePattern()`.
- `enroll(userId: string, options?: EnrollmentOptions): EnrollmentResult` — Enrolls a user in `BiometricProfiler` and trains a per-user `TypingAutoencoder` from `options.events` or buffered samples.
- `verify(userId?: string): VerificationResult` — Scores current typing against the enrolled user (`'verified' | 'uncertain' | 'anomaly' | 'unenrolled'`).
- `analyzePattern(userId?: string): PatternAnalysisResult` — Runs `classifyTypingPattern` and (when enrolled) `verify` on the latest window.
- `onPattern(cb)` / `onAnomaly(cb)` — Event subscriptions returning an unsubscribe function.
- `setActiveUser(userId)` / `getActiveUser()` / `listUsers()` / `removeUser(userId)` — Enrolled user management.
- `resetSession()` — Clears the live keystroke buffer without erasing enrolled models.
- `exportModel()` / `importModel(snapshot)` & `exportJSON()` / `importJSON(json)` — Model persistence.

### Headless Event Adapters
- `fromKeyboardEvent(event: KeyboardEventLike, nowFn?: () => number): KeystrokeEvent | null` — Converts DOM, React `SyntheticEvent`, Vue, or synthetic keyboard events into `KeystrokeEvent`.
- `attachKeyboardListener(ai, target?, options?)` — Binds `keydown` and `keyup` listeners to any `EventTargetLike` and returns an `unsubscribe()` function.

## Framework Integration Examples

### Vanilla JS / TypeScript

```ts
import { TypingPatternAI, attachKeyboardListener } from 'typing-pattern-ai';

const ai = new TypingPatternAI();
const inputEl = document.querySelector('#passphrase')!;
const detach = attachKeyboardListener(ai, inputEl, {
  onAnalysis: (result) => console.log(result.classification.pattern),
});
```

### React (Hook / Event Handler)

```tsx
import { useMemo } from 'react';
import { TypingPatternAI, fromKeyboardEvent } from 'typing-pattern-ai';

export function useTypingAI(userId: string) {
  const ai = useMemo(() => new TypingPatternAI(), []);

  const handleKeyEvent = (e: React.KeyboardEvent) => {
    const keystroke = fromKeyboardEvent(e);
    if (keystroke) {
      const result = ai.recordEvent(keystroke);
      if (result) {
        // Consume classification / verification result in app state
      }
    }
  };

  return { ai, handleKeyEvent };
}
```

### Vue 3 (Composable)

```ts
import { onMounted, onUnmounted } from 'vue';
import { TypingPatternAI, attachKeyboardListener } from 'typing-pattern-ai';

export function useTypingPatternAI() {
  const ai = new TypingPatternAI();
  let detach: (() => void) | undefined;

  onMounted(() => {
    detach = attachKeyboardListener(ai, window);
  });

  onUnmounted(() => {
    detach?.();
  });

  return { ai };
}
```

### Node.js Headless Event Stream

```ts
import { TypingPatternAI, type KeystrokeEvent } from 'typing-pattern-ai';

const ai = new TypingPatternAI({ minKeysForAnalysis: 8, windowSize: 16 });

const events: KeystrokeEvent[] = [
  { key: 'h', type: 'keydown', timestamp: 1000 },
  { key: 'h', type: 'keyup', timestamp: 1090 },
  // ...streamed from websocket, IPC, or telemetry log
];

const analysis = ai.ingestBatch(events);
console.log(analysis.classification);
```

## Privacy Mode

When `privacyMode` is enabled (the default: `true`), raw characters typed by the user are **never stored** in dwell samples, flight digraphs, or exported `ModelSnapshot` payloads. Each key is mapped to a coarse category (`alpha`, `digit`, `space`, `backspace`, `punctuation`, `modifier`, `navigation`, `enter`, `other`) paired with a salted 32-bit FNV-1a hex digest (`category:xxxxxxxx`). This preserves digraph timing relationships for biometric matching without retaining plaintext keystrokes.
