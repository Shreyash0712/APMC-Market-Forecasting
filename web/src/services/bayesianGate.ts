/**
 * File: web/src/services/bayesianGate.ts
 * Role: Bayesian Residual Disruption Gate (Browser Runtime)
 * Description: Exact TypeScript port of src/explainability/exogenous_gate.py applying
 * log-odds likelihood updates across [Stable, Crash, Spike] given supply disruption S
 * and road accessibility R.
 * Dependencies: ../types/index.ts
 */

import type { BayesianGateResult } from '../types';

function softmax(logits: [number, number, number]): [number, number, number] {
  const m = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - m)) as [number, number, number];
  const s = exps[0] + exps[1] + exps[2];
  return [exps[0] / s, exps[1] / s, exps[2] / s];
}

export function evaluateBayesianGate(
  priorProbs: { Stable: number; Crash: number; Spike: number },
  supplyDisruptionIndex: number,
  roadAccessibility: number = 1.0,
  sensitivity: number = 1.5
): BayesianGateResult {
  const classes: Array<'Stable' | 'Crash' | 'Spike'> = ['Stable', 'Crash', 'Spike'];
  const raw: [number, number, number] = [
    Math.max(0, priorProbs.Stable),
    Math.max(0, priorProbs.Crash),
    Math.max(0, priorProbs.Spike),
  ];
  const rawSum = raw[0] + raw[1] + raw[2];
  const prior: [number, number, number] =
    rawSum > 0 ? [raw[0] / rawSum, raw[1] / rawSum, raw[2] / rawSum] : [1 / 3, 1 / 3, 1 / 3];

  const clippedS = Math.min(1.0, Math.max(-1.0, supplyDisruptionIndex));
  const clippedR = Math.min(1.0, Math.max(0.0, roadAccessibility));
  const effectiveShock = Math.min(1.0, Math.max(-1.0, clippedS + (1.0 - clippedR) * 0.4));

  let posterior: [number, number, number] = prior;
  if (effectiveShock !== 0.0) {
    const logP = prior.map((p) => Math.log(Math.min(1.0, Math.max(1e-6, p)))) as [number, number, number];
    const llr: [number, number, number] =
      effectiveShock > 0
        ? [
            sensitivity * effectiveShock * -0.6,
            sensitivity * effectiveShock * -2.5,
            sensitivity * effectiveShock * 2.2,
          ]
        : [
            sensitivity * Math.abs(effectiveShock) * -0.5,
            sensitivity * Math.abs(effectiveShock) * 2.0,
            sensitivity * Math.abs(effectiveShock) * -2.2,
          ];
    posterior = softmax([logP[0] + llr[0], logP[1] + llr[1], logP[2] + llr[2]]);
  }

  const origIdx = prior.indexOf(Math.max(...prior));
  const updIdx = posterior.indexOf(Math.max(...posterior));

  return {
    originalPrediction: classes[origIdx],
    updatedPrediction: classes[updIdx],
    originalProbs: {
      Stable: Math.round(prior[0] * 10000) / 10000,
      Crash: Math.round(prior[1] * 10000) / 10000,
      Spike: Math.round(prior[2] * 10000) / 10000,
    },
    updatedProbs: {
      Stable: Math.round(posterior[0] * 10000) / 10000,
      Crash: Math.round(posterior[1] * 10000) / 10000,
      Spike: Math.round(posterior[2] * 10000) / 10000,
    },
    overrideOccurred: origIdx !== updIdx,
    effectiveShock: Math.round(effectiveShock * 10000) / 10000,
  };
}
