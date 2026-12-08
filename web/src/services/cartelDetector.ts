/**
 * File: web/src/services/cartelDetector.ts
 * Role: Adversarial Cartel Defense Engine (Browser Runtime)
 * Description: Implements two-pass outlier-masked Gaussian spatial neighbor consensus
 * filtering matching src/routing/adversarial_defense.py and computes real post-arrival
 * clearing price impacts via solveSingleOriginWardrop.
 * Dependencies: ../types/index.ts, ./frankWolfeSolver.ts
 */

import type { CartelAnalysis } from '../types';
import { inverseDemandFunction, solveSingleOriginWardrop } from './frankWolfeSolver';

const INTER_MANDI_DISTANCES = [
  [0.0, 148.0, 233.0, 254.0],
  [148.0, 0.0, 375.0, 395.0],
  [233.0, 375.0, 0.0, 234.0],
  [254.0, 395.0, 234.0, 0.0],
];

const SIGMA_KM = 180.0;
const SPATIAL_WEIGHTS = INTER_MANDI_DISTANCES.map((row) =>
  row.map((d) => Math.exp(-(d * d) / (2.0 * SIGMA_KM * SIGMA_KM)))
);

function weightedMedian(values: number[], weights: number[]): number {
  const pairs: Array<{ v: number; w: number }> = [];
  for (let i = 0; i < values.length; i++) {
    if (weights[i] > 1e-8) pairs.push({ v: values[i], w: weights[i] });
  }
  if (pairs.length === 0) return 0.0;
  pairs.sort((a, b) => a.v - b.v);
  const totalW = pairs.reduce((acc, p) => acc + p.w, 0);
  let cum = 0.0;
  for (const p of pairs) {
    cum += p.w;
    if (cum >= 0.5 * totalW) return p.v;
  }
  return pairs[pairs.length - 1].v;
}

export function evaluateCartelConsensus(
  pumpPct: number = 60,
  divergenceThresholdPct: number = 35
): CartelAnalysis {
  const marketNames = ['Pune APMC', 'Vashi (Mumbai) APMC', 'Kolhapur APMC', 'Solapur APMC'];
  const authenticPrices = [25000.0, 26500.0, 22000.0, 19500.0];
  const capacities = [600.0, 500.0, 350.0, 300.0];
  const originDistances = [90.0, 175.0, 240.0, 260.0];
  const totalVolume = 900.0;
  const threshold = divergenceThresholdPct / 100.0;

  const reportedPrices = [
    Math.round(authenticPrices[0] * (1.0 + pumpPct / 100.0)),
    authenticPrices[1],
    authenticPrices[2],
    authenticPrices[3],
  ];

  const n = marketNames.length;
  // Pass 1: Robust weighted median per node to isolate outliers
  const pass1Medians = new Array<number>(n).fill(0);
  const suspects = new Array<boolean>(n).fill(false);
  for (let i = 0; i < n; i++) {
    const rowW = SPATIAL_WEIGHTS[i].map((w, j) => (i === j ? 0.0 : w));
    const med = weightedMedian(reportedPrices, rowW);
    pass1Medians[i] = med;
    if (med > 1e-4 && (reportedPrices[i] - med) / med > threshold) {
      suspects[i] = true;
    }
  }

  // Pass 2: Clean neighbor consensus excluding flagged outliers
  const consensusPrices: number[] = [];
  const divergencePcts: number[] = [];
  const flags: boolean[] = [];
  const sanitizedPrices: number[] = [];

  for (let i = 0; i < n; i++) {
    let wSum = 0.0;
    let wpSum = 0.0;
    for (let j = 0; j < n; j++) {
      if (i !== j && !suspects[j]) {
        const w = SPATIAL_WEIGHTS[i][j];
        wSum += w;
        wpSum += w * reportedPrices[j];
      }
    }
    const consensus = wSum > 1e-6 ? wpSum / wSum : pass1Medians[i];
    consensusPrices.push(Math.round(consensus * 100) / 100);

    const div = consensus > 1e-4 ? (reportedPrices[i] - consensus) / consensus : 0.0;
    divergencePcts.push(Math.round(div * 1000) / 10);

    const isManipulated = div > threshold;
    flags.push(isManipulated);
    if (isManipulated) {
      sanitizedPrices.push(Math.round(consensus * (1.0 + threshold * 0.15)));
    } else {
      sanitizedPrices.push(reportedPrices[i]);
    }
  }

  // Physical routing & post-arrival clearing price comparison
  const naiveSplit = solveSingleOriginWardrop(reportedPrices, capacities, originDistances, totalVolume);
  const defendedSplit = solveSingleOriginWardrop(sanitizedPrices, capacities, originDistances, totalVolume);

  const naivePuneVol = naiveSplit[0] * totalVolume;
  const defendedPuneVol = defendedSplit[0] * totalVolume;
  const naivePuneClearingPrice = Math.round(
    inverseDemandFunction(authenticPrices[0], naivePuneVol, capacities[0])
  );
  const defendedPuneClearingPrice = Math.round(
    inverseDemandFunction(authenticPrices[0], defendedPuneVol, capacities[0])
  );
  const naiveCrashPct =
    Math.round(((naivePuneClearingPrice - authenticPrices[0]) / authenticPrices[0]) * 1000) / 10;

  return {
    marketNames,
    reportedPrices,
    consensusPrices,
    sanitizedPrices,
    divergencePcts,
    flags,
    naivePuneAllocPct: Math.round(naiveSplit[0] * 1000) / 10,
    defendedPuneAllocPct: Math.round(defendedSplit[0] * 1000) / 10,
    naivePuneClearingPrice,
    defendedPuneClearingPrice,
    naiveCrashPct,
  };
}
