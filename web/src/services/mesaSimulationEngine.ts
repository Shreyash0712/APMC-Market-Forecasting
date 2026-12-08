/**
 * File: web/src/services/mesaSimulationEngine.ts
 * Role: Macroeconomic Agent-Based Simulation Engine (Browser Runtime)
 * Description: Client-side simulator replicating src/simulation/model.py and agents.py.
 * Uses seeded heterogeneous agent volumes (1-5t), Bernoulli adherence draws conserving
 * total harvest mass, pre-congestion baseline prices for Wardrop routing, and
 * Kahneman-Tversky Prospect Theory loss aversion (lambda=2.25).
 * Dependencies: ../types/index.ts, ./frankWolfeSolver.ts, ../data/researchConstants.ts
 */

import type { SimulationRunResult, SimulationDayRecord } from '../types';
import { ECONOMIC_BASELINES } from '../data/researchConstants';
import {
  calculateTransportCost,
  computeSpoilageFactor,
  inverseDemandFunction,
  solveSingleOriginWardrop,
} from './frankWolfeSolver';

export interface SimConfig {
  numAgents: number;
  horizonDays: number;
  adherenceRatePct: number;
}

function createPrng(seed: number = 42) {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

function applyProspectAversion(
  probs: number[],
  downsideRisks: number[],
  lambda: number = 2.25
): number[] {
  const weighted = probs.map((p, i) => {
    const disutility = lambda * Math.pow(Math.max(0.0, downsideRisks[i]), 0.88) * 0.2;
    return p * Math.max(0.25, 1.0 - disutility);
  });
  const total = weighted.reduce((a, b) => a + b, 0);
  return total > 0 ? weighted.map((w) => w / total) : probs;
}

function computeAgentProfit(
  clearingPrice: number,
  distanceKm: number,
  volumeTonnes: number,
  feeRate: number
): number {
  const effectiveVol = volumeTonnes * computeSpoilageFactor(distanceKm);
  const netRevenue = clearingPrice * effectiveVol * (1.0 - feeRate);
  const transport = calculateTransportCost(distanceKm, volumeTonnes);
  return netRevenue - transport;
}

export function runAgentBasedSimulation(config: SimConfig): SimulationRunResult {
  const { numAgents, horizonDays, adherenceRatePct } = config;
  const adherenceFraction = adherenceRatePct / 100.0;
  const feeRate = ECONOMIC_BASELINES.apmcFeeRateMaharashtra;

  const basePrices = [25000.0, 15000.0, 10000.0];
  const capacities = [500.0, 300.0, 200.0];
  const distances = [120.0, 40.0, 10.0];

  const rng = createPrng(42);
  const agentVolumes = Array.from({ length: numAgents }, () => 1.0 + rng() * 4.0);
  const totalDailyVolume = agentVolumes.reduce((a, b) => a + b, 0);

  let currentPriceBase = [...basePrices];
  let currentPriceWardrop = [...basePrices];
  const downsideRisks = [0.0, 0.0, 0.0];

  const records: SimulationDayRecord[] = [];

  for (let day = 1; day <= horizonDays; day++) {
    // 1. BASELINE HERDING
    let bestBaseIdx = 0;
    for (let i = 1; i < 3; i++) {
      if (currentPriceBase[i] > currentPriceBase[bestBaseIdx]) bestBaseIdx = i;
    }
    const volBase = [0.0, 0.0, 0.0];
    volBase[bestBaseIdx] = totalDailyVolume;
    currentPriceBase = basePrices.map((bp, i) => inverseDemandFunction(bp, volBase[i], capacities[i]));

    const meanBasePrice = (currentPriceBase[0] + currentPriceBase[1] + currentPriceBase[2]) / 3.0;
    const varBase = currentPriceBase.reduce((acc, p) => acc + Math.pow(p - meanBasePrice, 2), 0) / 3.0;
    const pdiBase = Math.sqrt(varBase) / meanBasePrice;

    let totalProfBase = 0.0;
    for (let a = 0; a < numAgents; a++) {
      totalProfBase += computeAgentProfit(
        currentPriceBase[bestBaseIdx],
        distances[bestBaseIdx],
        agentVolumes[a],
        feeRate
      );
    }

    // 2. INTERVENTION: WARDROP + PROSPECT THEORY + ANTICIPATORY BUFFERING
    let highestRawIdx = 0;
    for (let i = 1; i < 3; i++) {
      if (currentPriceWardrop[i] > currentPriceWardrop[highestRawIdx]) highestRawIdx = i;
    }

    const bgVols = [0.0, 0.0, 0.0];
    bgVols[highestRawIdx] = totalDailyVolume * (1.0 - adherenceFraction);
    const compliantVol = totalDailyVolume * adherenceFraction;

    const wardropSplit = solveSingleOriginWardrop(
      basePrices,
      capacities,
      distances,
      compliantVol,
      feeRate,
      ECONOMIC_BASELINES.dieselPriceBenchmark,
      ECONOMIC_BASELINES.truckMileageKmpl,
      Math.abs(ECONOMIC_BASELINES.tomatoPriceElasticityRBI),
      bgVols
    );
    const prospectProbs = applyProspectAversion(wardropSplit, downsideRisks, 2.25);

    const volWardrop = [0.0, 0.0, 0.0];
    const agentChoices = new Array<number>(numAgents);
    for (let a = 0; a < numAgents; a++) {
      let choice: number;
      if (rng() >= adherenceFraction) {
        choice = highestRawIdx;
      } else {
        const r = rng();
        choice = r < prospectProbs[0] ? 0 : r < prospectProbs[0] + prospectProbs[1] ? 1 : 2;
      }
      agentChoices[a] = choice;
      volWardrop[choice] += agentVolumes[a];
    }

    currentPriceWardrop = basePrices.map((bp, i) => inverseDemandFunction(bp, volWardrop[i], capacities[i]));
    for (let i = 0; i < 3; i++) {
      const drop = Math.max(0.0, (basePrices[i] - currentPriceWardrop[i]) / basePrices[i]);
      downsideRisks[i] = 0.7 * downsideRisks[i] + 0.3 * drop;
    }

    const meanWardropPrice = (currentPriceWardrop[0] + currentPriceWardrop[1] + currentPriceWardrop[2]) / 3.0;
    const varWardrop =
      currentPriceWardrop.reduce((acc, p) => acc + Math.pow(p - meanWardropPrice, 2), 0) / 3.0;
    const pdiWardrop = Math.sqrt(varWardrop) / meanWardropPrice;

    let totalProfWardrop = 0.0;
    for (let a = 0; a < numAgents; a++) {
      const c = agentChoices[a];
      totalProfWardrop += computeAgentProfit(currentPriceWardrop[c], distances[c], agentVolumes[a], feeRate);
    }

    records.push({
      day,
      marketAPriceBase: Math.round(currentPriceBase[0]),
      marketBPriceBase: Math.round(currentPriceBase[1]),
      marketCPriceBase: Math.round(currentPriceBase[2]),
      marketAPriceWardrop: Math.round(currentPriceWardrop[0]),
      marketBPriceWardrop: Math.round(currentPriceWardrop[1]),
      marketCPriceWardrop: Math.round(currentPriceWardrop[2]),
      pdiBase: Math.round(pdiBase * 1000) / 1000,
      pdiWardrop: Math.round(pdiWardrop * 1000) / 1000,
      marketAVolumeBase: Math.round(volBase[0]),
      marketAVolumeWardrop: Math.round(volWardrop[0]),
      avgProfitBase: Math.round(totalProfBase / Math.max(1, numAgents)),
      avgProfitWardrop: Math.round(totalProfWardrop / Math.max(1, numAgents)),
    });
  }

  const meanPdiBase = records.reduce((acc, r) => acc + r.pdiBase, 0) / records.length;
  const meanPdiWardrop = records.reduce((acc, r) => acc + r.pdiWardrop, 0) / records.length;
  const volatilityReductionPct = Math.max(0, ((meanPdiBase - meanPdiWardrop) / meanPdiBase) * 100.0);
  const marketAMeanPriceBase = records.reduce((acc, r) => acc + r.marketAPriceBase, 0) / records.length;
  const marketAMeanPriceWardrop = records.reduce((acc, r) => acc + r.marketAPriceWardrop, 0) / records.length;
  const meanProfitBase = records.reduce((acc, r) => acc + r.avgProfitBase, 0) / records.length;
  const meanProfitWardrop = records.reduce((acc, r) => acc + r.avgProfitWardrop, 0) / records.length;

  return {
    records,
    meanPdiBase: Math.round(meanPdiBase * 10000) / 10000,
    meanPdiWardrop: Math.round(meanPdiWardrop * 10000) / 10000,
    volatilityReductionPct: Math.round(volatilityReductionPct * 10) / 10,
    marketAMeanPriceBase: Math.round(marketAMeanPriceBase),
    marketAMeanPriceWardrop: Math.round(marketAMeanPriceWardrop),
    meanProfitBase: Math.round(meanProfitBase),
    meanProfitWardrop: Math.round(meanProfitWardrop),
  };
}
