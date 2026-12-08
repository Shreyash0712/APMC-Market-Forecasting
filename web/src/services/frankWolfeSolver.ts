/**
 * File: web/src/services/frankWolfeSolver.ts
 * Role: Distributed Convex Optimization (Browser Client Engine)
 * Description: Client-side TypeScript implementations of both Single-Origin Wardrop
 * Equilibrium (exact Golden-Section line search on concave Beckmann potential) and
 * Multi-Origin Joint Equilibrium (1D directional-VI bisection), matching Python
 * payoff_functions.py, frank_wolfe.py, and multi_origin_frank_wolfe.py.
 * Dependencies: ../types/index.ts, ../data/researchConstants.ts
 */

import type { MultiOriginResult, FlowAllocation } from '../types';
import {
  ECONOMIC_BASELINES,
  DESTINATION_MANDIS,
  PRODUCTION_BELTS,
  HIGHWAY_DISTANCE_MATRIX_KM,
} from '../data/researchConstants';

const GOLDEN_INV_PHI = (Math.sqrt(5.0) - 1.0) / 2.0;

export function computeSpoilageFactor(distanceKm: number): number {
  const speed = Math.max(1.0, ECONOMIC_BASELINES.averageTruckSpeedKmph);
  const transitHours = distanceKm / speed;
  const loss = transitHours * ECONOMIC_BASELINES.transitSpoilageHourlyRate;
  return Math.min(1.0, Math.max(0.0, 1.0 - loss));
}

export function calculateTransportCost(
  distanceKm: number,
  volumeTonnes: number = 1.0,
  dieselPrice: number = ECONOMIC_BASELINES.dieselPriceBenchmark,
  mileage: number = ECONOMIC_BASELINES.truckMileageKmpl
): number {
  const fuelCostPerKm = dieselPrice / Math.max(0.5, mileage);
  const tripFuelCost = fuelCostPerKm * distanceKm;
  return ECONOMIC_BASELINES.baseLoadingCharge + tripFuelCost * volumeTonnes;
}

export function inverseDemandFunction(
  basePrice: number,
  allocatedVolume: number,
  baselineCapacity: number,
  gamma: number = Math.abs(ECONOMIC_BASELINES.tomatoPriceElasticityRBI)
): number {
  const cap = Math.max(1e-3, baselineCapacity);
  const alloc = Math.max(0.0, allocatedVolume);
  const utilization = alloc / cap;
  if (utilization <= 1.0) {
    return basePrice;
  }
  return basePrice * Math.exp(-gamma * (utilization - 1.0));
}

function computeBeckmannPotential(
  basePrices: number[],
  compliantVolumes: number[],
  capacities: number[],
  spoilageFactors: number[],
  transportCostsPerTonne: number[],
  apmcFeeRate: number,
  backgroundVolumes: number[],
  gamma: number
): number {
  let phi = 0.0;
  for (let i = 0; i < basePrices.length; i++) {
    const cap = Math.max(1e-3, capacities[i]);
    const v = Math.max(0.0, compliantVolumes[i]);
    const u = Math.max(0.0, backgroundVolumes[i] + v);
    const below = Math.min(u, cap);
    let integralP = basePrices[i] * below;
    if (u > cap) {
      if (gamma > 1e-8) {
        const excess = u / cap - 1.0;
        integralP += ((basePrices[i] * cap) / gamma) * (1.0 - Math.exp(-gamma * excess));
      } else {
        integralP += basePrices[i] * (u - cap);
      }
    }
    phi += spoilageFactors[i] * (1.0 - apmcFeeRate) * integralP - transportCostsPerTonne[i] * v;
  }
  return phi;
}

/**
 * Single-origin Wardrop User Equilibrium using exact Golden-Section line search
 * on the concave Beckmann potential with optional rogue background volumes.
 */
export function solveSingleOriginWardrop(
  basePrices: number[],
  capacities: number[],
  distances: number[],
  volume: number,
  apmcFeeRate: number = ECONOMIC_BASELINES.apmcFeeRateMaharashtra,
  dieselPrice: number = ECONOMIC_BASELINES.dieselPriceBenchmark,
  mileage: number = ECONOMIC_BASELINES.truckMileageKmpl,
  gamma: number = Math.abs(ECONOMIC_BASELINES.tomatoPriceElasticityRBI),
  backgroundVolumes?: number[],
  maxIter: number = 200,
  tol: number = 1e-5
): number[] {
  const n = basePrices.length;
  const bg = backgroundVolumes ?? Array.from({ length: n }, () => 0.0);
  const spoilageFactors = distances.map((d) => computeSpoilageFactor(d));
  const transportCosts = distances.map((d) => calculateTransportCost(d, 1.0, dieselPrice, mileage));

  if (volume <= 0 || n === 1) {
    if (n === 1) return [1.0];
    let bestIdx = 0;
    let bestPayoff = -Infinity;
    for (let i = 0; i < n; i++) {
      const p = inverseDemandFunction(basePrices[i], bg[i], capacities[i], gamma);
      const payoff = p * spoilageFactors[i] * (1.0 - apmcFeeRate) - transportCosts[i];
      if (payoff > bestPayoff) {
        bestPayoff = payoff;
        bestIdx = i;
      }
    }
    return Array.from({ length: n }, (_, i) => (i === bestIdx ? 1.0 : 0.0));
  }

  let x = Array.from({ length: n }, () => 1.0 / n);

  for (let k = 0; k < maxIter; k++) {
    const payoffs = x.map((frac, i) => {
      const u = bg[i] + frac * volume;
      const clearP = inverseDemandFunction(basePrices[i], u, capacities[i], gamma);
      return clearP * spoilageFactors[i] * (1.0 - apmcFeeRate) - transportCosts[i];
    });

    let bestIdx = 0;
    let maxPayoff = payoffs[0];
    for (let i = 1; i < n; i++) {
      if (payoffs[i] > maxPayoff) {
        maxPayoff = payoffs[i];
        bestIdx = i;
      }
    }
    const currentExpected = x.reduce((acc, frac, i) => acc + frac * payoffs[i], 0);
    if (maxPayoff - currentExpected < tol) break;

    const evalPhi = (alpha: number) => {
      const candVols = x.map((frac, i) => ((1.0 - alpha) * frac + (i === bestIdx ? alpha : 0.0)) * volume);
      return computeBeckmannPotential(
        basePrices,
        candVols,
        capacities,
        spoilageFactors,
        transportCosts,
        apmcFeeRate,
        bg,
        gamma
      );
    };

    let a = 0.0;
    let b = 1.0;
    let c = b - GOLDEN_INV_PHI * (b - a);
    let d = a + GOLDEN_INV_PHI * (b - a);
    let fc = evalPhi(c);
    let fd = evalPhi(d);
    for (let it = 0; it < 24; it++) {
      if (b - a < 1e-6) break;
      if (fc < fd) {
        a = c;
        c = d;
        fc = fd;
        d = a + GOLDEN_INV_PHI * (b - a);
        fd = evalPhi(d);
      } else {
        b = d;
        d = c;
        fd = fc;
        c = b - GOLDEN_INV_PHI * (b - a);
        fc = evalPhi(c);
      }
    }
    let step = 0.5 * (a + b);
    if (evalPhi(1.0) >= evalPhi(step)) step = 1.0;

    x = x.map((frac, i) => (1.0 - step) * frac + (i === bestIdx ? step : 0.0));
  }

  const total = x.reduce((a, b) => a + Math.max(0, b), 0);
  return total > 0 ? x.map((v) => Math.max(0, v) / total) : Array.from({ length: n }, () => 1.0 / n);
}

/**
 * Computes the joint multi-origin Wardrop User Equilibrium using 1D directional-VI bisection
 * and compares against true independent single-origin Frank-Wolfe routing.
 */
export function solveMultiOriginEquilibrium(
  originVolumes: number[],
  customDistMatrix?: number[][],
  customBasePrices?: number[],
  customCapacities?: number[],
  apmcFeeRate: number = ECONOMIC_BASELINES.apmcFeeRateMaharashtra,
  gamma: number = Math.abs(ECONOMIC_BASELINES.tomatoPriceElasticityRBI),
  dieselPrice: number = ECONOMIC_BASELINES.dieselPriceBenchmark,
  mileage: number = ECONOMIC_BASELINES.truckMileageKmpl,
  maxIter: number = 250,
  tol: number = 1e-2
): MultiOriginResult {
  const startTime = performance.now();
  const numOrigins = originVolumes.length;
  const numDestinations = DESTINATION_MANDIS.length;

  const distMatrix = customDistMatrix || HIGHWAY_DISTANCE_MATRIX_KM;
  const basePrices = customBasePrices || DESTINATION_MANDIS.map((d) => d.basePrice);
  const capacities = customCapacities || DESTINATION_MANDIS.map((d) => d.capacityTonnes);

  const spoilageFactors = distMatrix.map((row) => row.map((d) => computeSpoilageFactor(d)));
  const transportCosts = distMatrix.map((row) =>
    row.map((d) => calculateTransportCost(d, 1.0, dieselPrice, mileage))
  );

  const X: number[][] = Array.from({ length: numOrigins }, (_, o) =>
    Array.from({ length: numDestinations }, () => originVolumes[o] / numDestinations)
  );

  const totalVol = Math.max(1.0, originVolumes.reduce((a, b) => a + b, 0));
  const scaleTol = tol * totalVol;

  let dualityGap = 0;
  let iterations = 0;

  const evalDirectionalResidual = (yCand: number[], D: number[][]) => {
    const pCand = capacities.map((cap, d) => inverseDemandFunction(basePrices[d], yCand[d], cap, gamma));
    let res = 0.0;
    for (let o = 0; o < numOrigins; o++) {
      for (let d = 0; d < numDestinations; d++) {
        const gc = transportCosts[o][d] - spoilageFactors[o][d] * (1.0 - apmcFeeRate) * pCand[d];
        res += gc * D[o][d];
      }
    }
    return res;
  };

  for (let k = 0; k < maxIter; k++) {
    iterations = k + 1;
    const y = Array.from({ length: numDestinations }, (_, d) =>
      X.reduce((sum, row) => sum + row[d], 0)
    );
    const currentPrices = capacities.map((cap, d) => inverseDemandFunction(basePrices[d], y[d], cap, gamma));

    const bestDest = new Array<number>(numOrigins).fill(0);
    let gap = 0.0;
    const D: number[][] = Array.from({ length: numOrigins }, () => new Array(numDestinations).fill(0));

    for (let o = 0; o < numOrigins; o++) {
      let minCost = Infinity;
      let bIdx = 0;
      for (let d = 0; d < numDestinations; d++) {
        const gc = transportCosts[o][d] - spoilageFactors[o][d] * (1.0 - apmcFeeRate) * currentPrices[d];
        if (gc < minCost) {
          minCost = gc;
          bIdx = d;
        }
      }
      bestDest[o] = bIdx;
      for (let d = 0; d < numDestinations; d++) {
        const sVal = d === bIdx ? originVolumes[o] : 0.0;
        const diff = sVal - X[o][d];
        D[o][d] = diff;
        const gc = transportCosts[o][d] - spoilageFactors[o][d] * (1.0 - apmcFeeRate) * currentPrices[d];
        gap -= gc * diff;
      }
    }
    dualityGap = gap;
    if (gap <= scaleTol) break;

    const dY = Array.from({ length: numDestinations }, (_, d) =>
      D.reduce((sum, row) => sum + row[d], 0)
    );
    const yOne = y.map((val, d) => val + dY[d]);
    let stepSize = 1.0;
    if (evalDirectionalResidual(yOne, D) > 0.0) {
      let lo = 0.0;
      let hi = 1.0;
      for (let it = 0; it < 12; it++) {
        const mid = 0.5 * (lo + hi);
        const yMid = y.map((val, d) => val + mid * dY[d]);
        if (evalDirectionalResidual(yMid, D) < 0.0) lo = mid;
        else hi = mid;
      }
      stepSize = 0.5 * (lo + hi);
    }

    for (let o = 0; o < numOrigins; o++) {
      for (let d = 0; d < numDestinations; d++) {
        X[o][d] += stepSize * D[o][d];
      }
    }
  }

  const solveTimeMs = performance.now() - startTime;

  const finalArrivals = Array.from({ length: numDestinations }, (_, d) =>
    X.reduce((sum, row) => sum + row[d], 0)
  );
  const finalPrices = capacities.map((cap, d) =>
    inverseDemandFunction(basePrices[d], finalArrivals[d], cap, gamma)
  );

  const destinationStates: MultiOriginResult['destinationStates'] = {};
  DESTINATION_MANDIS.forEach((d, idx) => {
    destinationStates[d.name] = {
      clearingPrice: Math.round(finalPrices[idx] * 100) / 100,
      totalArrivingTonnes: Math.round(finalArrivals[idx] * 10) / 10,
      capacityUtilizationPct: Math.round((finalArrivals[idx] / capacities[idx]) * 1000) / 10,
    };
  });

  const allocations: FlowAllocation[] = [];
  for (let o = 0; o < numOrigins; o++) {
    const originName = PRODUCTION_BELTS[o]?.name ?? `Origin ${o + 1}`;
    const totalOriginVol = originVolumes[o];
    for (let d = 0; d < numDestinations; d++) {
      const tonnage = X[o][d];
      const pct = totalOriginVol > 0 ? (tonnage / totalOriginVol) * 100 : 0;
      const netPayoff =
        finalPrices[d] * spoilageFactors[o][d] * (1.0 - apmcFeeRate) - transportCosts[o][d];
      allocations.push({
        origin: originName,
        destination: DESTINATION_MANDIS[d].name,
        allocatedTonnes: Math.round(tonnage * 10) / 10,
        percentage: Math.round(pct * 10) / 10,
        marginalPayoff: Math.round(netPayoff * 100) / 100,
      });
    }
  }

  // True Independent Single-Origin Uncoordinated Baseline
  const independentArrivals = new Array<number>(numDestinations).fill(0.0);
  for (let o = 0; o < numOrigins; o++) {
    const split = solveSingleOriginWardrop(
      basePrices,
      capacities,
      distMatrix[o],
      originVolumes[o],
      apmcFeeRate,
      dieselPrice,
      mileage,
      gamma
    );
    for (let d = 0; d < numDestinations; d++) {
      independentArrivals[d] += split[d] * originVolumes[o];
    }
  }

  const uncoordinatedArrivals: Record<string, number> = {};
  const uncoordinatedPrices: Record<string, number> = {};
  const uncoordPriceList: number[] = [];
  DESTINATION_MANDIS.forEach((d, idx) => {
    const arr = independentArrivals[idx];
    const p = inverseDemandFunction(basePrices[idx], arr, capacities[idx], gamma);
    uncoordinatedArrivals[d.name] = Math.round(arr * 10) / 10;
    uncoordinatedPrices[d.name] = Math.round(p * 100) / 100;
    uncoordPriceList.push(p);
  });

  const meanCoord = finalPrices.reduce((a, b) => a + b, 0) / finalPrices.length;
  const varCoord = finalPrices.reduce((acc, p) => acc + Math.pow(p - meanCoord, 2), 0) / finalPrices.length;
  const coordinatedPDI = Math.round((Math.sqrt(varCoord) / meanCoord) * 10000) / 10000;

  const meanUncoord = uncoordPriceList.reduce((a, b) => a + b, 0) / uncoordPriceList.length;
  const varUncoord =
    uncoordPriceList.reduce((acc, p) => acc + Math.pow(p - meanUncoord, 2), 0) / uncoordPriceList.length;
  const uncoordinatedPDI = Math.round((Math.sqrt(varUncoord) / meanUncoord) * 10000) / 10000;

  return {
    allocations,
    destinationStates,
    uncoordinatedArrivals,
    uncoordinatedPrices,
    iterations,
    dualityGap: Math.round(dualityGap * 10000) / 10000,
    solveTimeMs: Math.round(solveTimeMs * 100) / 100,
    coordinatedPDI,
    uncoordinatedPDI,
  };
}
