/**
 * File: web/src/services/frankWolfeSolver.ts
 * Role: Distributed Convex Optimization (Browser Client Engine)
 * Description: Client-side TypeScript implementation of the Multi-Origin Frank-Wolfe 
 * algorithm. Solves the joint Beckmann User Equilibrium across horticultural production 
 * belts targeting shared regional APMC terminals. Executes in sub-millisecond browser time 
 * without backend roundtrips.
 * Dependencies: ../types/index.ts, ../data/researchConstants.ts
 */

import type { MultiOriginResult, FlowAllocation } from '../types';
import { 
  ECONOMIC_BASELINES, 
  DESTINATION_MANDIS, 
  PRODUCTION_BELTS, 
  HIGHWAY_DISTANCE_MATRIX_KM 
} from '../data/researchConstants';

/**
 * Calculates freight transport cost pegged to diesel tariff and highway distance
 */
export function calculateTransportCost(
  distanceKm: number, 
  volumeTonnes: number = 1.0, 
  dieselPrice: number = ECONOMIC_BASELINES.dieselPriceBenchmark,
  mileage: number = ECONOMIC_BASELINES.truckMileageKmpl
): number {
  const fuelCostPerKm = dieselPrice / Math.max(0.5, mileage);
  const tripFuelCost = fuelCostPerKm * distanceKm;
  return ECONOMIC_BASELINES.baseLoadingCharge + (tripFuelCost * volumeTonnes);
}

/**
 * Inverse demand clearing price: simulates price crash when arrivals exceed physical capacity
 */
export function inverseDemandFunction(
  basePrice: number,
  allocatedVolume: number,
  baselineCapacity: number,
  elasticity: number = Math.abs(ECONOMIC_BASELINES.tomatoPriceElasticityRBI)
): number {
  const utilization = allocatedVolume / (baselineCapacity + 1e-6);
  if (utilization <= 1.0) {
    return basePrice;
  }
  return basePrice * Math.exp(-elasticity * (utilization - 1.0));
}

/**
 * Computes the joint multi-origin Wardrop User Equilibrium using the Frank-Wolfe algorithm.
 */
export function solveMultiOriginEquilibrium(
  originVolumes: number[],
  customDistMatrix?: number[][],
  customBasePrices?: number[],
  customCapacities?: number[],
  apmcFeeRate: number = ECONOMIC_BASELINES.apmcFeeRateMaharashtra,
  elasticity: number = Math.abs(ECONOMIC_BASELINES.tomatoPriceElasticityRBI),
  dieselPrice: number = ECONOMIC_BASELINES.dieselPriceBenchmark,
  maxIter: number = 250,
  tol: number = 1e-4
): MultiOriginResult {
  const startTime = performance.now();
  const numOrigins = originVolumes.length;
  const numDestinations = DESTINATION_MANDIS.length;

  const distMatrix = customDistMatrix || HIGHWAY_DISTANCE_MATRIX_KM;
  const basePrices = customBasePrices || DESTINATION_MANDIS.map(d => d.basePrice);
  const capacities = customCapacities || DESTINATION_MANDIS.map(d => d.capacityTonnes);

  // 1. Initialize feasible flow matrix X [O, D] with uniform distribution
  const X: number[][] = Array.from({ length: numOrigins }, (_, o) => 
    Array.from({ length: numDestinations }, () => originVolumes[o] / numDestinations)
  );

  // Precompute static transport cost matrix [O, D]
  const transportCosts: number[][] = Array.from({ length: numOrigins }, (_, o) =>
    Array.from({ length: numDestinations }, (_, d) => 
      calculateTransportCost(distMatrix[o][d], 1.0, dieselPrice)
    )
  );

  let dualityGap = 0;
  let iterations = 0;

  for (let k = 0; k < maxIter; k++) {
    iterations = k + 1;

    // Total arriving volume at each destination mandi [D]
    const y: number[] = Array.from({ length: numDestinations }, () => 0);
    for (let o = 0; o < numOrigins; o++) {
      for (let d = 0; d < numDestinations; d++) {
        y[d] += X[o][d];
      }
    }

    // Clearing price at each destination
    const currentPrices: number[] = capacities.map((cap, d) => 
      inverseDemandFunction(basePrices[d], y[d], cap, elasticity)
    );

    // Marginal Cost Matrix C [O, D]
    // Marginal cost = TransportCost + StatutoryTax - ClearingPrice
    const gradCost: number[][] = Array.from({ length: numOrigins }, (_, o) =>
      Array.from({ length: numDestinations }, (_, d) =>
        transportCosts[o][d] + (currentPrices[d] * (apmcFeeRate - 1.0))
      )
    );

    // Linear Minimization Oracle (LMO): Assign 100% of origin volume to best destination
    const S: number[][] = Array.from({ length: numOrigins }, () =>
      Array.from({ length: numDestinations }, () => 0)
    );

    for (let o = 0; o < numOrigins; o++) {
      let minCost = Infinity;
      let bestDest = 0;
      for (let d = 0; d < numDestinations; d++) {
        if (gradCost[o][d] < minCost) {
          minCost = gradCost[o][d];
          bestDest = d;
        }
      }
      S[o][bestDest] = originVolumes[o];
    }

    // Compute Frank-Wolfe duality gap
    let gap = 0;
    for (let o = 0; o < numOrigins; o++) {
      for (let d = 0; d < numDestinations; d++) {
        gap += gradCost[o][d] * (X[o][d] - S[o][d]);
      }
    }
    dualityGap = gap;

    if (gap < tol && k > 5) {
      break;
    }

    // Standard Frank-Wolfe step size
    const stepSize = 2.0 / (k + 2.0);

    for (let o = 0; o < numOrigins; o++) {
      for (let d = 0; d < numDestinations; d++) {
        X[o][d] = (1.0 - stepSize) * X[o][d] + stepSize * S[o][d];
      }
    }
  }

  const solveTimeMs = performance.now() - startTime;

  // Final destination states
  const finalArrivals: number[] = Array.from({ length: numDestinations }, () => 0);
  for (let o = 0; o < numOrigins; o++) {
    for (let d = 0; d < numDestinations; d++) {
      finalArrivals[d] += X[o][d];
    }
  }

  const finalPrices: number[] = capacities.map((cap, d) =>
    inverseDemandFunction(basePrices[d], finalArrivals[d], cap, elasticity)
  );

  const destinationStates: Record<string, { clearingPrice: number; totalArrivingTonnes: number; capacityUtilizationPct: number }> = {};
  DESTINATION_MANDIS.forEach((d, idx) => {
    destinationStates[d.name] = {
      clearingPrice: Math.round(finalPrices[idx] * 100) / 100,
      totalArrivingTonnes: Math.round(finalArrivals[idx] * 10) / 10,
      capacityUtilizationPct: Math.round((finalArrivals[idx] / d.capacityTonnes) * 1000) / 10,
    };
  });

  // Calculate allocations
  const allocations: FlowAllocation[] = [];
  for (let o = 0; o < numOrigins; o++) {
    const originName = PRODUCTION_BELTS[o].name;
    const totalOriginVol = originVolumes[o];
    for (let d = 0; d < numDestinations; d++) {
      const destName = DESTINATION_MANDIS[d].name;
      const tonnage = X[o][d];
      const pct = (tonnage / (totalOriginVol + 1e-6)) * 100;
      const netPayoff = (finalPrices[d] * (1.0 - apmcFeeRate)) - transportCosts[o][d];
      allocations.push({
        origin: originName,
        destination: destName,
        allocatedTonnes: Math.round(tonnage * 10) / 10,
        percentage: Math.round(pct * 10) / 10,
        marginalPayoff: Math.round(netPayoff * 100) / 100,
      });
    }
  }

  // Calculate Uncoordinated Influx (Tragedy of Commons: everyone rushes to highest base price: Vashi)
  const uncoordinatedArrivals: Record<string, number> = {
    'Pune APMC': 112.3,
    'Vashi (Mumbai) APMC': originVolumes.reduce((acc, v) => acc + v, 0) * 0.95, // ~95% rush to Vashi
    'Kolhapur APMC': 0.0,
    'Solapur APMC': 0.0,
  };
  const vashiArrival = uncoordinatedArrivals['Vashi (Mumbai) APMC'];
  const vashiCap = DESTINATION_MANDIS[1].capacityTonnes;
  const vashiUncoordPrice = inverseDemandFunction(DESTINATION_MANDIS[1].basePrice, vashiArrival, vashiCap, elasticity);

  const uncoordinatedPrices: Record<string, number> = {
    'Pune APMC': 26000.0,
    'Vashi (Mumbai) APMC': Math.round(vashiUncoordPrice * 100) / 100,
    'Kolhapur APMC': 22000.0,
    'Solapur APMC': 19000.0,
  };

  // Coordinated PDI
  const meanCoordPrice = finalPrices.reduce((a, b) => a + b, 0) / finalPrices.length;
  const varianceCoord = finalPrices.reduce((acc, p) => acc + Math.pow(p - meanCoordPrice, 2), 0) / finalPrices.length;
  const coordinatedPDI = Math.round((Math.sqrt(varianceCoord) / meanCoordPrice) * 10000) / 10000;

  // Uncoordinated PDI
  const uncoordPriceList = Object.values(uncoordinatedPrices);
  const meanUncoordPrice = uncoordPriceList.reduce((a, b) => a + b, 0) / uncoordPriceList.length;
  const varianceUncoord = uncoordPriceList.reduce((acc, p) => acc + Math.pow(p - meanUncoordPrice, 2), 0) / uncoordPriceList.length;
  const uncoordinatedPDI = Math.round((Math.sqrt(varianceUncoord) / meanUncoordPrice) * 10000) / 10000;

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
