/**
 * File: web/src/types/index.ts
 * Role: Data Contracts & Type Definitions
 * Description: Core TypeScript interfaces representing agricultural origins,
 * destination APMC mandis, multi-origin flow matrices, agent-based simulation states,
 * adversarial cartel consensus records, Bayesian gate outputs, and shock scenarios.
 * Dependencies: None
 */

export interface OriginBelt {
  id: string;
  name: string;
  volumeTonnes: number;
  district: string;
  primaryCrop: string;
}

export interface DestinationMandi {
  id: string;
  name: string;
  basePrice: number;
  capacityTonnes: number;
  latitude: number;
  longitude: number;
  state: string;
}

export interface FlowAllocation {
  origin: string;
  destination: string;
  allocatedTonnes: number;
  percentage: number;
  marginalPayoff: number;
}

export interface MultiOriginResult {
  allocations: FlowAllocation[];
  destinationStates: Record<
    string,
    {
      clearingPrice: number;
      totalArrivingTonnes: number;
      capacityUtilizationPct: number;
    }
  >;
  uncoordinatedArrivals: Record<string, number>;
  uncoordinatedPrices: Record<string, number>;
  iterations: number;
  dualityGap: number;
  solveTimeMs: number;
  coordinatedPDI: number;
  uncoordinatedPDI: number;
}

export interface SimulationDayRecord {
  day: number;
  marketAPriceBase: number;
  marketBPriceBase: number;
  marketCPriceBase: number;
  marketAPriceWardrop: number;
  marketBPriceWardrop: number;
  marketCPriceWardrop: number;
  pdiBase: number;
  pdiWardrop: number;
  marketAVolumeBase: number;
  marketAVolumeWardrop: number;
  avgProfitBase: number;
  avgProfitWardrop: number;
}

export interface SimulationRunResult {
  records: SimulationDayRecord[];
  meanPdiBase: number;
  meanPdiWardrop: number;
  volatilityReductionPct: number;
  marketAMeanPriceBase: number;
  marketAMeanPriceWardrop: number;
  meanProfitBase: number;
  meanProfitWardrop: number;
}

export interface CartelAnalysis {
  marketNames: string[];
  reportedPrices: number[];
  consensusPrices: number[];
  sanitizedPrices: number[];
  divergencePcts: number[];
  flags: boolean[];
  naivePuneAllocPct: number;
  defendedPuneAllocPct: number;
  naivePuneClearingPrice: number;
  defendedPuneClearingPrice: number;
  naiveCrashPct: number;
}

export interface BayesianGateResult {
  originalPrediction: 'Stable' | 'Crash' | 'Spike';
  updatedPrediction: 'Stable' | 'Crash' | 'Spike';
  originalProbs: { Stable: number; Crash: number; Spike: number };
  updatedProbs: { Stable: number; Crash: number; Spike: number };
  overrideOccurred: boolean;
  effectiveShock: number;
}

export interface ShockScenario {
  id: string;
  title: string;
  badge: string;
  historicalEvent: string;
  shockSignal: number; // S in [-1, 1]
  accessibilityRatio: number; // R in [0, 1]
  gnnBaseline: string;
  gnnProb: number;
  bayesianOutcome: string;
  bayesianProb: number;
  economicImpact: string;
  status: 'OVERRULED' | 'CONFIRMED';
}
