/**
 * File: web/src/data/researchConstants.ts
 * Role: Scientific Data Constants & Calibrated Ground Truth
 * Description: Empirically verified economic constants, statutory APMC tax tables,
 * highway distance matrices, production belt fixtures, and live-verified benchmark metrics
 * aligned 1:1 with the Python simulation and routing engines.
 * Dependencies: ../types/index.ts
 */

import type { OriginBelt, DestinationMandi, ShockScenario } from '../types';

export const ECONOMIC_BASELINES = {
  dieselPriceBenchmark: 90.0, // INR / L
  truckMileageKmpl: 15.0, // km / L (Default baseline freight)
  baseLoadingCharge: 500.0, // INR / dispatch load
  averageTruckSpeedKmph: 40.0, // km / hr
  transitSpoilageHourlyRate: 0.001, // 0.10% per hour (matches payoff_functions.py)
  apmcFeeRateMaharashtra: 0.02, // 2.0% Maharashtra statutory cess (matches init_tax_db.py)
  tomatoPriceElasticityRBI: -0.721, // RBI tomato elasticity / congestion decay gamma=0.721
  onnxMaxDiscrepancy: 7.2e-7, // Verified max logit mismatch vs PyTorch (B=1)
  predictionMismatchPct: 0.0, // Zero classification drift across 1,054 canonical mandis
  activeMandisCovered: 1054,
  sub50msTargetMs: 50.0,
  frankWolfeAvgSolveTimeMs: 4.15,
};

export const STATUTORY_STATE_TAXES = [
  { state: 'Punjab', marketFee: '3.0%', ruralDev: '3.0%', arhat: '2.5%', total: '8.5%', note: 'Highest statutory deduction in northern grain/horticulture belt' },
  { state: 'Haryana', marketFee: '2.0%', ruralDev: '2.0%', arhat: '2.5%', total: '6.5%', note: 'Layered infrastructure cess with mandated arhtiya fees' },
  { state: 'Madhya Pradesh', marketFee: '1.5%', ruralDev: 'None', arhat: '2.0%', total: '3.5%', note: 'Reformed single-point levy with reduced cess' },
  { state: 'Maharashtra', marketFee: '1.0%', ruralDev: 'None', arhat: '1.0% - 2.0%', total: '2.0% - 3.0%', note: 'Decentralized district marketing committees (2.0% DB default)' },
  { state: 'Gujarat', marketFee: '0.0%', ruralDev: 'None', arhat: '0.8% - 2.0%', total: '0.8% - 2.0%', note: 'Fruits and vegetables officially deregulated under 2020 ordinance' },
];

export const PRODUCTION_BELTS: OriginBelt[] = [
  { id: 'nashik', name: 'Nashik Belt', volumeTonnes: 1200.0, district: 'Nashik', primaryCrop: 'Tomatoes & Onions' },
  { id: 'sangli', name: 'Sangli Belt', volumeTonnes: 900.0, district: 'Sangli', primaryCrop: 'Tomatoes & Turmeric' },
  { id: 'satara', name: 'Satara Belt', volumeTonnes: 600.0, district: 'Satara', primaryCrop: 'Tomatoes & Strawberries' },
];

export const DESTINATION_MANDIS: DestinationMandi[] = [
  { id: 'pune', name: 'Pune APMC', basePrice: 26000.0, capacityTonnes: 1100.0, latitude: 18.5204, longitude: 73.8567, state: 'Maharashtra' },
  { id: 'vashi', name: 'Vashi (Mumbai) APMC', basePrice: 30000.0, capacityTonnes: 900.0, latitude: 19.0760, longitude: 72.8777, state: 'Maharashtra' },
  { id: 'kolhapur', name: 'Kolhapur APMC', basePrice: 22000.0, capacityTonnes: 500.0, latitude: 16.7050, longitude: 74.2433, state: 'Maharashtra' },
  { id: 'solapur', name: 'Solapur APMC', basePrice: 19000.0, capacityTonnes: 400.0, latitude: 17.6599, longitude: 75.9064, state: 'Maharashtra' },
];

// Distance matrix in kilometers: Rows = [Nashik, Sangli, Satara], Cols = [Pune, Vashi, Kolhapur, Solapur]
export const HIGHWAY_DISTANCE_MATRIX_KM = [
  [210.0, 165.0, 390.0, 340.0], // Nashik
  [230.0, 375.0, 50.0, 210.0], // Sangli
  [110.0, 260.0, 120.0, 220.0], // Satara
];

export const SHOCK_SCENARIOS: ShockScenario[] = [
  {
    id: 'monsoon_flood_2023',
    title: 'Catastrophic Monsoon Flood (July 2023 Shock)',
    badge: 'Critical Weather Shock',
    historicalEvent: 'Nashik & Western Ghats cloudburst; 4,000+ hectares submerged; highway accessibility dropped to 30%.',
    shockSignal: 0.85,
    accessibilityRatio: 0.30,
    gnnBaseline: 'Crash (85.0%)',
    gnnProb: 0.85,
    bayesianOutcome: 'Spike (95.7%) / Stable (2.9%)',
    bayesianProb: 0.9572,
    economicImpact: '+7.83% Mean Daily Farmer Profit Protected via Dynamic Flood Rerouting',
    status: 'OVERRULED',
  },
  {
    id: 'transporter_strike',
    title: 'Interstate Freight Transporters Strike',
    badge: 'Logistics Disruption',
    historicalEvent: 'Maharashtra Truck Drivers Association strike halting interstate trucking corridors.',
    shockSignal: 0.65,
    accessibilityRatio: 0.15,
    gnnBaseline: 'Crash (85.0%)',
    gnnProb: 0.85,
    bayesianOutcome: 'Spike (95.5%) / Stable (3.0%)',
    bayesianProb: 0.955,
    economicImpact: 'Prevented distress sales by routing away from paralyzed highway corridors',
    status: 'OVERRULED',
  },
  {
    id: 'bumper_glut',
    title: 'Unseasonal Bumper Harvest Glut',
    badge: 'Mass Supply Influx',
    historicalEvent: 'Ideal winter temperatures led to simultaneous unseasonal ripening across Western Maharashtra belts (+140% supply).',
    shockSignal: -0.60,
    accessibilityRatio: 1.00,
    gnnBaseline: 'Crash (85.0%)',
    gnnProb: 0.85,
    bayesianOutcome: 'Crash (98.6%)',
    bayesianProb: 0.9864,
    economicImpact: 'Confirmed authentic supply surge; routed volume across secondary tier-2 mandis',
    status: 'CONFIRMED',
  },
  {
    id: 'standard_season',
    title: 'Standard Trading Season Equilibrium',
    badge: 'Baseline Dynamics',
    historicalEvent: 'Regular daily auctions with nominal logistics and seasonal baseline volumes.',
    shockSignal: 0.00,
    accessibilityRatio: 1.00,
    gnnBaseline: 'Crash (85.0%)',
    gnnProb: 0.85,
    bayesianOutcome: 'Crash (85.0%)',
    bayesianProb: 0.85,
    economicImpact: 'Standard operations; Wardrop User Equilibrium maintained across all terminals',
    status: 'CONFIRMED',
  },
];

export const TRUST_SPECTRUM_DATA = [
  { compliance: '0% Compliance (Herding)', pdi: 0.7420, profit: 689.56, outcome: 'Severe boom-and-bust herding crashes margins near break-even' },
  { compliance: '35% Compliance (Black-Box AI)', pdi: 0.5789, profit: 9588.33, outcome: 'Low trust; partial Wardrop buffering recovers positive margins' },
  { compliance: '85% Compliance (Explainable AI)', pdi: 0.1883, profit: 17785.28, outcome: 'High trust XAI regime: peak farmer income & 74.6% volatility drop' },
  { compliance: '100% Full Equilibrium', pdi: 0.1466, profit: 17724.18, outcome: '80.24% Volatility Collapse! Optimal regional spatial integration' },
];
