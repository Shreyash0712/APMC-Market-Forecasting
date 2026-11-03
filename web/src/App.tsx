/**
 * File: web/src/App.tsx
 * Role: Single-Page Application Root Component
 * Description: Master container component assembling the APMC Market Forecasting 
 * & Game-Theoretic Routing research walkthrough. Implements responsive single-page 
 * layout, unified scientific theme, interactive client-side simulation modules, 
 * KaTeX mathematical formulations, and live solvers.
 * Dependencies: react, ./styles/index.css, ./components/layout/*, ./components/sections/*
 */

import React from 'react';
import './styles/index.css';

import { Navbar } from './components/layout/Navbar';
import { Footer } from './components/layout/Footer';
import { PrologueSection } from './components/sections/PrologueSection';
import { HeroSection } from './components/sections/HeroSection';
import { Step2EconomicsSection } from './components/sections/Step2EconomicsSection';
import { Step1STGNNSection } from './components/sections/Step1STGNNSection';
import { Step3RoutingSection } from './components/sections/Step3RoutingSection';
import { Step4SimulationSection } from './components/sections/Step4SimulationSection';
import { Step5StressTestingSection } from './components/sections/Step5StressTestingSection';
import { BenchmarkSynthesisSection } from './components/sections/BenchmarkSynthesisSection';

export const App: React.FC = () => {
  return (
    <div className="app-container" style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      {/* Sticky Navigation Header with Telemetry Pill */}
      <Navbar />

      {/* Main Single-Page Research Walkthrough */}
      <main style={{ flex: 1 }}>
        {/* Prologue: The Human Tragedy & Field Investigation (Nashik Price Crash) */}
        <PrologueSection />

        {/* Chapter 1: The Performative Paradox & Calibrated Baselines */}
        <HeroSection />

        {/* Chapter 2: Microeconomic Foundations, Transit Decay & Statutory Taxes */}
        <Step2EconomicsSection />

        {/* Chapter 3: Spatio-Temporal Graph Neural Networks & Highway Topology */}
        <Step1STGNNSection />

        {/* Chapter 4: Multi-Origin Beckmann Congestion Flow & Frank-Wolfe Wardrop Solver */}
        <Step3RoutingSection />

        {/* Chapter 5: Macroeconomic Agent-Based Simulation (Mesa ABM) & Prospect Theory */}
        <Step4SimulationSection />

        {/* Chapter 6: Adversarial Mandi Defense, Fuel Shock Bifurcation & Climate Gates */}
        <Step5StressTestingSection />

        {/* Epilogue: Empirical Benchmarks, Trust Spectrum & Production Synthesis */}
        <BenchmarkSynthesisSection />
      </main>

      {/* Academic Citations & Project Footer */}
      <Footer />
    </div>
  );
};

export default App;
