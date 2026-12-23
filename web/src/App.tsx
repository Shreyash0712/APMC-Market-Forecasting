/**
 * File: web/src/App.tsx
 * Role: Interactive Research Paper Root Component
 * Description: Assembles the minimalistic academic research monograph covering
 * Phases 1 through 6E of the APMC Market Forecasting & Game-Theoretic Routing
 * project, complete with sticky margin table of contents, reading progress bar,
 * KaTeX mathematics, booktabs empirical tables, 12 publication figures, and
 * interactive browser-native solvers.
 * Dependencies: react, ./data/paperData.ts, ./components/paper/*
 */

import React, { useEffect, useState } from 'react';
import { PAPER_TOC } from './data/paperData';
import { PaperFrontmatter } from './components/paper/PaperFrontmatter';
import { PaperMarginToc, PaperTopBar } from './components/paper/PaperLayout';
import { Section1Introduction } from './components/paper/Section1Introduction';
import { Section2Phase1STGNN } from './components/paper/Section2Phase1STGNN';
import { Section3Phase2Routing } from './components/paper/Section3Phase2Routing';
import { Section4Phase3Simulation } from './components/paper/Section4Phase3Simulation';
import { Section5Phase4Explainability } from './components/paper/Section5Phase4Explainability';
import { Section6Phase5ScaleStress } from './components/paper/Section6Phase5ScaleStress';
import { Section7Phase6Research } from './components/paper/Section7Phase6Research';
import { Section7BPhase7V3 } from './components/paper/Section7BPhase7V3';
import { Section8DeploymentReferences } from './components/paper/Section8DeploymentReferences';

export const App: React.FC = () => {
  const [activeSection, setActiveSection] = useState<string>(PAPER_TOC[0].id);

  useEffect(() => {
    const elements = PAPER_TOC.map((item) => document.getElementById(item.id)).filter(
      (el): el is HTMLElement => el !== null
    );
    if (elements.length === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length > 0) {
          setActiveSection(visible[0].target.id);
        }
      },
      { rootMargin: '-80px 0px -65% 0px', threshold: 0 }
    );

    elements.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, []);

  return (
    <div style={{ minHeight: '100vh', backgroundColor: 'var(--paper-bg)' }}>
      <PaperTopBar activeSection={activeSection} />

      <div className="paper-shell">
        <PaperMarginToc activeSection={activeSection} />

        <main className="paper-main">
          <PaperFrontmatter />
          <Section1Introduction />
          <Section2Phase1STGNN />
          <Section3Phase2Routing />
          <Section4Phase3Simulation />
          <Section5Phase4Explainability />
          <Section6Phase5ScaleStress />
          <Section7Phase6Research />
          <Section7BPhase7V3 />
          <Section8DeploymentReferences />
        </main>
      </div>
    </div>
  );
};

export default App;
