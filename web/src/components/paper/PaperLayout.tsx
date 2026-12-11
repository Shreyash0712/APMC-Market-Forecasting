/**
 * File: web/src/components/paper/PaperLayout.tsx
 * Role: Minimalistic Academic Running Header & Sticky Margin TOC
 * Description: Implements the archival research-paper page shell with a 2px
 * scroll progress hairline, slim running header, and sticky left-margin table
 * of contents tracking active sections via IntersectionObserver.
 * Dependencies: react, ../../data/paperData.ts
 */

import React, { useEffect, useState } from 'react';
import { PAPER_TOC } from '../../data/paperData';

export const PaperTopBar: React.FC<{ activeSection: string }> = ({ activeSection }) => {
  const [progress, setProgress] = useState(0);

  useEffect(() => {
    const onScroll = () => {
      const doc = document.documentElement;
      const scrollable = doc.scrollHeight - doc.clientHeight;
      const pct = scrollable > 0 ? Math.min(100, Math.max(0, (window.scrollY / scrollable) * 100)) : 0;
      setProgress(pct);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const currentItem = PAPER_TOC.find((t) => t.id === activeSection) ?? PAPER_TOC[0];

  return (
    <header className="paper-topbar">
      <div
        style={{
          maxWidth: '1220px',
          margin: '0 auto',
          padding: '0.6rem 1.5rem',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '1rem',
        }}
      >
        <a
          href="#abstract"
          style={{
            fontFamily: 'var(--font-serif)',
            fontSize: '0.95rem',
            fontWeight: 600,
            color: 'var(--ink-primary)',
            textDecoration: 'none',
            whiteSpace: 'nowrap',
            overflow: 'hidden',
            textOverflow: 'ellipsis',
          }}
        >
          APMC Market Forecasting &amp; Wardrop Equilibrium Routing
        </a>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', flexShrink: 0 }}>
          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '0.72rem',
              color: 'var(--ink-muted)',
              display: 'none',
            }}
            className="topbar-sec-indicator"
          >
            §{currentItem.num} {currentItem.label}
          </span>
          <select
            aria-label="Jump to paper section"
            value={activeSection}
            onChange={(e) => {
              const target = document.getElementById(e.target.value);
              if (target) target.scrollIntoView({ behavior: 'smooth' });
            }}
            style={{
              fontFamily: 'var(--font-sans)',
              fontSize: '0.76rem',
              padding: '0.28rem 0.5rem',
              borderRadius: '3px',
              border: '1px solid var(--paper-rule)',
              background: 'var(--paper-surface)',
              color: 'var(--ink-primary)',
            }}
          >
            {PAPER_TOC.map((item) => (
              <option key={item.id} value={item.id}>
                {item.num === '0' || item.num === 'Ref' ? item.label : `§${item.num} · ${item.label}`}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="paper-progress-track">
        <div className="paper-progress-fill" style={{ width: `${progress}%` }} />
      </div>
    </header>
  );
};

export const PaperMarginToc: React.FC<{ activeSection: string }> = ({ activeSection }) => (
  <aside className="paper-toc" aria-label="Table of Contents">
    <div className="paper-toc-title">Contents</div>
    <nav>
      {PAPER_TOC.map((item) => {
        const isActive = activeSection === item.id;
        return (
          <a
            key={item.id}
            href={`#${item.id}`}
            className={`paper-toc-link ${isActive ? 'active' : ''}`}
          >
            <span
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: '0.7rem',
                color: isActive ? 'var(--accent-cobalt)' : 'var(--ink-muted)',
                minWidth: '1.35rem',
              }}
            >
              {item.num === '0' ? '—' : item.num === 'Ref' ? 'Ref' : `${item.num}.`}
            </span>
            <span>{item.label}</span>
          </a>
        );
      })}
    </nav>

    <div
      style={{
        marginTop: '1.5rem',
        paddingTop: '0.9rem',
        borderTop: '1px solid var(--paper-rule)',
        fontSize: '0.72rem',
        color: 'var(--ink-muted)',
        lineHeight: 1.5,
      }}
    >
      <div style={{ fontWeight: 600, color: 'var(--ink-secondary)', marginBottom: '0.25rem' }}>
        Manuscript Scope
      </div>
      Phases 1–6E · 1,054 Mandis · 6,233 Held-Out Targets · 12 Publication Figures
    </div>
  </aside>
);
