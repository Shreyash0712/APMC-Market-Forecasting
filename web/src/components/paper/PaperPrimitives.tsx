/**
 * File: web/src/components/paper/PaperPrimitives.tsx
 * Role: Minimalistic Academic Typography & Layout Primitives
 * Description: Provides reusable scholarly components—numbered citations, Theorem/Proof
 * environments, Booktabs figures with click-to-zoom lightbox, audit callouts, and
 * clean interactive experiment containers—matching archival paper aesthetics.
 * Dependencies: react, lucide-react
 */

import React, { useState, useEffect } from 'react';
import { X, Download, Maximize2 } from 'lucide-react';

export const Cite: React.FC<{ ids: number[] }> = ({ ids }) => (
  <a href="#references" className="cite-link" title={`Jump to Reference ${ids.join(', ')}`}>
    [{ids.join(', ')}]
  </a>
);

export const TheoremBox: React.FC<{
  number: string;
  title: string;
  children: React.ReactNode;
}> = ({ number, title, children }) => (
  <div className="theorem-box">
    <div className="theorem-header">
      Theorem {number} ({title}).
    </div>
    <div style={{ fontFamily: 'var(--font-serif)', fontSize: '1.02rem', lineHeight: 1.72 }}>
      {children}
    </div>
  </div>
);

export const ProofBox: React.FC<{
  title?: string;
  children: React.ReactNode;
}> = ({ title = 'Proof Sketch.', children }) => (
  <div className="proof-box">
    <span style={{ fontStyle: 'italic', fontWeight: 600, color: 'var(--ink-primary)' }}>
      {title}{' '}
    </span>
    {children}{' '}
    <span style={{ float: 'right', fontFamily: 'var(--font-sans)', color: 'var(--ink-primary)' }}>
      &#9633;
    </span>
  </div>
);

export const AuditNote: React.FC<{
  label: string;
  children: React.ReactNode;
}> = ({ label, children }) => (
  <div className="audit-note">
    <strong style={{ color: 'var(--accent-ochre)', marginRight: '0.4rem' }}>{label}:</strong>
    {children}
  </div>
);

export const InteractivePanel: React.FC<{
  kicker: string;
  title: string;
  description?: string;
  action?: React.ReactNode;
  children: React.ReactNode;
}> = ({ kicker, title, description, action, children }) => (
  <div className="interactive-panel">
    <div className="interactive-panel-header">
      <div style={{ minWidth: 0, flex: 1 }}>
        <div className="interactive-kicker">{kicker}</div>
        <h4 className="interactive-title">{title}</h4>
        {description && (
          <p
            style={{
              fontFamily: 'var(--font-sans)',
              fontSize: '0.82rem',
              color: 'var(--ink-secondary)',
              margin: '0.25rem 0 0',
              lineHeight: 1.5,
            }}
          >
            {description}
          </p>
        )}
      </div>
      {action && <div style={{ flexShrink: 0 }}>{action}</div>}
    </div>
    {children}
  </div>
);

interface PaperFigureProps {
  number: string;
  src: string;
  alt: string;
  caption: string;
}

export const PaperFigure: React.FC<PaperFigureProps> = ({ number, src, alt, caption }) => {
  const [zoomed, setZoomed] = useState(false);

  useEffect(() => {
    if (!zoomed) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setZoomed(false);
    };
    const prev = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    window.addEventListener('keydown', onKey);
    return () => {
      document.body.style.overflow = prev;
      window.removeEventListener('keydown', onKey);
    };
  }, [zoomed]);

  return (
    <>
      <figure className="paper-figure">
        <div style={{ position: 'relative' }}>
          <img src={src} alt={alt} onClick={() => setZoomed(true)} loading="lazy" />
          <button
            type="button"
            onClick={() => setZoomed(true)}
            className="paper-btn"
            style={{
              position: 'absolute',
              top: '0.5rem',
              right: '0.5rem',
              padding: '0.25rem 0.5rem',
              fontSize: '0.7rem',
              background: 'rgba(255,255,255,0.92)',
            }}
            aria-label={`Inspect Figure ${number} full resolution`}
          >
            <Maximize2 size={12} /> Expand
          </button>
        </div>
        <figcaption>
          <strong>Figure {number}.</strong> {caption}
        </figcaption>
      </figure>

      {zoomed && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={`Figure ${number}`}
          onClick={() => setZoomed(false)}
          style={{
            position: 'fixed',
            inset: 0,
            zIndex: 9999,
            backgroundColor: 'rgba(24, 24, 27, 0.85)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '1.5rem',
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              width: '100%',
              maxWidth: '1120px',
              maxHeight: '92vh',
              background: '#ffffff',
              borderRadius: '4px',
              border: '1px solid var(--paper-rule)',
              display: 'flex',
              flexDirection: 'column',
              overflow: 'hidden',
            }}
          >
            <div
              style={{
                padding: '0.75rem 1.1rem',
                borderBottom: '1px solid var(--paper-rule)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: '1rem',
              }}
            >
              <div style={{ fontSize: '0.84rem', color: 'var(--ink-primary)', fontWeight: 600 }}>
                Figure {number}
              </div>
              <div style={{ display: 'flex', gap: '0.5rem' }}>
                <a href={src} download className="paper-btn" style={{ textDecoration: 'none' }}>
                  <Download size={13} /> Download PNG
                </a>
                <button
                  type="button"
                  className="paper-btn"
                  onClick={() => setZoomed(false)}
                  aria-label="Close figure viewer"
                >
                  <X size={14} /> Close
                </button>
              </div>
            </div>
            <div style={{ padding: '1rem', overflowY: 'auto', textAlign: 'center', background: '#fafaf9' }}>
              <img
                src={src}
                alt={alt}
                style={{ maxWidth: '100%', maxHeight: '74vh', objectFit: 'contain' }}
              />
              <p
                style={{
                  marginTop: '0.75rem',
                  fontSize: '0.82rem',
                  color: 'var(--ink-secondary)',
                  textAlign: 'left',
                  maxWidth: '900px',
                  marginInline: 'auto',
                }}
              >
                <strong>Figure {number}.</strong> {caption}
              </p>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
