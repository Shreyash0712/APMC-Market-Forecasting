/**
 * File: web/src/components/common/MathBlock.tsx
 * Role: KaTeX Mathematical Equation Renderer
 * Description: High-performance React wrapper around KaTeX for rendering complex 
 * microeconomic, game-theoretic, and graph neural network mathematical formulations 
 * directly in client DOM without server roundtrips.
 * Dependencies: katex, react
 */

import React, { useMemo } from 'react';
import katex from 'katex';

interface MathBlockProps {
  math: string;
  display?: boolean;
  className?: string;
  caption?: string;
}

export const MathBlock: React.FC<MathBlockProps> = ({
  math,
  display = true,
  className = '',
  caption,
}) => {
  const html = useMemo(() => {
    try {
      return katex.renderToString(math, {
        displayMode: display,
        throwOnError: false,
      });
    } catch (err) {
      console.error('KaTeX rendering error:', err);
      return `<code>${math}</code>`;
    }
  }, [math, display]);

  if (!display) {
    return <span className={`inline-math ${className}`} dangerouslySetInnerHTML={{ __html: html }} />;
  }

  return (
    <div className={`math-display-container ${className}`}>
      <div dangerouslySetInnerHTML={{ __html: html }} />
      {caption && (
        <div style={{ marginTop: '0.5rem', fontSize: '0.78rem', color: 'var(--text-muted)', fontStyle: 'italic' }}>
          {caption}
        </div>
      )}
    </div>
  );
};

export const InlineMath: React.FC<{ math: string; className?: string }> = ({ math, className = '' }) => {
  return <MathBlock math={math} display={false} className={className} />;
};
