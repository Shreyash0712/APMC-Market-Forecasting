/**
 * File: web/src/components/common/MetricCard.tsx
 * Role: Editorial Scientific Telemetry Scorecard Component
 * Description: Renders editorial data cards with warm typography, subtle border lines, 
 * semantic status indicators (tomato, turmeric, moss, indigo), and contextual descriptions.
 * Dependencies: react, lucide-react
 */

import React from 'react';
import type { LucideIcon } from 'lucide-react';

interface MetricCardProps {
  label: string;
  value: string | number;
  delta?: string;
  deltaType?: 'positive' | 'negative' | 'neutral' | 'warning';
  subtext?: string;
  icon?: LucideIcon;
  badge?: string;
  accentColor?: 'tomato' | 'turmeric' | 'moss' | 'indigo' | 'emerald' | 'cyan' | 'rose';
  className?: string;
}

export const MetricCard: React.FC<MetricCardProps> = ({
  label,
  value,
  delta,
  deltaType = 'positive',
  subtext,
  icon: Icon,
  badge,
  accentColor = 'turmeric',
  className = '',
}) => {
  // Normalize legacy color names to editorial theme tokens
  const normalizedColor = ((): 'tomato' | 'turmeric' | 'moss' | 'indigo' => {
    if (accentColor === 'rose') return 'tomato';
    if (accentColor === 'emerald') return 'moss';
    if (accentColor === 'cyan') return 'indigo';
    return accentColor;
  })();

  const getDeltaColor = () => {
    switch (deltaType) {
      case 'positive':
        return 'var(--accent-moss-light)';
      case 'negative':
        return 'var(--accent-tomato-light)';
      case 'warning':
        return 'var(--accent-turmeric-light)';
      default:
        return 'var(--text-secondary)';
    }
  };

  const getBorderClass = () => {
    switch (normalizedColor) {
      case 'tomato':
        return 'editorial-card-tomato';
      case 'moss':
        return 'editorial-card-moss';
      case 'indigo':
        return 'editorial-card-indigo';
      default:
        return 'editorial-card-turmeric';
    }
  };

  return (
    <div className={`editorial-card ${getBorderClass()} ${className}`} style={{ padding: '1.5rem' }}>
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', marginBottom: '0.85rem' }}>
        <span style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.08em', fontFamily: 'JetBrains Mono, monospace' }}>
          {label}
        </span>
        {Icon && (
          <div style={{ color: `var(--accent-${normalizedColor})`, opacity: 0.9 }}>
            <Icon size={18} />
          </div>
        )}
      </div>

      <div style={{ display: 'flex', alignItems: 'baseline', gap: '0.75rem', flexWrap: 'wrap' }}>
        <span style={{ fontSize: '1.85rem', fontWeight: 600, fontFamily: 'Newsreader, Georgia, serif', color: 'var(--text-heading)', letterSpacing: '-0.02em' }}>
          {value}
        </span>
        {delta && (
          <span style={{ fontSize: '0.8rem', fontWeight: 600, color: getDeltaColor(), fontFamily: 'JetBrains Mono, monospace' }}>
            {delta}
          </span>
        )}
      </div>

      {(subtext || badge) && (
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginTop: '0.85rem', borderTop: '1px solid var(--border-subtle)', paddingTop: '0.65rem', flexWrap: 'wrap', gap: '0.5rem' }}>
          {subtext && (
            <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>
              {subtext}
            </p>
          )}
          {badge && (
            <span className={`badge badge-${normalizedColor}`} style={{ fontSize: '0.65rem', padding: '0.15rem 0.5rem' }}>
              {badge}
            </span>
          )}
        </div>
      )}
    </div>
  );
};
