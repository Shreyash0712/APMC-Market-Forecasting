/**
 * File: web/src/components/common/SectionHeader.tsx
 * Role: Editorial Chapter & Section Header Component
 * Description: Renders editorial chapter kickers, Newsreader serif section titles, 
 * descriptive introductory narrative leads, and anchor tags.
 * Dependencies: react
 */

import React from 'react';

interface SectionHeaderProps {
  chapterKicker?: string;
  badge?: string;
  badgeColor?: 'tomato' | 'turmeric' | 'moss' | 'indigo';
  title: string;
  subtitle: string;
  id?: string;
}

export const SectionHeader: React.FC<SectionHeaderProps> = ({
  chapterKicker,
  badge,
  badgeColor = 'turmeric',
  title,
  subtitle,
  id,
}) => {
  return (
    <div id={id} style={{ marginBottom: '3rem', scrollMarginTop: '6rem' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', marginBottom: '0.75rem', flexWrap: 'wrap' }}>
        {chapterKicker && (
          <span className="chapter-kicker" style={{ margin: 0 }}>
            {chapterKicker}
          </span>
        )}
        {badge && (
          <span className={`badge badge-${badgeColor}`}>
            {badge}
          </span>
        )}
      </div>

      <h2 style={{ marginBottom: '1rem', color: 'var(--text-heading)', letterSpacing: '-0.02em', fontSize: 'clamp(2rem, 3.5vw, 2.75rem)' }}>
        {title}
      </h2>

      <p style={{ maxWidth: '860px', fontSize: '1.1rem', color: 'var(--text-secondary)', lineHeight: 1.8 }}>
        {subtitle}
      </p>
    </div>
  );
};
