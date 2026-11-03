/**
 * File: web/src/components/layout/Navbar.tsx
 * Role: Editorial Header & Chronological Navigation Bar
 * Description: Sleek, non-scrunched sticky navigation bar for the research walkthrough.
 * Features clean editorial typography, zero-wrapping chronological chapter pills,
 * live telemetry indicator, and responsive mobile drawer navigation.
 * Dependencies: react, lucide-react
 */

import React, { useState, useEffect } from 'react';
import { Menu, X } from 'lucide-react';

const NAV_LINKS = [
  { href: '#prologue', label: 'Prologue', num: '00' },
  { href: '#chapter-1-paradox', label: 'Paradox', num: '01' },
  { href: '#step-2-economics', label: 'Economics', num: '02' },
  { href: '#step-1-stgnn', label: 'ST-GNN', num: '03' },
  { href: '#step-3-routing', label: 'Wardrop Router', num: '04' },
  { href: '#step-4-simulation', label: 'Simulation', num: '05' },
  { href: '#step-5-stress', label: 'Stress Tests', num: '06' },
  { href: '#benchmarks', label: 'Synthesis', num: '07' },
];

export const Navbar: React.FC = () => {
  const [isScrolled, setIsScrolled] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  useEffect(() => {
    const handleScroll = () => {
      setIsScrolled(window.scrollY > 20);
    };
    window.addEventListener('scroll', handleScroll);
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  return (
    <nav
      style={{
        position: 'sticky',
        top: 0,
        zIndex: 1000,
        backgroundColor: isScrolled ? 'rgba(11, 13, 15, 0.97)' : 'rgba(11, 13, 15, 0.90)',
        backdropFilter: 'blur(16px)',
        WebkitBackdropFilter: 'blur(16px)',
        borderBottom: `1px solid ${isScrolled ? 'var(--border-medium)' : 'var(--border-subtle)'}`,
        transition: 'all var(--transition-normal)',
      }}
    >
      <div
        style={{
          maxWidth: '1440px',
          margin: '0 auto',
          padding: '0 1.5rem',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          height: '4rem',
          gap: '1rem',
        }}
      >
        {/* Editorial Brand / Logo */}
        <a
          href="#prologue"
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '0.65rem',
            textDecoration: 'none',
            flexShrink: 0,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span
              style={{
                fontSize: '1.05rem',
                fontWeight: 600,
                color: 'var(--text-heading)',
                letterSpacing: '-0.02em',
                fontFamily: 'Newsreader, Georgia, serif',
                whiteSpace: 'nowrap',
              }}
            >
              The Geometry of Arbitrage
            </span>
            
          </div>
        </a>

        {/* Desktop Chronological Navigation */}
        <div
          className="desktop-nav"
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '0.15rem',
            overflowX: 'auto',
            scrollbarWidth: 'none',
            msOverflowStyle: 'none',
          }}
        >
          {NAV_LINKS.map((link) => (
            <a
              key={link.href}
              href={link.href}
              style={{
                fontSize: '0.78rem',
                fontWeight: 500,
                color: 'var(--text-secondary)',
                padding: '0.35rem 0.6rem',
                borderRadius: 'var(--radius-xs)',
                textDecoration: 'none',
                whiteSpace: 'nowrap',
                flexShrink: 0,
                transition: 'all var(--transition-fast)',
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.color = 'var(--text-heading)';
                e.currentTarget.style.backgroundColor = 'var(--bg-surface-elevated)';
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.color = 'var(--text-secondary)';
                e.currentTarget.style.backgroundColor = 'transparent';
              }}
            >
              <span style={{ opacity: 0.45, marginRight: '0.3rem', fontFamily: 'JetBrains Mono, monospace', fontSize: '0.72rem' }}>
                {link.num}
              </span>
              {link.label}
            </a>
          ))}
        </div>

        {/* Live Engine Telemetry Pill & Mobile Toggle */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', flexShrink: 0 }}>

          {/* Mobile Menu Toggle Button */}
          <button
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
            className="btn btn-outline mobile-menu-btn"
            style={{ padding: '0.4rem', display: 'none' }}
            aria-label="Toggle Navigation Menu"
          >
            {mobileMenuOpen ? <X size={18} /> : <Menu size={18} />}
          </button>
        </div>
      </div>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderBottom: '1px solid var(--border-medium)',
            padding: '1rem 1.5rem',
            display: 'flex',
            flexDirection: 'column',
            gap: '0.4rem',
          }}
        >
          {NAV_LINKS.map((link) => (
            <a
              key={link.href}
              href={link.href}
              onClick={() => setMobileMenuOpen(false)}
              style={{
                fontSize: '0.875rem',
                fontWeight: 600,
                color: 'var(--text-secondary)',
                padding: '0.5rem 0.75rem',
                borderRadius: 'var(--radius-xs)',
                textDecoration: 'none',
                display: 'flex',
                alignItems: 'center',
                gap: '0.5rem',
              }}
            >
              <span style={{ opacity: 0.5, fontFamily: 'JetBrains Mono, monospace', fontSize: '0.75rem' }}>
                {link.num}
              </span>
              {link.label}
            </a>
          ))}
        </div>
      )}

      <style>{`
        @media (max-width: 1180px) {
          .desktop-nav {
            display: none !important;
          }
          .mobile-menu-btn {
            display: inline-flex !important;
          }
        }
        @media (max-width: 640px) {
          .telemetry-pill {
            display: none !important;
          }
          .hide-mobile-badge {
            display: none !important;
          }
        }
      `}</style>
    </nav>
  );
};
