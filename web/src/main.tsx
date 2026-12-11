/**
 * File: web/src/main.tsx
 * Role: Web Application Bootstrap & React Mounting Point
 * Description: Renders the root React 19 application into the DOM under StrictMode,
 * loading the archival paper stylesheet and KaTeX mathematical typography.
 * Dependencies: react, react-dom, ./styles/paper.css, ./App.tsx
 */

import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './styles/paper.css';
import App from './App.tsx';

const rootElement = document.getElementById('root');
if (rootElement) {
  createRoot(rootElement).render(
    <StrictMode>
      <App />
    </StrictMode>
  );
}
