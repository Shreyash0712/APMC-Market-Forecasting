/**
 * File: web/src/main.tsx
 * Role: Web Application Bootstrap & React Mounting Point
 * Description: Renders the root React 19 application into the DOM under StrictMode, 
 * loading global styles, KaTeX fonts, and layout tokens.
 * Dependencies: react, react-dom, ./styles/index.css, ./App.tsx
 */

import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './styles/index.css';
import App from './App.tsx';

const rootElement = document.getElementById('root');
if (rootElement) {
  createRoot(rootElement).render(
    <StrictMode>
      <App />
    </StrictMode>
  );
}
