'use client';
// Locally modified from the @dr-ui registry (persists via /api/settings); do not re-pull with shadcn add.

import { useState, useCallback, useEffect, useLayoutEffect, useRef } from 'react';
import { api, type Theme } from '@/lib/api';
import { ThemeContext } from './theme-context';

// localStorage is only a first-paint cache; the server's /api/settings value wins once loaded.
const themeKey = 'app-theme';

const systemTheme = (): Theme =>
  window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';

const getInitialTheme = (): Theme => {
  if (typeof window !== 'undefined') {
    const savedTheme = localStorage.getItem(themeKey);
    if (savedTheme === 'light' || savedTheme === 'dark') {
      return savedTheme;
    }
    return systemTheme();
  }
  return 'light';
};

export const ThemeProvider = ({
  children,
}: {
  children: React.ReactNode | ((props: { theme: Theme }) => React.ReactNode);
}) => {
  const [theme, setThemeState] = useState<Theme>(getInitialTheme);
  const touched = useRef(false); // a toggle before the GET returns must not be overwritten

  useLayoutEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
  }, [theme]);

  useEffect(() => {
    let live = true;
    api
      .getSettings()
      .then(({ theme: saved }) => {
        if (!live || touched.current) return;
        if (saved) localStorage.setItem(themeKey, saved);
        else localStorage.removeItem(themeKey);
        setThemeState(saved ?? systemTheme());
      })
      .catch((e) => console.warn('Loading settings failed', e));
    return () => {
      live = false;
    };
  }, []);

  // One PATCH in flight at a time; toggles made meanwhile coalesce into the latest choice,
  // sent when it settles, so the server always ends on the last theme picked.
  const unsent = useRef<Theme | null>(null);
  const saving = useRef(false);

  const save = useCallback(async () => {
    if (saving.current) return;
    saving.current = true;
    try {
      while (unsent.current) {
        const theme = unsent.current;
        unsent.current = null;
        // Not reverted on failure: the choice still applies to this page and its cache.
        await api.patchSettings({ theme }).catch((e) => console.error('Saving theme failed', e));
      }
    } finally {
      saving.current = false;
    }
  }, []);

  const setTheme = useCallback(
    (next: Theme) => {
      touched.current = true;
      setThemeState(next);
      localStorage.setItem(themeKey, next);
      unsent.current = next;
      void save();
    },
    [save],
  );

  return (
    <ThemeContext.Provider value={{ theme, setTheme }}>
      {typeof children === 'function' ? children({ theme }) : children}
    </ThemeContext.Provider>
  );
};
