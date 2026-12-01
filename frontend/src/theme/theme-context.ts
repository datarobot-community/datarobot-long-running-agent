// Split from theme-provider.tsx so that file exports only components (react fast refresh).
import { createContext, useContext } from 'react';
import type { Theme } from '@/lib/api';

interface ThemeContextType {
  theme: Theme;
  setTheme: (theme: Theme) => void;
}

export const ThemeContext = createContext<ThemeContextType>({
  theme: 'light',
  setTheme: () => {},
});

export const useTheme = () => {
  return useContext(ThemeContext);
};
