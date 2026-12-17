import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/dashboard/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/maps/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        ivory: {
          DEFAULT: "#FFF8ED",
          50: "#FFFDF9",
          100: "#FFF8ED",
          200: "#F7EDDC",
          300: "#EFE1CA",
          400: "#E2CEAE",
        },
        espresso: {
          DEFAULT: "#312726",
          950: "#1E1716",
          900: "#312726",
          800: "#473A38",
          700: "#5F504D",
          600: "#786764",
          500: "#968581",
        },
        terracotta: {
          DEFAULT: "#B85D3B",
          light: "#D77A57",
          dark: "#8F4327",
        },
        slateTeal: {
          DEFAULT: "#2F5D62",
          light: "#4A8187",
          dark: "#1F4044",
        },
      },
      fontFamily: {
        display: ["var(--font-syne)", "system-ui", "sans-serif"],
        sans: ["var(--font-jakarta)", "system-ui", "sans-serif"],
        mono: ["var(--font-jetbrains)", "ui-monospace", "monospace"],
      },
      letterSpacing: {
        monumental: "-0.04em",
        editorial: "-0.02em",
        micro: "0.18em",
      },
      borderRadius: {
        portal: "9999px",
        editorial: "1.5rem",
      },
      boxShadow: {
        editorial: "0 24px 60px -20px rgba(49, 39, 38, 0.14)",
        pill: "0 12px 32px -8px rgba(49, 39, 38, 0.12)",
      },
      transitionTimingFunction: {
        flight: "cubic-bezier(0.22, 1, 0.36, 1)",
      },
    },
  },
  plugins: [],
};

export default config;
