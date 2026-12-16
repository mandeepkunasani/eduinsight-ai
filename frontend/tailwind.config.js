/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: { sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"], mono: ["JetBrains Mono", "ui-monospace", "monospace"] },
      colors: {
        navy: { 950: "#070b17", 900: "#0b1222", 850: "#0f172b", 800: "#131d35", 750: "#18233f", 700: "#1e2a4a", 600: "#2a3a63" },
      },
      boxShadow: { card: "0 1px 0 0 rgba(255,255,255,0.04) inset, 0 8px 24px -12px rgba(0,0,0,0.5)" },
    },
  },
  plugins: [],
};
