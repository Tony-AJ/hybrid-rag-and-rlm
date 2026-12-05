/** @type {import('tailwindcss').Config} */
// Gloss design tokens. Paper and ink for reading; three marks carry meaning:
// viridian = stated by a source, ochre = no source states it, madder = blocked / conflicting / failed.
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        paper: '#F2F3EF',
        sheet: '#FBFBF8',
        ink: { DEFAULT: '#1C2333', soft: '#2E3646' },
        graphite: '#5A6170',
        rule: '#D5D8D0',
        viridian: { DEFAULT: '#1F7A6B', wash: '#DCEBE6', deep: '#135247' },
        ochre: { DEFAULT: '#A8730F', wash: '#F3E6C8' },
        madder: { DEFAULT: '#A3383C', wash: '#F3DCDA' },
        // kept for the research lab pages
        primary: {
          50: '#f0f9ff', 100: '#e0f2fe', 200: '#bae6fd', 300: '#7dd3fc', 400: '#38bdf8',
          500: '#0ea5e9', 600: '#0284c7', 700: '#0369a1', 800: '#075985', 900: '#0c4a6e',
        },
      },
      fontFamily: {
        read: ['"Literata Variable"', 'Georgia', 'serif'],
        ui: ['"Schibsted Grotesk Variable"', 'system-ui', 'sans-serif'],
      },
      fontSize: {
        // modular scale 1.2 from 15px for UI; reading text is set larger
        xs: ['12.5px', '18px'],
        sm: ['13.5px', '20px'],
        base: ['15px', '23px'],
        read: ['17.5px', '30px'],
        lg: ['18px', '26px'],
        xl: ['21.6px', '28px'],
        '2xl': ['26px', '32px'],
        '3xl': ['31px', '36px'],
        '4xl': ['44px', '48px'],
      },
      maxWidth: { measure: '68ch' },
      boxShadow: {
        lift: '0 1px 0 #D5D8D0, 0 8px 24px -12px rgba(28,35,51,0.25)',
      },
      keyframes: {
        ink: { from: { backgroundSize: '0% 2px' }, to: { backgroundSize: '100% 2px' } },
        trail: { from: { transform: 'scaleX(0)' }, to: { transform: 'scaleX(1)' } },
        slide: { from: { transform: 'translateX(-100%)' }, to: { transform: 'translateX(300%)' } },
        drawer: { from: { transform: 'translateX(24px)', opacity: '0' }, to: { transform: 'none', opacity: '1' } },
        rise: { from: { transform: 'translateY(8px)', opacity: '0' }, to: { transform: 'none', opacity: '1' } },
        step: { from: { opacity: '0', transform: 'translateX(-4px)' }, to: { opacity: '1', transform: 'none' } },
      },
      animation: {
        ink: 'ink 600ms ease-out both',
        trail: 'trail 400ms ease-out both',
      },
    },
  },
  plugins: [],
}
