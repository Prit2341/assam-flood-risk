/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Source Sans 3"', 'system-ui', '-apple-system', 'sans-serif'],
      },
      colors: {
        chalk: '#F4F2EB',
        paper: '#FAF9F5',
        line: '#D9D4C6',
        'line-soft': '#E8E4D9',
        spruce: '#1B4332',
        'spruce-mid': '#295B45',
        'spruce-soft': '#E6F2EB',
        amber: '#E09F5A',
        sienna: '#8C4A27',
        'sienna-dk': '#733B1D',
        river: '#216583',
        'river-soft': '#BDD4E0',
        ink: '#1D2A22',
        'ink-muted': '#526158',
      },
      boxShadow: {
        sheet: '0 2px 8px rgba(27, 67, 50, 0.05), 0 1px 2px rgba(27, 67, 50, 0.03)',
        rail: '0 4px 16px rgba(27, 67, 50, 0.14)',
        pop: '0 10px 30px rgba(23, 36, 29, 0.16)',
      },
    },
  },
  plugins: [],
}
