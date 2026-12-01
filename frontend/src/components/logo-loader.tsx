// The DataRobot symbol's nine bricks, [x, y, width], top to bottom. Each is 8.39 high.
const BRICKS = [
  [0, 0, 39.15],
  [39.15, 8.39, 19.58],
  [0, 16.78, 39.15],
  [58.73, 25.17, 19.58],
  [0, 33.56, 58.73],
  [58.73, 41.95, 19.58],
  [0, 50.34, 39.15],
  [39.15, 58.73, 19.58],
  [0, 67.12, 39.15],
];

/** A loading mark: a wave of light runs down the symbol's bricks. The shape never changes. */
export function LogoLoader({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 78.31 75.51" role="status" aria-label="Loading" className={className}>
      <style>{`
        @keyframes logo-loader-brick { 0%, 100% { opacity: 0.15 } 35%, 55% { opacity: 1 } }
        .logo-loader-brick { animation: logo-loader-brick 1.4s ease-in-out infinite backwards }
        @media (prefers-reduced-motion: reduce) { .logo-loader-brick { animation: none } }
      `}</style>
      {BRICKS.map(([x, y, width], i) => (
        <rect
          key={y}
          className="logo-loader-brick"
          x={x}
          y={y}
          width={width}
          height={8.39}
          fill="currentColor"
          style={{ animationDelay: `${i * 0.09}s` }}
        />
      ))}
    </svg>
  );
}
