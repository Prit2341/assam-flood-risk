import { clsx } from 'clsx'
import { District, displayDistrict } from '../types'

interface LayerOption {
  id: string
  label: string
  disabled?: boolean
}

interface Props {
  districts: District[]
  active: string
  onDistrictChange: (id: string) => void
  mode: 'susc' | 'sim'
  layers: LayerOption[]
  activeLayer: string
  onLayerChange: (id: string) => void
  opacity: number
  onOpacityChange: (v: number) => void
  onOpenNotes: () => void
  mobileOpen: boolean
  onCloseMobile: () => void
}

const FALLBACK_DISTRICTS: { id: string; label: string; score: string }[] = [
  { id: 'marigaon', label: 'Morigaon', score: '0.95' },
  { id: 'nagaon', label: 'Nagaon', score: '0.94' },
  { id: 'karimganj', label: 'Karimganj', score: '0.96' },
  { id: 'sivasagar', label: 'Sivasagar', score: '0.94' },
]

export default function Sidebar({
  districts,
  active,
  onDistrictChange,
  mode,
  layers,
  activeLayer,
  onLayerChange,
  opacity,
  onOpacityChange,
  onOpenNotes,
  mobileOpen,
  onCloseMobile,
}: Props) {
  const list = districts.length
    ? districts.map(d => ({
        id: d.id,
        label: displayDistrict(d.id, d.label),
        score: d.h1_corr ? d.h1_corr.toFixed(2) : '—',
      }))
    : FALLBACK_DISTRICTS

  const content = (
    <aside className="flex flex-col h-full w-[248px] bg-spruce text-[#F4F1E8] rounded-[12px] px-4 py-5 shadow-rail">
      {/* Brand — clean typography, no rounded-square icon badge */}
      <div className="px-1.5 pb-4 mb-3.5 border-b border-white/15">
        <div className="text-[18px] font-bold leading-tight tracking-[-0.015em] text-white">
          Assam Flood Risk
        </div>
        <div className="text-[12.5px] text-[#B7CEC2] mt-0.5">Hydrology &amp; forecast</div>
      </div>

      {/* Districts */}
      <div className="text-[12px] font-semibold text-[#A4C1B2] px-2 mb-1.5 flex items-center justify-between">
        <span>Districts</span>
        <span className="font-normal text-[#A4C1B2]" title={mode === 'sim' ? 'Simulation domain' : '1-hour rainfall correlation (test period)'}>
          {mode === 'sim' ? 'domain' : '1h corr'}
        </span>
      </div>
      <nav aria-label="Districts" className="space-y-0.5">
        {list.map(d => {
          const isActive =
            d.id === active ||
            (mode === 'sim' &&
              ((active === 'marigaon' && d.id === 'nagaon') || (active === 'nagaon' && d.id === 'marigaon')))
          const rightLabel =
            mode === 'sim'
              ? d.id === 'marigaon' || d.id === 'nagaon'
                ? 'Kopili'
                : d.id === 'sivasagar'
                ? 'Dikhow'
                : 'Longai'
              : d.score
          return (
            <button
              key={d.id}
              type="button"
              onClick={() => {
                onDistrictChange(d.id)
                onCloseMobile()
              }}
              className={clsx(
                'w-full flex items-center justify-between px-2.5 py-2 rounded-[8px] text-[14px] transition-colors text-left focus-visible:outline focus-visible:outline-2 focus-visible:outline-amber',
                isActive
                  ? 'bg-spruce-mid text-white font-semibold'
                  : 'text-[#DDE8E2] hover:bg-white/[0.08]',
              )}
            >
              <span className="truncate">{d.label}</span>
              <span className="tnum text-[12.5px] text-[#CBE0D5]">{rightLabel}</span>
            </button>
          )
        })}
      </nav>

      {mode === 'susc' ? (
        <>
          {/* Map layers */}
          <div className="text-[12px] font-semibold text-[#A4C1B2] px-2 mt-5 mb-1.5">
            Map layers
          </div>
          <div role="radiogroup" aria-label="Map layers" className="space-y-0.5 overflow-y-auto pr-0.5 flex-1 min-h-0">
            {layers.map(l => {
              const isActive = l.id === activeLayer
              return (
                <button
                  key={l.id}
                  type="button"
                  role="radio"
                  aria-checked={isActive}
                  disabled={l.disabled}
                  onClick={() => {
                    onLayerChange(l.id)
                    onCloseMobile()
                  }}
                  title={l.label}
                  className={clsx(
                    'w-full flex items-center gap-2 px-2 py-[5px] rounded-[7px] text-[13px] leading-snug text-left transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-amber',
                    isActive
                      ? 'bg-white/10 text-white font-semibold'
                      : 'text-[#CFE0D7] hover:bg-white/[0.06]',
                    l.disabled && 'opacity-45 cursor-not-allowed hover:bg-transparent',
                  )}
                >
                  <span
                    className={clsx(
                      'w-[13px] h-[13px] rounded-full border-[1.5px] flex items-center justify-center shrink-0',
                      isActive ? 'border-amber' : 'border-[#93B3A3]',
                    )}
                  >
                    {isActive && <span className="w-[7px] h-[7px] rounded-full bg-amber" />}
                  </span>
                  <span className="truncate">{l.label}</span>
                </button>
              )
            })}
          </div>

          {/* Opacity control */}
          <div className="mt-4 pt-3 border-t border-white/15 px-1.5">
            <div className="flex items-center justify-between text-[12px] text-[#C4D9CE] mb-1.5">
              <span>Overlay opacity</span>
              <span className="tnum font-semibold text-white">{Math.round(opacity * 100)}%</span>
            </div>
            <input
              type="range"
              min={0.2}
              max={1}
              step={0.05}
              value={opacity}
              onChange={e => onOpacityChange(+e.target.value)}
              className="w-full h-1.5 rounded-full cursor-pointer"
              style={{ accentColor: '#E09F5A' }}
              aria-label="Map overlay opacity"
            />
          </div>
        </>
      ) : (
        <div className="mt-5 px-2 flex-1 text-[12.5px] text-[#C4D9CE] leading-relaxed space-y-3">
          <p>
            Fast AI surrogate copying HEC-RAS 2D depth maps across the whole river basin.
          </p>
          <p>
            <strong className="text-white font-semibold">Nagaon</strong> and{' '}
            <strong className="text-white font-semibold">Morigaon</strong> share one Kopili model domain.
          </p>
          <p className="text-[#A4C1B2] text-[12px]">
            Only one region loads into memory at a time. Switching takes roughly 10–20 seconds.
          </p>
        </div>
      )}

      {/* Footer note */}
      <button
        type="button"
        onClick={() => {
          onOpenNotes()
          onCloseMobile()
        }}
        className="mt-4 w-full text-left bg-black/20 hover:bg-black/30 transition-colors rounded-[12px] px-3.5 py-3 text-[12px] text-[#C4D9CE] leading-relaxed focus-visible:outline focus-visible:outline-2 focus-visible:outline-amber"
      >
        Held-out year predictions. Detailed metrics and model limits stay tucked inside{' '}
        <strong className="text-white font-semibold underline decoration-amber/70 underline-offset-2">
          Model Notes
        </strong>
        .
      </button>
    </aside>
  )

  return (
    <>
      {/* Desktop rail */}
      <div className="hidden lg:block shrink-0 sticky top-3 h-[calc(100vh-24px)]">{content}</div>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-[1000] lg:hidden flex">
          <div className="fixed inset-0 bg-[#142019]/50" onClick={onCloseMobile} />
          <div className="relative z-10 p-3 h-full max-w-[85vw]">{content}</div>
        </div>
      )}
    </>
  )
}
