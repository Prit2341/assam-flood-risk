import { useEffect, useRef, useState } from 'react'
import { clsx } from 'clsx'

interface Props {
  value: string
  onChange: (date: string) => void
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const DAYS = ['Su', 'Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa']

export default function DatePicker({ value, onChange }: Props) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)

  const parsedYear = value ? Number(value.slice(0, 4)) : 2024
  const parsedMonth = value ? Number(value.slice(5, 7)) - 1 : 6
  const [viewYear, setViewYear] = useState(parsedYear)
  const [viewMonth, setViewMonth] = useState(parsedMonth)

  useEffect(() => {
    setViewYear(parsedYear)
    setViewMonth(parsedMonth)
  }, [parsedYear, parsedMonth])

  useEffect(() => {
    if (!open) return
    const onDoc = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onDoc)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDoc)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  const firstDay = new Date(viewYear, viewMonth, 1).getDay()
  const daysInMonth = new Date(viewYear, viewMonth + 1, 0).getDate()
  const cells: (number | null)[] = [
    ...Array(firstDay).fill(null),
    ...Array.from({ length: daysInMonth }, (_, i) => i + 1),
  ]

  const select = (day: number) => {
    const mm = String(viewMonth + 1).padStart(2, '0')
    const dd = String(day).padStart(2, '0')
    onChange(`${viewYear}-${mm}-${dd}`)
    setOpen(false)
  }

  const prevMonth = () => {
    if (viewMonth === 0) {
      setViewMonth(11)
      setViewYear(y => y - 1)
    } else {
      setViewMonth(m => m - 1)
    }
  }

  const nextMonth = () => {
    if (viewMonth === 11) {
      setViewMonth(0)
      setViewYear(y => y + 1)
    } else {
      setViewMonth(m => m + 1)
    }
  }

  const selectedDay =
    value && parsedYear === viewYear && parsedMonth === viewMonth ? Number(value.slice(8, 10)) : null

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        onClick={() => setOpen(o => !o)}
        className="inline-flex items-center gap-2 bg-white border border-[#CFC9BA] hover:border-spruce/50 rounded-[10px] px-3.5 py-2 text-[13px] font-semibold text-ink shadow-sheet transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-spruce tnum"
        aria-expanded={open}
        aria-label="Choose date"
      >
        <svg
          width="14"
          height="14"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <rect x="3" y="4" width="18" height="18" rx="3" />
          <path d="M16 2v4M8 2v4M3 10h18" />
        </svg>
        <span>{value || 'Pick date'}</span>
      </button>

      {open && (
        <div className="absolute right-0 top-full mt-2 w-[272px] bg-white border border-line rounded-[14px] shadow-pop p-3.5 z-[900]">
          <div className="flex items-center justify-between mb-3">
            <button
              type="button"
              onClick={prevMonth}
              className="w-7 h-7 rounded-[8px] flex items-center justify-center text-ink-muted hover:bg-paper"
              aria-label="Previous month"
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M15 18l-6-6 6-6" /></svg>
            </button>
            <div className="flex items-center gap-1.5">
              <select
                value={viewMonth}
                onChange={e => setViewMonth(Number(e.target.value))}
                className="text-[13px] font-semibold text-ink bg-transparent border border-line-soft rounded-[7px] px-1.5 py-0.5 cursor-pointer"
                aria-label="Month"
              >
                {MONTHS.map((m, i) => (
                  <option key={m} value={i}>
                    {m}
                  </option>
                ))}
              </select>
              <select
                value={viewYear}
                onChange={e => setViewYear(Number(e.target.value))}
                className="text-[13px] font-semibold text-ink bg-transparent border border-line-soft rounded-[7px] px-1.5 py-0.5 cursor-pointer tnum"
                aria-label="Year"
              >
                {Array.from({ length: 27 }, (_, i) => 2000 + i).map(y => (
                  <option key={y} value={y}>
                    {y}
                  </option>
                ))}
              </select>
            </div>
            <button
              type="button"
              onClick={nextMonth}
              className="w-7 h-7 rounded-[8px] flex items-center justify-center text-ink-muted hover:bg-paper"
              aria-label="Next month"
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M9 18l6-6-6-6" /></svg>
            </button>
          </div>

          <div className="grid grid-cols-7 mb-1">
            {DAYS.map(d => (
              <div key={d} className="text-center text-[11px] font-semibold text-ink-muted py-1">
                {d}
              </div>
            ))}
          </div>

          <div className="grid grid-cols-7 gap-0.5">
            {cells.map((d, i) => (
              <div key={i} className="flex items-center justify-center">
                {d ? (
                  <button
                    type="button"
                    onClick={() => select(d)}
                    className={clsx(
                      'w-8 h-8 rounded-[8px] text-[12.5px] tnum transition-colors',
                      d === selectedDay
                        ? 'bg-spruce text-white font-semibold'
                        : 'text-ink hover:bg-chalk',
                    )}
                  >
                    {d}
                  </button>
                ) : null}
              </div>
            ))}
          </div>

          <div className="mt-3 pt-2.5 border-t border-line-soft flex flex-wrap gap-1.5">
            {[
              ['11 Jul 2024', '2024-07-11'],
              ['29 Jun 2024', '2024-06-29'],
              ['28 Jun 2022', '2022-06-28'],
            ].map(([label, d]) => (
              <button
                key={d}
                type="button"
                onClick={() => {
                  onChange(d)
                  setOpen(false)
                }}
                className="text-[11px] font-medium px-2 py-1 rounded-[7px] bg-paper border border-line-soft text-ink-muted hover:text-spruce hover:border-spruce/40 transition-colors"
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
