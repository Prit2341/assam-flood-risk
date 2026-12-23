import { useEffect, useRef, useState } from 'react'
import { clsx } from 'clsx'
import type { AgentAction, AgentCard } from '../types'

type Msg = { role: 'user' | 'assistant'; content: string; cards?: AgentCard[]; error?: boolean }
type Status = { ready: boolean; used_today: number; daily_limit: number }

interface Props {
  open: boolean
  onClose: () => void
  district: string
  date: string
  onAction: (a: AgentAction, view: 'susc' | 'sim' | 'sim3d') => void
}

const EXAMPLES = [
  'Show flood likelihood and the simulation for this date',
  'Will it flood here in the next 3 days?',
  'What if 100 mm of rain falls in 24 hours here?',
  'Which circles here have the highest flood risk?',
]

const btn =
  'px-2.5 py-1 rounded-[7px] border border-line bg-white hover:border-spruce/50 text-[12px] font-semibold text-spruce focus-visible:outline focus-visible:outline-2 focus-visible:outline-spruce'

export default function AssistantPanel({ open, onClose, district, date, onAction }: Props) {
  const [msgs, setMsgs] = useState<Msg[]>([])
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState<Status | null>(null)
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    fetch('/api/agent/status')
      .then(r => (r.ok ? r.json() : null))
      .then(setStatus)
      .catch(() => setStatus(null))
  }, [open])

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: 'nearest' })
  }, [msgs, busy])

  const send = async (q: string) => {
    const content = q.trim()
    if (!content || busy) return
    const next: Msg[] = [...msgs, { role: 'user', content }]
    setMsgs(next)
    setText('')
    setBusy(true)
    try {
      const r = await fetch('/api/agent/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: next.filter(m => !m.error).slice(-8).map(m => ({ role: m.role, content: m.content.slice(0, 4000) })),
          district,
          date,
        }),
      })
      const d = await r.json().catch(() => null)
      if (!r.ok || !d) throw new Error(typeof d?.detail === 'string' ? d.detail : 'The assistant did not answer. Is the backend on port 8000 running?')
      setMsgs([...next, { role: 'assistant', content: d.text, cards: d.cards }])
      setStatus(s => (s ? { ...s, used_today: d.used_today } : s))
      const first = (d.cards as AgentCard[]).find(c => c.action)?.action
      const only3d = /3\s*-?\s*d/i.test(content) && !/2\s*-?\s*d/i.test(content)
      if (first) onAction(first, first.type !== 'sim' ? 'susc' : only3d ? 'sim3d' : 'sim')
    } catch (e) {
      setMsgs([...next, { role: 'assistant', content: e instanceof Error ? e.message : String(e), error: true }])
    } finally {
      setBusy(false)
    }
  }

  return (
    <aside
      aria-label="Flood assistant"
      className={clsx(
        'sheet flex-col shrink-0 w-[350px] max-w-[calc(100vw-24px)] h-[calc(100vh-24px)] z-[900]',
        'fixed right-3 top-3 shadow-pop min-[1400px]:sticky min-[1400px]:right-auto min-[1400px]:shadow-sheet',
        open ? 'flex' : 'hidden',
      )}
    >
      <div className="flex items-start justify-between gap-2 px-4 pt-3.5 pb-2.5 border-b border-line-soft">
        <div>
          <h2 className="text-[15px] font-bold text-[#2E3E35]">Flood assistant</h2>
          <p className="text-[12px] text-ink-muted tnum">
            {status ? `${status.used_today} of ${status.daily_limit} free model calls used today` : 'Asks this project’s own models'}
          </p>
        </div>
        <button type="button" onClick={onClose} aria-label="Close assistant" className="text-[20px] leading-none px-1.5 text-ink-muted hover:text-ink">
          &times;
        </button>
      </div>

      <div className="flex-1 min-h-0 overflow-y-auto px-4 py-3 space-y-3 text-[13px] leading-relaxed" aria-live="polite">
        {status && !status.ready && (
          <p className="text-[#7D4E09] bg-[#FEF3DC] border border-[#EED3A1] rounded-[8px] px-3 py-2">
            No OpenRouter key yet. Paste it into dashboard-app/backend/.env.
          </p>
        )}
        {msgs.length === 0 && (
          <div className="space-y-2">
            <p className="text-ink-muted">Ask about a date, or describe a storm. For example:</p>
            {EXAMPLES.map(x => (
              <button key={x} type="button" onClick={() => send(x)} className="block w-full text-left bg-paper border border-line-soft hover:border-spruce/50 rounded-[8px] px-3 py-2">
                {x}
              </button>
            ))}
          </div>
        )}
        {msgs.map((m, i) =>
          m.role === 'user' ? (
            <div key={i} className="ml-8 bg-spruce text-white rounded-[10px] px-3 py-2 whitespace-pre-wrap break-words">{m.content}</div>
          ) : (
            <div key={i} className="space-y-2">
              <p className={clsx('whitespace-pre-wrap break-words', m.error && 'text-[#8E1E1E] bg-[#FEE8E8] border border-[#F5BDBD] rounded-[8px] px-3 py-2')}>
                {m.content}
              </p>
              {m.cards?.map((c, k) => (
                <div key={k} className="bg-paper border border-line-soft rounded-[10px] px-3 py-2.5 space-y-1.5">
                  <div className="font-bold text-[#2E3E35]">{c.title}</div>
                  {c.error && <p className="text-[#8E1E1E]">{c.error}</p>}
                  {c.facts && (
                    <dl className="text-[12.5px] tnum">
                      {Object.entries(c.facts).map(([a, b]) => (
                        <div key={a} className="flex justify-between gap-3 py-0.5">
                          <dt className="text-ink-muted">{a}</dt>
                          <dd className="text-right font-semibold text-ink">{b}</dd>
                        </div>
                      ))}
                    </dl>
                  )}
                  {c.circles && c.circles.length > 0 && (
                    <table className="w-full text-[12.5px] tnum">
                      <thead>
                        <tr className="text-ink-muted text-left">
                          <th className="font-medium py-0.5">Revenue circle</th>
                          <th className="font-medium text-right">Flooded</th>
                          <th className="font-medium text-right">Share</th>
                        </tr>
                      </thead>
                      <tbody>
                        {c.circles.map(x => (
                          <tr key={x.circle} className="border-t border-line-soft">
                            <td className="py-0.5">{x.circle}</td>
                            <td className="text-right">{x.flooded_km2} km&sup2;</td>
                            <td className="text-right font-semibold">{x.flooded_pct}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                  {c.notes?.map(n => <p key={n} className="text-[12px] text-[#7D4E09]">{n}</p>)}
                  {c.action && (
                    <div className="flex gap-1.5 pt-0.5">
                      {c.action.type !== 'sim' ? (
                        <button type="button" className={btn} onClick={() => onAction(c.action!, 'susc')}>Show map</button>
                      ) : (
                        <>
                          <button type="button" className={btn} onClick={() => onAction(c.action!, 'sim')}>Show in 2D</button>
                          <button type="button" className={btn} onClick={() => onAction(c.action!, 'sim3d')}>Show in 3D</button>
                        </>
                      )}
                    </div>
                  )}
                </div>
              ))}
            </div>
          ),
        )}
        {busy && <p className="text-ink-muted">Running the models. This can take up to a minute.</p>}
        <div ref={endRef} />
      </div>

      <form
        className="flex gap-2 p-3 border-t border-line-soft"
        onSubmit={e => {
          e.preventDefault()
          send(text)
        }}
      >
        <textarea
          value={text}
          onChange={e => setText(e.target.value)}
          onKeyDown={e => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault()
              send(text)
            }
          }}
          rows={2}
          maxLength={2000}
          placeholder="Ask a question"
          aria-label="Question for the assistant"
          className="flex-1 min-w-0 resize-none bg-paper border border-line rounded-[8px] px-2.5 py-1.5 text-[13px] text-ink"
        />
        <button type="submit" disabled={busy || !text.trim()} className="self-end bg-sienna hover:bg-sienna-dk disabled:opacity-50 text-white rounded-[8px] px-3.5 py-2 text-[13px] font-semibold">
          Ask
        </button>
      </form>
    </aside>
  )
}
