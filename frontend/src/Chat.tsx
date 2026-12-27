import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { streamChat, type Source } from './api'

type Turn = {
  question: string
  steps: string[]          // what the agent is doing, e.g. "Searching documents…"
  answer: string           // grows as tokens arrive
  sources: Source[]
  timings?: Record<string, number | null>
  status: 'running' | 'done' | 'error'
  error?: string
}

const TOOL_LABEL: Record<string, string> = {
  search_documents: 'Searching your documents',
  web_search: 'Searching the web',
}

// Turn "text [1] more [2]" into text with clickable citation chips.
function withCitations(text: string, onCite: (n: number) => void): ReactNode[] {
  return text.split(/(\[\d+\])/g).map((part, i) => {
    const m = part.match(/^\[(\d+)\]$/)
    return m
      ? <button key={i} className="cite" onClick={() => onCite(Number(m[1]))}>{m[1]}</button>
      : <span key={i}>{part}</span>
  })
}

function SourceList({ sources, highlight }: { sources: Source[]; highlight: number | null }) {
  if (!sources.length) return null
  return (
    <ol className="sources">
      {sources.map((s) => (
        <li key={s.number} id={`src-${s.number}`}
          className={`${s.cited ? 'cited' : ''} ${highlight === s.number ? 'flash' : ''}`}>
          <span className="num">{s.number}</span>
          <div className="grow">
            {s.kind === 'web'
              ? <a href={s.url} target="_blank" rel="noreferrer">{s.title || s.url}</a>
              : <strong>{s.filename}, page {s.page}</strong>}
            <details>
              <summary className="muted small">{s.cited ? 'Cited' : 'Not cited'} · show text</summary>
              <p className="quote">{s.text}</p>
            </details>
          </div>
        </li>
      ))}
    </ol>
  )
}

export default function Chat({ documentIds }: { documentIds: number[] | null }) {
  const [turns, setTurns] = useState<Turn[]>([])
  const [question, setQuestion] = useState('')
  const [highlight, setHighlight] = useState<{ turn: number; n: number } | null>(null)
  const abort = useRef<AbortController | null>(null)
  const bottom = useRef<HTMLDivElement>(null)
  const running = turns.at(-1)?.status === 'running'

  useEffect(() => { bottom.current?.scrollIntoView({ block: 'end' }) }, [turns])

  // Update only the newest turn; everything else stays as it was.
  function patchLast(change: (t: Turn) => Turn) {
    setTurns((all) => [...all.slice(0, -1), change(all[all.length - 1])])
  }

  async function ask(e: FormEvent) {
    e.preventDefault()
    const q = question.trim()
    if (!q || running) return
    setQuestion('')
    setTurns((all) => [...all, { question: q, steps: [], answer: '', sources: [], status: 'running' }])
    abort.current = new AbortController()
    try {
      for await (const ev of streamChat(q, documentIds, abort.current.signal)) {
        if (ev.type === 'tool_call') {
          const label = TOOL_LABEL[ev.name] ?? ev.name
          patchLast((t) => ({ ...t, steps: [...t.steps, `${label}: “${String(ev.arguments.query ?? '')}”`] }))
        } else if (ev.type === 'tool_result') {
          patchLast((t) => ({ ...t, steps: [...t.steps.slice(0, -1), `${t.steps.at(-1)} → ${ev.count} found`] }))
        } else if (ev.type === 'token') {
          patchLast((t) => ({ ...t, answer: t.answer + ev.text }))
        } else if (ev.type === 'done') {
          patchLast((t) => ({ ...t, answer: ev.answer, sources: ev.sources, timings: ev.timings_ms, status: 'done' }))
        } else if (ev.type === 'error') {
          patchLast((t) => ({ ...t, status: 'error', error: ev.message }))
        }
      }
    } catch (err) {
      const stopped = (err as Error).name === 'AbortError'
      patchLast((t) => ({ ...t, status: stopped ? 'done' : 'error', error: stopped ? undefined : (err as Error).message }))
    }
  }

  function cite(turn: number, n: number) {
    setHighlight({ turn, n })
    document.getElementById(`turn-${turn}`)?.querySelector(`#src-${n}`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }

  return (
    <section className="chat">
      {turns.length === 0 && (
        <div className="empty">
          <h1>Ask your documents</h1>
          <p className="muted">Upload a file on the left, then ask a question. Answers cite the page they came from.</p>
        </div>
      )}
      {turns.map((t, i) => (
        <article key={i} id={`turn-${i}`} className="turn">
          <p className="question">{t.question}</p>
          {t.steps.length > 0 && (
            <ul className="steps">{t.steps.map((s, j) => <li key={j}>{s}</li>)}</ul>
          )}
          <div className="answer">
            {t.answer ? withCitations(t.answer, (n) => cite(i, n)) : t.status === 'running' && <span className="muted">Thinking…</span>}
            {t.status === 'running' && t.answer && <span className="caret" />}
          </div>
          {t.error && <p className="error">{t.error}</p>}
          <SourceList sources={t.sources} highlight={highlight?.turn === i ? highlight.n : null} />
          {t.timings && (
            <p className="muted small">
              First word {((t.timings.first_token ?? 0) / 1000).toFixed(2)} s · total {((t.timings.total ?? 0) / 1000).toFixed(2)} s
            </p>
          )}
        </article>
      ))}
      <div ref={bottom} />
      <form className="ask" onSubmit={ask}>
        <input value={question} onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question about your documents…" maxLength={2000} />
        {running
          ? <button type="button" onClick={() => abort.current?.abort()}>Stop</button>
          : <button type="submit" className="primary" disabled={!question.trim()}>Ask</button>}
      </form>
    </section>
  )
}
