import { useCallback, useEffect, useState } from 'react'
import { listDocuments, type DocumentInfo } from './api'
import Chat from './Chat'
import Documents from './Documents'

export default function App() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([])
  const [selected, setSelected] = useState<Set<number>>(new Set())
  const [error, setError] = useState('')

  const refresh = useCallback(async () => {
    try {
      const docs = await listDocuments()
      setDocuments(docs)
      // Drop ticks for documents that no longer exist.
      setSelected((s) => new Set([...s].filter((id) => docs.some((d) => d.id === id))))
      setError('')
    } catch {
      setError('Cannot reach the server. Is it running on port 8000?')
    }
  }, [])

  useEffect(() => { refresh() }, [refresh])

  function toggle(id: number) {
    setSelected((s) => {
      const next = new Set(s)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  return (
    <>
      <header className="topbar">
        <span className="logo">Document AI</span>
        {error && <span className="error">{error}</span>}
      </header>
      <div className="layout">
        <Documents documents={documents} selected={selected} onToggle={toggle} onChanged={refresh} />
        <Chat documentIds={selected.size ? [...selected] : null} />
      </div>
    </>
  )
}
