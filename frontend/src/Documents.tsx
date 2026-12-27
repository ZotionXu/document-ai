import { useRef, useState } from 'react'
import { deleteDocument, uploadDocument, type DocumentInfo } from './api'

type Props = {
  documents: DocumentInfo[]
  selected: Set<number>
  onToggle: (id: number) => void
  onChanged: () => Promise<void>
}

export default function Documents({ documents, selected, onToggle, onChanged }: Props) {
  const input = useRef<HTMLInputElement>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)

  async function upload(files: FileList | null) {
    if (!files?.length) return
    setBusy(true)
    setError('')
    try {
      for (const file of Array.from(files)) await uploadDocument(file)
      await onChanged()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
      if (input.current) input.current.value = ''
    }
  }

  async function remove(doc: DocumentInfo) {
    if (!confirm(`Delete ${doc.filename}?`)) return
    try {
      await deleteDocument(doc.id)
      await onChanged()
    } catch (e) {
      setError((e as Error).message)
    }
  }

  return (
    <aside className="panel">
      <h2>Documents</h2>
      <div
        className={`drop ${dragging ? 'over' : ''}`}
        onClick={() => input.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); upload(e.dataTransfer.files) }}
      >
        {busy ? 'Reading and indexing…' : 'Drop PDF, TXT or MD here, or click to choose'}
        <input ref={input} type="file" accept=".pdf,.txt,.md" multiple hidden
          onChange={(e) => upload(e.target.files)} />
      </div>
      {error && <p className="error">{error}</p>}
      {documents.length === 0 ? (
        <p className="muted">No documents yet.</p>
      ) : (
        <>
          <p className="muted small">
            {selected.size === 0 ? 'Searching all documents. Tick some to narrow it down.' : `Searching ${selected.size} selected.`}
          </p>
          <ul className="docs">
            {documents.map((d) => (
              <li key={d.id}>
                <label>
                  <input type="checkbox" checked={selected.has(d.id)} onChange={() => onToggle(d.id)} />
                  <span className="grow">
                    <span className="name">{d.filename}</span>
                    <span className="muted small">{d.pages} pages · {d.chunks} chunks</span>
                  </span>
                </label>
                <button className="icon" title="Delete" onClick={() => remove(d)}>×</button>
              </li>
            ))}
          </ul>
        </>
      )}
    </aside>
  )
}
