// Types mirror the JSON the FastAPI server sends.

export type DocumentInfo = { id: number; filename: string; pages: number; chunks: number; created_at: string }

export type Source = {
  number: number
  kind: 'document' | 'web'
  text: string
  cited: boolean
  // document sources
  filename?: string
  page?: number
  score?: number
  // web sources
  title?: string
  url?: string
}

export type ChatEvent =
  | { type: 'tool_call'; name: string; arguments: Record<string, unknown> }
  | { type: 'tool_result'; name: string; count: number }
  | { type: 'token'; text: string }
  | { type: 'done'; answer: string; sources: Source[]; timings_ms: Record<string, number | null> }
  | { type: 'error'; message: string }

async function errorText(r: Response): Promise<string> {
  try {
    const body = await r.json()
    return typeof body.detail === 'string' ? body.detail : `Request failed (${r.status})`
  } catch {
    return `Request failed (${r.status})`
  }
}

export async function listDocuments(): Promise<DocumentInfo[]> {
  const r = await fetch('/api/documents')
  if (!r.ok) throw new Error(await errorText(r))
  return r.json()
}

export async function uploadDocument(file: File): Promise<void> {
  const form = new FormData()
  form.append('file', file)
  const r = await fetch('/api/documents', { method: 'POST', body: form })
  if (!r.ok) throw new Error(await errorText(r))
}

export async function deleteDocument(id: number): Promise<void> {
  const r = await fetch(`/api/documents/${id}`, { method: 'DELETE' })
  if (!r.ok) throw new Error(await errorText(r))
}

/**
 * Ask in agent mode and yield events as they arrive.
 * The browser's EventSource only supports GET, so we POST with fetch and read
 * the response body stream ourselves: events are "data: {json}" blocks separated by a blank line.
 */
export async function* streamChat(question: string, documentIds: number[] | null, signal?: AbortSignal):
  AsyncGenerator<ChatEvent> {
  const r = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, document_ids: documentIds }),
    signal,
  })
  if (!r.ok || !r.body) throw new Error(await errorText(r))
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += value
    // A network chunk can end in the middle of an event, so keep the unfinished tail.
    let end
    while ((end = buffer.indexOf('\n\n')) !== -1) {
      const block = buffer.slice(0, end)
      buffer = buffer.slice(end + 2)
      for (const line of block.split('\n')) {
        if (line.startsWith('data: ')) yield JSON.parse(line.slice(6)) as ChatEvent
      }
    }
  }
}
