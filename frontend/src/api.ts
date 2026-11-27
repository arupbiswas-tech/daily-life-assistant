// Typed client for the FastAPI backend. All calls use relative /api URLs:
// Vite's dev proxy (npm run dev) or nginx (Docker) forwards them to the backend.

export interface ToolStep {
  id?: string
  name: string
  args: Record<string, unknown>
  result: string
  running?: boolean
}

export interface ChatResponse {
  thread_id: string
  reply: string
  steps: ToolStep[]
}

export interface Task {
  id: number
  title: string
  due_date: string | null
  done: boolean
  created_at: string
}

export interface DocumentInfo {
  id: string
  filename: string
  pages: number
  chunks: number
  size_bytes: number
  uploaded_at: string
}

/** A document passage the agent retrieved; `cite_as` is how the answer cites it. */
export interface Source {
  cite_as: string
  text: string
}

export interface Note {
  id: string
  text: string
  created_at: string | null
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  })
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new Error(body?.detail ?? `Request failed (${res.status})`)
  }
  return res.json() as Promise<T>
}

// Events sent by POST /api/chat/stream (Server-Sent Events)
export type StreamEvent =
  | { type: 'token'; text: string }
  | { type: 'tool_start'; id: string; name: string; args: Record<string, unknown> }
  | { type: 'tool_end'; id: string; name: string; result: string; sources: Source[] }
  | { type: 'done'; thread_id: string; reply: string }
  | { type: 'error'; message: string }

/**
 * Send a message and receive the agent's progress as it happens.
 * EventSource only supports GET, so this reads the SSE stream from fetch() directly.
 */
async function chatStream(
  message: string,
  threadId: string | null,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, thread_id: threadId }),
    signal,
  })
  if (!res.ok || !res.body) {
    const body = await res.json().catch(() => null)
    throw new Error(body?.detail ?? `Request failed (${res.status})`)
  }

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += value
    // Events are separated by a blank line; keep any partial event in the buffer
    const blocks = buffer.split('\n\n')
    buffer = blocks.pop() ?? ''
    for (const block of blocks) {
      const data = block
        .split('\n')
        .filter((line) => line.startsWith('data: '))
        .map((line) => line.slice(6))
        .join('\n')
      if (data) onEvent(JSON.parse(data) as StreamEvent)
    }
  }
}

export const api = {
  chatStream,
  chat: (message: string, threadId: string | null) =>
    request<ChatResponse>('/chat', {
      method: 'POST',
      body: JSON.stringify({ message, thread_id: threadId }),
    }),
  tasks: () => request<Task[]>('/tasks'),
  toggleTask: (id: number) => request<Task>(`/tasks/${id}/toggle`, { method: 'POST' }),
  notes: () => request<Note[]>('/notes'),
  documents: () => request<DocumentInfo[]>('/documents'),
  deleteDocument: async (id: string) => {
    const res = await fetch(`/api/documents/${id}`, { method: 'DELETE' })
    if (!res.ok) throw new Error(`Delete failed (${res.status})`)
  },
  uploadDocument: async (file: File): Promise<DocumentInfo> => {
    const form = new FormData()
    form.append('file', file)
    // No Content-Type header: the browser sets the multipart boundary itself
    const res = await fetch('/api/documents', { method: 'POST', body: form })
    if (!res.ok) {
      const body = await res.json().catch(() => null)
      throw new Error(body?.detail ?? `Upload failed (${res.status})`)
    }
    return res.json()
  },
}
