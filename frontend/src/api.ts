// Typed client for the FastAPI backend. All calls use relative /api URLs:
// Vite's dev proxy (npm run dev) or nginx (Docker) forwards them to the backend.

export interface ToolStep {
  name: string
  args: Record<string, unknown>
  result: string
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

export const api = {
  chat: (message: string, threadId: string | null) =>
    request<ChatResponse>('/chat', {
      method: 'POST',
      body: JSON.stringify({ message, thread_id: threadId }),
    }),
  tasks: () => request<Task[]>('/tasks'),
  toggleTask: (id: number) => request<Task>(`/tasks/${id}/toggle`, { method: 'POST' }),
  notes: () => request<Note[]>('/notes'),
}
