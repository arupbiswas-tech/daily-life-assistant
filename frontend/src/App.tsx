import { useCallback, useEffect, useRef, useState } from 'react'
import type { FormEvent, KeyboardEvent } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { api } from './api'
import type { Note, Task, ToolStep } from './api'

interface Message {
  role: 'user' | 'assistant' | 'error'
  text: string
  steps?: ToolStep[]
}

const THREAD_KEY = 'assistant.thread_id'

const SUGGESTIONS = [
  "Add 'pay electricity bill' to my tasks for Friday",
  "What's on my list today?",
  'Remember: the spare house key is with the neighbour in 4B',
  'Will it rain tomorrow? Should I carry an umbrella?',
]

export default function App() {
  const [threadId, setThreadId] = useState<string | null>(() => localStorage.getItem(THREAD_KEY))
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [tasks, setTasks] = useState<Task[]>([])
  const [notes, setNotes] = useState<Note[]>([])
  const bottomRef = useRef<HTMLDivElement>(null)

  const refreshSidebar = useCallback(() => {
    api.tasks().then(setTasks).catch(() => {})
    api.notes().then(setNotes).catch(() => {})
  }, [])

  // Effects must return nothing (or a cleanup function), so use braces here.
  useEffect(() => {
    refreshSidebar()
  }, [refreshSidebar])
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, busy])

  async function send(text: string) {
    const message = text.trim()
    if (!message || busy) return
    setInput('')
    setMessages((m) => [...m, { role: 'user', text: message }])
    setBusy(true)
    try {
      const res = await api.chat(message, threadId)
      setThreadId(res.thread_id)
      localStorage.setItem(THREAD_KEY, res.thread_id)
      setMessages((m) => [...m, { role: 'assistant', text: res.reply, steps: res.steps }])
      if (res.steps.length) refreshSidebar()
    } catch (err) {
      setMessages((m) => [...m, { role: 'error', text: (err as Error).message }])
    } finally {
      setBusy(false)
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault()
    send(input)
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      send(input)
    }
  }

  function newChat() {
    localStorage.removeItem(THREAD_KEY)
    setThreadId(null)
    setMessages([])
  }

  async function toggle(id: number) {
    const updated = await api.toggleTask(id)
    setTasks((ts) => ts.map((t) => (t.id === id ? updated : t)))
  }

  const openTasks = tasks.filter((t) => !t.done)
  const doneTasks = tasks.filter((t) => t.done)

  return (
    <div className="layout">
      <main className="chat">
        <header className="chat-header">
          <h1>Daily Life Assistant</h1>
          <button className="ghost" onClick={newChat} disabled={busy}>
            New chat
          </button>
        </header>

        <div className="messages">
          {messages.length === 0 && (
            <div className="empty">
              <p>Ask me to manage tasks, remember things, or check the weather.</p>
              <div className="suggestions">
                {SUGGESTIONS.map((s) => (
                  <button key={s} onClick={() => send(s)}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m, i) => (
            <div key={i} className={`msg ${m.role}`}>
              {m.steps && m.steps.length > 0 && (
                <details className="steps">
                  <summary>
                    Used {m.steps.length} tool{m.steps.length > 1 ? 's' : ''}:{' '}
                    {[...new Set(m.steps.map((s) => s.name))].join(', ')}
                  </summary>
                  {m.steps.map((s, j) => (
                    <div key={j} className="step">
                      <code>
                        {s.name}({JSON.stringify(s.args)})
                      </code>
                      <pre>{s.result}</pre>
                    </div>
                  ))}
                </details>
              )}
              {m.role === 'assistant' ? (
                <div className="bubble markdown">
                  <Markdown remarkPlugins={[remarkGfm]}>{m.text || '(no reply)'}</Markdown>
                </div>
              ) : (
                <div className="bubble">{m.text}</div>
              )}
            </div>
          ))}

          {busy && (
            <div className="msg assistant">
              <div className="bubble thinking">Thinking…</div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        <form className="composer" onSubmit={onSubmit}>
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder="Message your assistant…  (Enter to send, Shift+Enter for a new line)"
            rows={2}
            autoFocus
          />
          <button type="submit" disabled={busy || !input.trim()}>
            Send
          </button>
        </form>
      </main>

      <aside className="sidebar">
        <section>
          <h2>Tasks</h2>
          {openTasks.length === 0 && <p className="muted">Nothing to do. Nice!</p>}
          <ul className="tasks">
            {[...openTasks, ...doneTasks].map((t) => (
              <li key={t.id} className={t.done ? 'done' : ''}>
                <label>
                  <input type="checkbox" checked={t.done} onChange={() => toggle(t.id)} />
                  <span>{t.title}</span>
                </label>
                {t.due_date && <span className="due">{t.due_date}</span>}
              </li>
            ))}
          </ul>
        </section>

        <section>
          <h2>Notes</h2>
          {notes.length === 0 && <p className="muted">No notes yet.</p>}
          <ul className="notes">
            {notes.map((n) => (
              <li key={n.id}>{n.text}</li>
            ))}
          </ul>
        </section>
      </aside>
    </div>
  )
}
