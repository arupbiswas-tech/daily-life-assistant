import { useCallback, useEffect, useRef, useState } from 'react'
import type { FormEvent, KeyboardEvent } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { api } from './api'
import type { Note, StreamEvent, Task, ToolStep } from './api'

interface Message {
  role: 'user' | 'assistant' | 'error'
  text: string
  steps?: ToolStep[]
  streaming?: boolean
}

const THREAD_KEY = 'assistant.thread_id'

// crypto.randomUUID needs a secure context (https or localhost); fall back elsewhere
const newThreadId = () =>
  globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`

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
  const abortRef = useRef<AbortController | null>(null)

  const refreshSidebar = useCallback(() => {
    api.tasks().then(setTasks).catch(() => {})
    api.notes().then(setNotes).catch(() => {})
  }, [])

  // Effects must return nothing (or a cleanup function), so use braces here.
  useEffect(() => {
    refreshSidebar()
  }, [refreshSidebar])
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ block: 'end' })
  }, [messages])

  /** Apply a change to the assistant message that is currently streaming (the last one). */
  function updateReply(change: (msg: Message) => Message) {
    setMessages((all) => [...all.slice(0, -1), change(all[all.length - 1])])
  }

  function handleEvent(event: StreamEvent) {
    switch (event.type) {
      case 'token':
        updateReply((m) => ({ ...m, text: m.text + event.text }))
        break
      case 'tool_start':
        // Any text before a tool call was a preamble; the real answer comes after the tools
        updateReply((m) => ({
          ...m,
          text: '',
          steps: [
            ...(m.steps ?? []),
            { id: event.id, name: event.name, args: event.args, result: '', running: true },
          ],
        }))
        break
      case 'tool_end':
        updateReply((m) => ({
          ...m,
          steps: m.steps?.map((s) =>
            s.id === event.id ? { ...s, result: event.result, running: false } : s,
          ),
        }))
        refreshSidebar() // tasks and notes appear as soon as a tool changes them
        break
      case 'done':
        updateReply((m) => ({ ...m, text: event.reply || m.text, streaming: false }))
        break
      case 'error':
        updateReply(() => ({ role: 'error', text: event.message }))
        break
    }
  }

  async function send(text: string) {
    const message = text.trim()
    if (!message || busy) return

    // Create the thread id here, so a stopped reply still belongs to this conversation
    const id = threadId ?? newThreadId()
    if (!threadId) {
      setThreadId(id)
      localStorage.setItem(THREAD_KEY, id)
    }

    setInput('')
    setMessages((m) => [
      ...m,
      { role: 'user', text: message },
      { role: 'assistant', text: '', steps: [], streaming: true },
    ])
    setBusy(true)
    const controller = new AbortController()
    abortRef.current = controller
    try {
      await api.chatStream(message, id, handleEvent, controller.signal)
    } catch (err) {
      if ((err as Error).name === 'AbortError') {
        updateReply((m) => ({ ...m, text: m.text || '_(stopped)_' }))
      } else {
        updateReply(() => ({ role: 'error', text: (err as Error).message }))
      }
    } finally {
      // Ends the "streaming" state even if the connection closed without a done event
      updateReply((m) => ({ ...m, streaming: false }))
      abortRef.current = null
      setBusy(false)
    }
  }

  function stop() {
    abortRef.current?.abort()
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
              {/* While streaming: live list of tool calls. Afterwards: collapsible details. */}
              {m.streaming && m.steps && m.steps.length > 0 && (
                <ul className="live-steps">
                  {m.steps.map((s) => (
                    <li key={s.id} className={s.running ? 'running' : 'finished'}>
                      <span className="status" aria-hidden="true">
                        {s.running ? '' : '✓'}
                      </span>
                      <code>{s.name}</code>
                      <span className="muted">{s.running ? 'running…' : 'done'}</span>
                    </li>
                  ))}
                </ul>
              )}
              {!m.streaming && m.steps && m.steps.length > 0 && (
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
              {m.role !== 'assistant' ? (
                <div className="bubble">{m.text}</div>
              ) : m.streaming && !m.text ? (
                <div className="bubble thinking">
                  {m.steps?.some((s) => s.running) ? 'Working…' : 'Thinking…'}
                </div>
              ) : (
                <div className={`bubble markdown${m.streaming ? ' streaming' : ''}`}>
                  <Markdown remarkPlugins={[remarkGfm]}>{m.text || '(no reply)'}</Markdown>
                </div>
              )}
            </div>
          ))}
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
          {busy ? (
            <button type="button" className="stop" onClick={stop}>
              Stop
            </button>
          ) : (
            <button type="submit" disabled={!input.trim()}>
              Send
            </button>
          )}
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
