import { useCallback, useEffect, useRef, useState } from 'react'
import type { DragEvent, FormEvent, KeyboardEvent } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { api } from './api'
import type {
  ConfirmAction,
  DocumentInfo,
  Note,
  Source,
  StreamEvent,
  Task,
  ToolStep,
} from './api'
import { ConfirmCard } from './components/ConfirmCard'
import type { ConfirmStatus } from './components/ConfirmCard'
import { DocumentsPanel } from './components/DocumentsPanel'
import { Sources } from './components/Sources'
import { useVoiceInput } from './useVoiceInput'

const formatSeconds = (s: number) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`

function MicIcon() {
  return (
    <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
      <path
        fill="currentColor"
        d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3Zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.92V21h2v-3.08A7 7 0 0 0 19 11h-2Z"
      />
    </svg>
  )
}

interface Message {
  role: 'user' | 'assistant' | 'error'
  text: string
  steps?: ToolStep[]
  sources?: Source[]
  confirm?: { actions: ConfirmAction[]; status: ConfirmStatus }
  streaming?: boolean
}

const THREAD_KEY = 'assistant.thread_id'

// crypto.randomUUID needs a secure context (https or localhost); fall back elsewhere
const newThreadId = () =>
  globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`

// Some models cite with CJK brackets, 【file.pdf, p. 2】; show them as [file.pdf, p. 2]
const normalizeCitations = (text: string) => text.replaceAll('【', '[').replaceAll('】', ']')

const SUGGESTIONS = [
  "Add 'pay electricity bill' to my tasks for Friday",
  "What's on my list today?",
  'Remember: the spare house key is with the neighbour in 4B',
  'Will it rain tomorrow? Should I carry an umbrella?',
  'Which documents have I uploaded, and what are they about?',
]

export default function App() {
  const [threadId, setThreadId] = useState<string | null>(() => localStorage.getItem(THREAD_KEY))
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [tasks, setTasks] = useState<Task[]>([])
  const [notes, setNotes] = useState<Note[]>([])
  const [docs, setDocs] = useState<DocumentInfo[]>([])
  const [uploading, setUploading] = useState<string | null>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const bottomRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  // Voice input: the transcript goes into the message box so you can check it, then send
  const voice = useVoiceInput((text) => {
    setInput((current) => (current.trim() ? `${current.trimEnd()} ${text}` : text))
    inputRef.current?.focus()
  })
  const abortRef = useRef<AbortController | null>(null)

  const refreshSidebar = useCallback(() => {
    api.tasks().then(setTasks).catch(() => {})
    api.notes().then(setNotes).catch(() => {})
    api.documents().then(setDocs).catch(() => {})
  }, [])

  async function uploadFiles(files: File[]) {
    setUploadError(null)
    for (const file of files) {
      setUploading(file.name)
      try {
        await api.uploadDocument(file)
      } catch (err) {
        setUploadError(`${file.name}: ${(err as Error).message}`)
      }
    }
    setUploading(null)
    refreshSidebar()
  }

  async function deleteDocument(doc: DocumentInfo) {
    if (!confirm(`Delete "${doc.filename}"? The assistant will no longer be able to search it.`))
      return
    await api.deleteDocument(doc.id).catch((err) => setUploadError((err as Error).message))
    refreshSidebar()
  }

  // Drag & drop files anywhere on the chat to upload them
  function onDragOver(e: DragEvent) {
    if (!e.dataTransfer.types.includes('Files')) return
    e.preventDefault()
    setDragging(true)
  }
  function onDrop(e: DragEvent) {
    e.preventDefault()
    setDragging(false)
    if (e.dataTransfer.files.length) uploadFiles([...e.dataTransfer.files])
  }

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
          sources: [...(m.sources ?? []), ...(event.sources ?? [])],
        }))
        refreshSidebar() // tasks and notes appear as soon as a tool changes them
        break
      case 'confirm':
        // The run paused: these tool calls wait for the user's decision
        updateReply((m) => ({
          ...m,
          confirm: { actions: event.actions, status: 'pending' },
          steps: m.steps?.map((s) =>
            s.running ? { ...s, running: false, result: 'Waiting for your confirmation' } : s,
          ),
        }))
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
    setMessages((all) => [
      // A new message cancels an unanswered confirmation (the backend does the same)
      ...all.map((m) =>
        m.confirm?.status === 'pending'
          ? { ...m, confirm: { ...m.confirm, status: 'superseded' as const } }
          : m,
      ),
      { role: 'user', text: message },
      { role: 'assistant', text: '', steps: [], streaming: true },
    ])
    await runStream((signal) => api.chatStream(message, id, handleEvent, signal))
  }

  /** Approve or cancel the paused actions; the rest of the run streams into the same reply. */
  async function decide(approve: boolean) {
    if (!threadId || busy) return
    updateReply((m) => ({
      ...m,
      text: '',
      streaming: true,
      confirm: m.confirm && { ...m.confirm, status: approve ? 'approved' : 'cancelled' },
    }))
    await runStream((signal) => api.chatResume(threadId, approve, handleEvent, signal))
  }

  /** Shared by send() and decide(): busy state, Stop button and error handling. */
  async function runStream(start: (signal: AbortSignal) => Promise<void>) {
    setBusy(true)
    const controller = new AbortController()
    abortRef.current = controller
    try {
      await start(controller.signal)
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
      <main
        className={`chat${dragging ? ' dragging' : ''}`}
        onDragOver={onDragOver}
        onDragLeave={(e) => {
          // Ignore leave events fired when moving between child elements
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false)
        }}
        onDrop={onDrop}
      >
        {dragging && <div className="drop-hint">Drop PDF, TXT or MD files to upload</div>}
        <header className="chat-header">
          <h1>Daily Life Assistant</h1>
          <button className="ghost" onClick={newChat} disabled={busy}>
            New chat
          </button>
        </header>

        <div className="messages">
          {messages.length === 0 && (
            <div className="empty">
              <p>
                Ask me to manage tasks, remember things, check the weather, or answer questions
                about your documents.
              </p>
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
              {m.confirm && (
                <ConfirmCard
                  actions={m.confirm.actions}
                  status={m.confirm.status}
                  disabled={busy}
                  onDecide={decide}
                />
              )}
              {m.role !== 'assistant' ? (
                <div className="bubble">{m.text}</div>
              ) : m.confirm && !m.text && !m.streaming ? null : m.streaming && !m.text ? (
                <div className="bubble thinking">
                  {m.steps?.some((s) => s.running) ? 'Working…' : 'Thinking…'}
                </div>
              ) : (
                <div className={`bubble markdown${m.streaming ? ' streaming' : ''}`}>
                  <Markdown remarkPlugins={[remarkGfm]}>
                    {normalizeCitations(m.text) || '(no reply)'}
                  </Markdown>
                </div>
              )}
              {!m.streaming && m.sources && <Sources sources={m.sources} reply={m.text} />}
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        {voice.error && (
          <p className="voice-error" role="alert">
            {voice.error}{' '}
            <button className="icon" onClick={voice.clearError} aria-label="Dismiss">
              ×
            </button>
          </p>
        )}
        <form className="composer" onSubmit={onSubmit}>
          <textarea
            ref={inputRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder={
              voice.state === 'recording'
                ? 'Listening… click ■ when you are done'
                : 'Message your assistant…  (Enter to send, Shift+Enter for a new line)'
            }
            rows={2}
            autoFocus
          />
          {voice.supported && (
            <button
              type="button"
              className={`mic ${voice.state}`}
              onClick={voice.state === 'recording' ? voice.stop : voice.start}
              disabled={voice.state === 'transcribing'}
              aria-label={voice.state === 'recording' ? 'Stop recording' : 'Voice input'}
              title={voice.state === 'recording' ? 'Stop recording' : 'Voice input'}
            >
              {voice.state === 'recording' ? (
                <>
                  ■ <span className="mic-time">{formatSeconds(voice.seconds)}</span>
                </>
              ) : voice.state === 'transcribing' ? (
                <span className="mic-spinner" aria-hidden="true" />
              ) : (
                <MicIcon />
              )}
            </button>
          )}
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
        <DocumentsPanel
          documents={docs}
          uploading={uploading}
          error={uploadError}
          onUpload={uploadFiles}
          onDelete={deleteDocument}
        />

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
