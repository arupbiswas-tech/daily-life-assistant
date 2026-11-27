import { useRef } from 'react'
import type { DocumentInfo } from '../api'

interface Props {
  documents: DocumentInfo[]
  uploading: string | null
  error: string | null
  onUpload: (files: File[]) => void
  onDelete: (doc: DocumentInfo) => void
}

const ACCEPT = '.pdf,.txt,.md'

export function DocumentsPanel({ documents, uploading, error, onUpload, onDelete }: Props) {
  const inputRef = useRef<HTMLInputElement>(null)

  return (
    <section>
      <div className="section-head">
        <h2>Documents</h2>
        <button
          className="ghost small"
          onClick={() => inputRef.current?.click()}
          disabled={uploading !== null}
        >
          + Upload
        </button>
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT}
          multiple
          hidden
          onChange={(e) => {
            onUpload([...(e.target.files ?? [])])
            e.target.value = '' // allow uploading the same file again
          }}
        />
      </div>

      {uploading && <p className="muted uploading">Indexing {uploading}…</p>}
      {error && <p className="upload-error">{error}</p>}
      {documents.length === 0 && !uploading && (
        <p className="muted">
          Upload PDFs, bills or manuals (or drop them on the chat), then ask about them.
        </p>
      )}

      <ul className="documents">
        {documents.map((d) => (
          <li key={d.id}>
            <span className="doc-name" title={d.filename}>
              📄 {d.filename}
            </span>
            <span className="due">
              {d.pages} {d.pages === 1 ? 'page' : 'pages'}
            </span>
            <button
              className="icon"
              onClick={() => onDelete(d)}
              aria-label={`Delete ${d.filename}`}
              title="Delete"
            >
              ×
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}
