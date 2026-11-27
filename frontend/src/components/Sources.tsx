import type { Source } from '../api'

interface Props {
  sources: Source[]
  reply: string
}

/**
 * Models don't always copy a citation byte for byte: they may use non-breaking hyphens
 * (U+2011), narrow spaces or different case. Compare a simplified form instead.
 */
const loose = (text: string) =>
  text
    .normalize('NFKC')
    .replace(/[‐-―−]/g, '-')
    .replace(/\s+/g, ' ')
    .toLowerCase()

/** Document passages the reply cites, e.g. "[warranty.pdf, p. 2]", expandable to the text. */
export function Sources({ sources, reply }: Props) {
  const unique = [...new Map(sources.map((s) => [s.cite_as, s])).values()]
  const replyText = loose(reply)
  const cited = unique.filter((s) => replyText.includes(loose(s.cite_as)))
  if (cited.length === 0) return null

  return (
    <div className="sources">
      <span className="sources-label">Sources</span>
      {cited.map((s) => (
        <details key={s.cite_as} className="source">
          <summary>📄 {s.cite_as}</summary>
          <blockquote>{s.text}</blockquote>
        </details>
      ))}
    </div>
  )
}
