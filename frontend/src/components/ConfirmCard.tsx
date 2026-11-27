import type { ConfirmAction } from '../api'

export type ConfirmStatus = 'pending' | 'approved' | 'cancelled' | 'superseded'

interface Props {
  actions: ConfirmAction[]
  status: ConfirmStatus
  disabled: boolean
  onDecide: (approve: boolean) => void
}

const STATUS_TEXT: Record<Exclude<ConfirmStatus, 'pending'>, string> = {
  approved: '✓ Approved',
  cancelled: 'Cancelled: nothing was deleted',
  superseded: 'Not confirmed: you sent a new message, so nothing was deleted',
}

/** Asks the user to approve actions the agent paused on (deletes), before they run. */
export function ConfirmCard({ actions, status, disabled, onDecide }: Props) {
  return (
    <div className={`confirm-card ${status}`} role="group" aria-label="Confirm action">
      <p className="confirm-title">
        {status === 'pending' ? 'The assistant wants to:' : 'The assistant asked to:'}
      </p>
      <ul>
        {actions.map((a, i) => (
          <li key={i}>{a.description}</li>
        ))}
      </ul>
      {status === 'pending' ? (
        <div className="confirm-buttons">
          <button className="danger" onClick={() => onDecide(true)} disabled={disabled}>
            {actions.length > 1 ? `Delete all ${actions.length}` : 'Delete'}
          </button>
          <button className="ghost" onClick={() => onDecide(false)} disabled={disabled}>
            Cancel
          </button>
        </div>
      ) : (
        <p className="confirm-status">{STATUS_TEXT[status]}</p>
      )}
    </div>
  )
}
