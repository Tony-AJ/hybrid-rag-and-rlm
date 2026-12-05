// Shared Gloss components: status stamp, empty / error / loading states, drawer, dialog, toasts.

import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from 'react'
import clsx from 'clsx'
import { X } from 'lucide-react'
import { ApiError } from '../lib/api'
import { sentence, STATUS_COPY } from '../lib/format'

// ------------------------------------------------------------------ status stamp

const TONES = {
  fact: 'border-viridian/50 text-viridian-deep bg-viridian-wash',
  uncertain: 'border-ochre/50 text-ochre bg-ochre-wash',
  blocked: 'border-madder/40 text-madder bg-madder-wash',
  neutral: 'border-rule text-graphite bg-sheet',
} as const

/** A small ruled stamp, like a proofreader's box in the margin. */
export function Stamp({ status, label, tone, title }: { status?: string; label?: string; tone?: keyof typeof TONES; title?: string }) {
  const copy = status ? STATUS_COPY[status] : undefined
  const t = tone || copy?.tone || 'neutral'
  return (
    <span
      title={title || copy?.explain}
      className={clsx('inline-flex items-center whitespace-nowrap rounded-[3px] border px-1.5 py-px text-xs font-medium', TONES[t])}
    >
      {label || copy?.label || status}
    </span>
  )
}

export function Dot({ tone }: { tone: keyof typeof TONES | 'busy' }) {
  return (
    <span
      aria-hidden
      className={clsx(
        'inline-block h-2 w-2 shrink-0 rounded-full',
        tone === 'fact' && 'bg-viridian',
        tone === 'uncertain' && 'bg-ochre',
        tone === 'blocked' && 'bg-madder',
        tone === 'neutral' && 'bg-rule',
        tone === 'busy' && 'animate-pulse bg-ochre',
      )}
    />
  )
}

// ------------------------------------------------------------------ page scaffolding

export function PageHead({ title, lead, actions }: { title: ReactNode; lead?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="mb-8 flex flex-wrap items-end justify-between gap-4">
      <div className="min-w-0">
        <h1 className="font-read text-3xl font-semibold tracking-tight text-ink">{title}</h1>
        {lead && <p className="mt-2 max-w-measure text-graphite">{lead}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </header>
  )
}

export function Empty({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed border-rule px-6 py-12 text-center">
      <p className="font-read text-lg text-ink">{title}</p>
      {children && <div className="mx-auto mt-2 max-w-md text-sm text-graphite">{children}</div>}
      {action && <div className="mt-5 flex justify-center">{action}</div>}
    </div>
  )
}

export function Loading({ label = 'Loading' }: { label?: string }) {
  return (
    <div role="status" className="flex items-center gap-3 py-10 text-sm text-graphite">
      <span className="relative block h-px w-16 overflow-hidden bg-rule">
        <span className="absolute inset-y-0 left-0 w-1/3 animate-[slide_1.1s_ease-in-out_infinite] bg-ink" />
      </span>
      {label}
    </div>
  )
}

/** An error in the interface's voice: what happened, and what to do. */
export function Problem({ error, onRetry, compact }: { error: unknown; onRetry?: () => void; compact?: boolean }) {
  const e = error as ApiError
  let hint = ''
  if (e?.status === 0) hint = 'Start the backend (uvicorn app.main:app) and try again.'
  else if (e?.status === 429) hint = e.retryAfter ? `Try again in ${e.retryAfter} s.` : 'Try again in a minute.'
  else if (e?.status === 401) hint = 'Check the key, or ask an admin for a new one.'
  else if (e?.status === 403) hint = 'You do not have access to this. Ask the workspace owner or an admin.'
  else if (e?.status === 404) hint = 'It may have been removed.'
  else if (e?.status && e.status >= 500) hint = 'The server could not finish this. Try again, or check the server log.'
  return (
    <div role="alert" className={clsx('rounded-md border-l-2 border-madder bg-madder-wash/60 text-sm', compact ? 'px-3 py-2' : 'px-4 py-3')}>
      <p className="font-medium text-madder">{sentence(e?.message || String(error))}</p>
      {(hint || e?.requestId) && (
        <p className="mt-1 text-graphite">
          {hint}
          {e?.requestId && <span className="ml-1 text-xs">Reference {e.requestId}.</span>}
        </p>
      )}
      {onRetry && (
        <button className="g-btn-quiet -ml-3 mt-1" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  )
}

// ------------------------------------------------------------------ drawer and dialog

function useEscape(open: boolean, onClose: () => void) {
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])
}

export function Drawer({
  open,
  onClose,
  title,
  children,
  wide,
}: {
  open: boolean
  onClose: () => void
  title: ReactNode
  children: ReactNode
  wide?: boolean
}) {
  useEscape(open, onClose)
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (open) ref.current?.focus()
  }, [open])
  if (!open) return null
  return (
    <div className="fixed inset-0 z-40 flex justify-end">
      <div className="absolute inset-0 bg-ink/20" onClick={onClose} aria-hidden />
      <aside
        ref={ref}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-label={typeof title === 'string' ? title : undefined}
        className={clsx(
          'relative flex h-full w-full flex-col border-l border-rule bg-sheet shadow-lift outline-none animate-[drawer_180ms_ease-out]',
          wide ? 'sm:max-w-2xl' : 'sm:max-w-lg',
        )}
      >
        <div className="flex items-start justify-between gap-4 border-b border-rule px-6 py-4">
          <div className="min-w-0 font-read text-lg font-semibold">{title}</div>
          <button className="g-btn-quiet -mr-2 p-2" onClick={onClose} aria-label="Close">
            <X size={18} />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto px-6 py-5">{children}</div>
      </aside>
    </div>
  )
}

export function Dialog({
  open,
  onClose,
  title,
  children,
  footer,
}: {
  open: boolean
  onClose: () => void
  title: string
  children: ReactNode
  footer: ReactNode
}) {
  useEscape(open, onClose)
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (open) (ref.current?.querySelector('input,textarea,select,button:not([aria-label="Close"])') as HTMLElement | null)?.focus()
  }, [open])
  if (!open) return null
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div className="absolute inset-0 bg-ink/25" onClick={onClose} aria-hidden />
      <div ref={ref} role="dialog" aria-modal="true" aria-label={title} className="relative w-full max-w-md rounded-lg border border-rule bg-sheet shadow-lift">
        <div className="px-6 pb-2 pt-5">
          <h2 className="font-read text-xl font-semibold">{title}</h2>
        </div>
        <div className="px-6 pb-5 text-sm text-graphite">{children}</div>
        <div className="flex justify-end gap-2 border-t border-rule px-6 py-3">{footer}</div>
      </div>
    </div>
  )
}

/** Ask before a destructive action. The button names the action; nothing happens on Cancel. */
export function Confirm({
  open,
  onClose,
  title,
  children,
  action,
  onConfirm,
  busy,
  error,
}: {
  open: boolean
  onClose: () => void
  title: string
  children: ReactNode
  action: string
  onConfirm: () => void
  busy?: boolean
  error?: unknown
}) {
  return (
    <Dialog
      open={open}
      onClose={onClose}
      title={title}
      footer={
        <>
          <button className="g-btn-quiet" onClick={onClose}>
            Cancel
          </button>
          <button className="g-btn-danger" onClick={onConfirm} disabled={busy}>
            {busy ? 'Working…' : action}
          </button>
        </>
      }
    >
      {children}
      {error ? (
        <div className="mt-3">
          <Problem error={error} compact />
        </div>
      ) : null}
    </Dialog>
  )
}

// ------------------------------------------------------------------ toasts

interface Toast {
  id: number
  text: string
  tone: 'ok' | 'error'
}
const ToastCtx = createContext<(text: string, tone?: 'ok' | 'error') => void>(() => {})

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([])
  const push = useCallback((text: string, tone: 'ok' | 'error' = 'ok') => {
    const id = Date.now() + Math.random()
    setToasts((t) => [...t.slice(-2), { id, text, tone }])
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), tone === 'error' ? 6000 : 3200)
  }, [])
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div aria-live="polite" className="pointer-events-none fixed bottom-5 left-1/2 z-[60] flex -translate-x-1/2 flex-col items-center gap-2">
        {toasts.map((t) => (
          <div
            key={t.id}
            className={clsx(
              'pointer-events-auto rounded-md px-4 py-2 text-sm shadow-lift animate-[rise_160ms_ease-out]',
              t.tone === 'ok' ? 'bg-ink text-sheet' : 'bg-madder text-sheet',
            )}
          >
            {t.text}
          </div>
        ))}
      </div>
    </ToastCtx.Provider>
  )
}

export const useToast = () => useContext(ToastCtx)

// ------------------------------------------------------------------ fields

export function Field({ label, hint, children, htmlFor }: { label: string; hint?: ReactNode; children: ReactNode; htmlFor?: string }) {
  return (
    <div>
      <label className="g-label" htmlFor={htmlFor}>
        {label}
      </label>
      {children}
      {hint && <p className="g-hint mt-1">{hint}</p>}
    </div>
  )
}

export function Toggle({ checked, onChange, label, hint, id }: { checked: boolean; onChange: (v: boolean) => void; label: string; hint?: string; id: string }) {
  return (
    <label htmlFor={id} className="flex cursor-pointer items-start gap-3">
      <span className="relative mt-0.5 inline-flex">
        <input id={id} type="checkbox" className="peer sr-only" checked={checked} onChange={(e) => onChange(e.target.checked)} />
        <span className="h-5 w-9 rounded-full bg-rule transition-colors peer-checked:bg-viridian peer-focus-visible:ring-2 peer-focus-visible:ring-viridian/40" />
        <span className="absolute left-0.5 top-0.5 h-4 w-4 rounded-full bg-sheet shadow transition-transform peer-checked:translate-x-4" />
      </span>
      <span>
        <span className="block text-sm font-medium text-ink">{label}</span>
        {hint && <span className="g-hint block">{hint}</span>}
      </span>
    </label>
  )
}

export function Tabs<T extends string>({ value, onChange, items }: { value: T; onChange: (v: T) => void; items: { id: T; label: string; count?: number }[] }) {
  return (
    <div role="tablist" className="mb-6 flex gap-5 border-b border-rule">
      {items.map((it) => (
        <button
          key={it.id}
          role="tab"
          aria-selected={value === it.id}
          onClick={() => onChange(it.id)}
          className={clsx(
            '-mb-px border-b-2 pb-2.5 text-sm font-medium transition-colors',
            value === it.id ? 'border-ink text-ink' : 'border-transparent text-graphite hover:text-ink',
          )}
        >
          {it.label}
          {it.count != null && <span className="ml-1.5 text-graphite">{it.count}</span>}
        </button>
      ))}
    </div>
  )
}
