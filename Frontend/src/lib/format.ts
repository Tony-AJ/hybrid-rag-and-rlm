// Plain-language formatting shared by every page.

import type { WorkspaceRole } from './api'

export function ago(iso?: string | null): string {
  if (!iso) return ''
  const then = new Date(iso).getTime()
  const s = Math.round((Date.now() - then) / 1000)
  if (s < 45) return 'just now'
  const m = Math.round(s / 60)
  if (m < 60) return `${m} min ago`
  const h = Math.round(m / 60)
  if (h < 24) return `${h} h ago`
  const d = Math.round(h / 24)
  if (d < 7) return d === 1 ? 'yesterday' : `${d} days ago`
  return new Date(iso).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' })
}

export function bytes(n?: number | null): string {
  if (n == null) return ''
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`
  return `${(n / 1024 / 1024).toFixed(1)} MB`
}

export function count(n: number | undefined, one: string, many = one + 's'): string {
  const v = n ?? 0
  return `${v.toLocaleString()} ${v === 1 ? one : many}`
}

export function ms(n?: number | null): string {
  if (n == null) return ''
  return n < 1000 ? `${Math.round(n)} ms` : `${(n / 1000).toFixed(1)} s`
}

/** What each answer status means to the reader. */
export const STATUS_COPY: Record<string, { label: string; tone: 'fact' | 'uncertain' | 'blocked' | 'neutral'; explain: string }> = {
  answered: { label: 'Answered', tone: 'fact', explain: 'Every marked sentence is stated by a cited passage.' },
  corrected: {
    label: 'Corrected',
    tone: 'uncertain',
    explain: 'The first draft said something the sources do not. It was replaced with what they do say.',
  },
  abstained: {
    label: 'Not answered',
    tone: 'blocked',
    explain: 'The documents do not state an answer, so none was given.',
  },
  ambiguous: {
    label: 'Needs a clearer question',
    tone: 'uncertain',
    explain: 'The question fits more than one thing in the documents.',
  },
  conflict: {
    label: 'Sources disagree',
    tone: 'blocked',
    explain: 'Documents give different answers. Both are shown with their sources.',
  },
  error: { label: 'Failed', tone: 'blocked', explain: 'The answer could not be produced.' },
}

export const DOC_STATUS_COPY: Record<string, string> = {
  pending: 'Waiting',
  processing: 'Reading',
  completed: 'Ready',
  failed: 'Failed',
  deleting: 'Removing',
}

/** Progress events from a streamed answer, in words. */
export function progressLabel(p: { event?: string; stage?: string; query?: string; retrieved?: number; step?: number; check?: string }): string {
  switch (p.event) {
    case 'request':
      return 'Question received'
    case 'search':
      return p.query ? `Searched for “${p.query}”${p.retrieved != null ? `, ${count(p.retrieved, 'passage')} found` : ''}` : 'Searched the documents'
    case 'search_blocked':
      return 'Skipped a repeated search'
    case 'fetch_failed':
      return 'A linked passage could not be fetched'
    case 'generation':
      return p.stage === 'grounding' ? 'Wrote the answer from the passages' : 'Read what was found and decided the next step'
    case 'loop_done':
      return 'Finished gathering evidence'
    case 'evidence':
      return 'Collected the evidence'
    case 'checks':
      return 'Checked every sentence against its source'
    case 'citations':
      return 'Attached sources to each sentence'
    case 'abstained':
      return 'Nothing in scope to answer from'
    case 'done':
      return 'Done'
    case 'failed':
      return 'The model call failed'
    default:
      return p.event ? humanise(p.event) : 'Working'
  }
}

/** reason codes (`not_stated`, `step_budget_exhausted`) as a sentence */
export function humanise(code?: string | null): string {
  if (!code) return ''
  const text = code.replace(/_/g, ' ').trim()
  return text.charAt(0).toUpperCase() + text.slice(1)
}

const REASONS: Record<string, string> = {
  not_stated: 'The documents do not state this.',
  model_abstained: 'The model found no answer in the passages it read.',
  empty_scope: 'The chosen documents have nothing to search yet.',
  nothing_supported_remains: 'No sentence of the draft was backed by a source.',
  different_documents_same_attribute: 'Two documents give different values for the same thing.',
  relation_not_stated_by_documents: 'A stated link between two things is not in the documents.',
  model_stopped: 'The model had what it needed.',
  completed: 'The model had what it needed.',
  repeated_search: 'A search repeated an earlier one.',
  step_budget_exhausted: 'The search ran out of steps before finding enough.',
  retrieval_budget_exhausted: 'The search ran out of lookups before finding enough.',
}
export function reasonText(code?: string | null): string {
  if (!code) return ''
  return REASONS[code] || humanise(code) + '.'
}

/** Server messages are terse ("invalid or revoked API key"): start them with a capital, end with a stop. */
export function sentence(text: string): string {
  const t = text.trim()
  if (!t) return t
  return t.charAt(0).toUpperCase() + t.slice(1) + (/[.!?…]$/.test(t) ? '' : '.')
}

/** Workspace roles in words: what each one can do. */
export const ROLE_COPY: Record<WorkspaceRole, { label: string; explain: string }> = {
  viewer: { label: 'Viewer', explain: 'Reads documents and asks questions.' },
  editor: { label: 'Editor', explain: 'Also uploads and removes documents, and changes settings.' },
  owner: { label: 'Owner', explain: 'Also deletes knowledge bases and manages people.' },
}

/** Audit actions in words, by outcome. */
const AUDIT_COPY: Record<string, [string, string?]> = {
  'auth.login': ['Signed in', 'Sign-in refused'],
  'auth.register': ['Created an account', 'Sign-up refused'],
  'auth.logout': ['Signed out'],
  'auth.password': ['Changed their password', 'Password change refused'],
  'user.create': ['Created an account'],
  'user.update': ['Changed an account'],
  'user.erase': ['Erased an account'],
  'key.create': ['Created an access key'],
  'key.revoke': ['Revoked an access key'],
  'workspace.create': ['Created a workspace'],
  'workspace.rename': ['Renamed a workspace'],
  'workspace.delete': ['Deleted a workspace'],
  'workspace.member.set': ['Set a member role'],
  'workspace.member.remove': ['Removed a member'],
  'kb.create': ['Created a knowledge base'],
  'kb.update': ['Changed a knowledge base'],
  'kb.delete': ['Deleted a knowledge base'],
  'document.upload': ['Uploaded a document'],
  'document.delete': ['Removed a document'],
  'feedback.review': ['Reviewed a report'],
  'retention.purge': ['Purged old data'],
  'access.denied': ['Refused', 'Refused'],
}
export function auditText(action: string, outcome: string): string {
  const copy = AUDIT_COPY[action]
  if (!copy) return humanise(action.replace(/\./g, ' '))
  if (outcome === 'locked') return 'Sign-in refused: account locked'
  return outcome === 'ok' ? copy[0] : copy[1] || `${copy[0]} (refused)`
}
