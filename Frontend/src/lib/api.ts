// Client for the /v1 product API (docs/API.md). One place for the base URL, the API key,
// error decoding and the Server-Sent Events reader used by streamed answers.

export const API_BASE: string = (import.meta.env.VITE_API_URL as string | undefined) || '/api'
const KEY_STORE = 'gloss.apiKey'

export function getKey(): string {
  return localStorage.getItem(KEY_STORE) || ''
}
export function setKey(key: string) {
  if (key) localStorage.setItem(KEY_STORE, key)
  else localStorage.removeItem(KEY_STORE)
}

export class ApiError extends Error {
  status: number
  code: string
  requestId?: string
  details?: unknown
  retryAfter?: number
  constructor(status: number, code: string, message: string, requestId?: string, details?: unknown, retryAfter?: number) {
    super(message)
    this.status = status
    this.code = code
    this.requestId = requestId
    this.details = details
    this.retryAfter = retryAfter
  }
}

function headers(extra?: Record<string, string>): Record<string, string> {
  const h: Record<string, string> = { ...extra }
  const key = getKey()
  if (key) h['Authorization'] = `Bearer ${key}`
  return h
}

async function decode(res: Response): Promise<never> {
  let body: any = null
  try {
    body = await res.json()
  } catch {
    /* not JSON */
  }
  const err = body?.error
  // a proxy (Vite in development, nginx in Docker) answers 500/502/503/504 without the API's
  // JSON error body when the backend itself is down
  if (!err && [500, 502, 503, 504].includes(res.status) && !body) throw new ApiError(0, 'unreachable', 'The backend is not reachable through the proxy.')
  if (res.status === 401) window.dispatchEvent(new Event('gloss:locked'))
  const retry = Number(res.headers.get('Retry-After')) || undefined
  let message: string = err?.message || res.statusText || 'Request failed'
  if (res.status === 422 && Array.isArray(err?.details)) {
    message = err.details.map((d: any) => `${(d.loc || []).slice(1).join('.')}: ${d.msg}`).join('; ')
  }
  throw new ApiError(res.status, err?.code || 'error', message, err?.request_id, err?.details, retry)
}

export async function request<T>(method: string, path: string, body?: unknown, query?: Record<string, unknown>): Promise<T> {
  const url = new URL(API_BASE + path, window.location.origin)
  if (query) for (const [k, v] of Object.entries(query)) if (v !== undefined && v !== null && v !== '') url.searchParams.set(k, String(v))
  let res: Response
  try {
    res = await fetch(url.toString().replace(window.location.origin, ''), {
      method,
      headers: headers(body !== undefined ? { 'Content-Type': 'application/json' } : undefined),
      body: body !== undefined ? JSON.stringify(body) : undefined,
    })
  } catch {
    throw new ApiError(0, 'unreachable', 'The server is not reachable. Check that the backend is running.')
  }
  if (!res.ok) return decode(res)
  return res.json() as Promise<T>
}

export const get = <T>(path: string, query?: Record<string, unknown>) => request<T>('GET', path, undefined, query)
export const post = <T>(path: string, body?: unknown) => request<T>('POST', path, body ?? {})
export const patch = <T>(path: string, body: unknown) => request<T>('PATCH', path, body)
export const put = <T>(path: string, body: unknown) => request<T>('PUT', path, body)
export const del = <T>(path: string) => request<T>('DELETE', path)

export interface Readiness {
  status: 'ready' | 'not_ready'
  env: string
  checks: Record<string, { ok: boolean; detail?: string; [k: string]: unknown }>
}
/** GET /ready answers 503 with the same body when a check fails, so read the body either way. */
export async function readiness(): Promise<Readiness> {
  let res: Response
  try {
    res = await fetch(`${API_BASE}/ready`)
  } catch {
    throw new ApiError(0, 'unreachable', 'The server is not reachable.')
  }
  try {
    return (await res.json()) as Readiness
  } catch {
    throw new ApiError(res.status, 'error', `Readiness check answered ${res.status}`)
  }
}

/** Multipart upload with progress (fetch has no upload progress, so XHR). */
export function upload(file: File, kbId: string, onProgress: (fraction: number) => void): Promise<UploadResult> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${API_BASE}/v1/documents`)
    const key = getKey()
    if (key) xhr.setRequestHeader('Authorization', `Bearer ${key}`)
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total)
    xhr.onerror = () => reject(new ApiError(0, 'unreachable', 'Upload failed: the server is not reachable.'))
    xhr.onload = () => {
      let body: any = null
      try {
        body = JSON.parse(xhr.responseText)
      } catch {
        /* not JSON */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body)
      else reject(new ApiError(xhr.status, body?.error?.code || 'error', body?.error?.message || 'Upload failed', body?.error?.request_id))
    }
    const form = new FormData()
    form.append('file', file)
    form.append('kb_id', kbId)
    xhr.send(form)
  })
}

/** POST a streamed question; calls onEvent for each SSE event until the stream ends. */
export async function stream(path: string, body: unknown, onEvent: (event: string, data: any) => void, signal?: AbortSignal) {
  let res: Response
  try {
    res = await fetch(API_BASE + path, {
      method: 'POST',
      headers: headers({ 'Content-Type': 'application/json', Accept: 'text/event-stream' }),
      body: JSON.stringify(body),
      signal,
    })
  } catch (e) {
    if ((e as Error).name === 'AbortError') throw e
    throw new ApiError(0, 'unreachable', 'The server is not reachable. Check that the backend is running.')
  }
  if (!res.ok) return decode(res)
  const reader = res.body!.getReader()
  const text = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += text.decode(value, { stream: true })
    let cut: number
    while ((cut = buffer.indexOf('\n\n')) >= 0) {
      const block = buffer.slice(0, cut)
      buffer = buffer.slice(cut + 2)
      let event = 'message'
      const data: string[] = []
      for (const line of block.split('\n')) {
        if (line.startsWith('event: ')) event = line.slice(7)
        else if (line.startsWith('data: ')) data.push(line.slice(6))
      }
      if (data.length) onEvent(event, JSON.parse(data.join('\n')))
    }
  }
}

// ------------------------------------------------------------------ types (docs/API.md)

export type AnswerStatus = 'answered' | 'abstained' | 'corrected' | 'ambiguous' | 'conflict'

export type WorkspaceRole = 'viewer' | 'editor' | 'owner'

export interface User {
  id: string
  email: string | null
  name: string
  role: 'admin' | 'user'
  created_at: string
  last_login_at?: string | null
  disabled_at?: string | null
  password?: string | null
}

export interface Workspace {
  id: string
  name: string
  personal_of: string | null
  role: WorkspaceRole
  members?: number
  knowledge_bases?: number
  created_at: string
  updated_at: string
}

export interface Member {
  user_id: string
  name: string
  email: string | null
  role: WorkspaceRole
  created_at: string
  disabled_at?: string | null
}

export interface WorkspaceDetail extends Workspace {
  member_list: Member[]
}

export interface SignedIn {
  token: string
  expires_at: string
  user: User
}

export interface AuthOptions {
  auth_enabled: boolean
  signup: boolean
  password_min: number
  password_max: number
}

export interface AuditEvent {
  id: string
  at: string
  actor_id: string | null
  actor_kind: string | null
  action: string
  outcome: 'ok' | 'denied' | 'locked'
  target_type: string | null
  target_id: string | null
  workspace_id: string | null
  ip: string | null
  request_id: string | null
  details: Record<string, unknown>
}

/** GET /v1/auth/options: open, so the sign-in page can ask before anyone signs in. */
export async function authOptions(): Promise<AuthOptions | null> {
  try {
    const res = await fetch(`${API_BASE}/v1/auth/options`)
    return res.ok ? ((await res.json()) as AuthOptions) : null
  } catch {
    return null
  }
}

/** Sign-in and sign-up take no credential; a 401 here is a wrong password, not a lost session. */
export async function signInRequest(path: '/v1/auth/login' | '/v1/auth/register', body: unknown): Promise<SignedIn> {
  let res: Response
  try {
    res = await fetch(API_BASE + path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  } catch {
    throw new ApiError(0, 'unreachable', 'The server is not reachable. Check that the backend is running.')
  }
  if (res.ok) return (await res.json()) as SignedIn
  let data: any = null
  try {
    data = await res.json()
  } catch {
    /* not JSON */
  }
  const err = data?.error
  const retry = Number(res.headers.get('Retry-After')) || undefined
  throw new ApiError(res.status, err?.code || 'error', err?.message || res.statusText || 'Request failed', err?.request_id, err?.details, retry)
}

export interface Me {
  id: string
  name: string
  role: 'admin' | 'user'
  kind: 'anonymous' | 'bootstrap' | 'api_key' | 'session'
  user: User | null
  workspaces: Workspace[]
  default_workspace: string
  server: {
    env: string
    auth_enabled: boolean
    signup: boolean
    debug_routes: boolean
    research_routes: boolean
    verifier_enabled: boolean
    llm_provider: string
    max_upload_mb: number
  }
}

export interface KBSettings {
  top_k?: number
  min_confidence?: number
  verified_only?: boolean
  max_steps?: number
  max_retrievals?: number
  verify?: boolean
  relation_verify?: boolean
}

export interface KnowledgeBase {
  id: string
  workspace_id: string
  name: string
  description: string
  embedding_model: string
  settings: KBSettings
  created_at: string
  updated_at?: string
  stats?: { documents: number; chunks: number; entities: number; relations: number; vectors?: number }
}

export type DocStatus = 'pending' | 'processing' | 'completed' | 'failed' | 'deleting'
export interface DocumentRow {
  id: string
  kb_id: string
  filename: string
  media_type: string
  size_bytes: number
  status: DocStatus
  title?: string | null
  page_count?: number | null
  chunk_count: number
  entity_count?: number
  relation_count?: number
  error?: string | null
  created_at: string
  updated_at: string
  stale?: string[]
}
export interface UploadResult {
  document: DocumentRow
  duplicate: boolean
}

export interface Citation {
  id: number
  chunk_id: string
  document_id?: string | null
  filename?: string | null
  title?: string | null
  page?: number | null
  section?: string | null
  quote: string
}
export interface Sentence {
  text: string
  citations: number[]
  why?: string
}
export interface Answer {
  answer_id: string
  question: string
  kb_id: string
  answer: string
  status: AnswerStatus
  abstained: boolean
  reason: string | null
  facts: Sentence[]
  uncertain: Sentence[]
  citations: Citation[]
  documents: { document_id?: string; filename?: string; title?: string; citations: number[] }[]
  multi_document: boolean
  checks: Record<string, any>
  loop: { stop_reason: string; steps: number; draft: string | null }
  usage: { generation_calls?: number; input_tokens?: number; output_tokens?: number; retrieval_calls?: number }
  model: { provider?: string; model?: string }
  warnings: string[]
  latency_ms: number
  conversation_id?: string
  message_id?: string
  effective_question?: string
  context_from?: string | null
}

export interface Conversation {
  id: string
  kb_id: string
  title: string
  owner?: string | null
  message_count: number
  created_at: string
  updated_at: string
}
export interface Message {
  id: string
  conversation_id: string
  kb_id: string
  question: string
  effective_question: string
  context_from?: string | null
  answer: string
  status: AnswerStatus
  reason: string | null
  response: Partial<Answer>
  trace_id?: string | null
  created_at: string
  conversation_title?: string
  feedback?: Feedback[]
}
export interface Feedback {
  id: string
  message_id: string
  kind: 'rating' | 'unsupported'
  rating?: 'up' | 'down' | null
  comment: string
  claim?: string | null
  status: 'recorded' | 'open' | 'reviewed' | 'dismissed'
  created_at: string
  question?: string
  answer?: string
  trace_id?: string
  citations?: Citation[]
  uncertain?: Sentence[]
  review_note?: string | null
}
/** Paged lists name their items (`documents`, `conversations`, …); K is that key. */
export type Page<K extends string, T> = { total: number; limit: number; offset: number } & { [key in K]: T[] }

export interface Entity {
  id: string
  name: string
  type: string
  normalized: string
  mentions: number
}
export interface Relation {
  id: string
  relation: string
  subject_id: string
  subject: string
  object_id: string
  object: string
  chunk_id: string
  document_id: string
  confidence: number
  verification: string
  evidence?: string
}
export interface Evidence {
  node_id: string
  text: string
  origin: string
  rank?: number
  score?: number
  hop?: number
  source?: { document_id?: string; filename?: string; title?: string; page?: number; section?: string; chunk_id?: string }
  [extra: string]: unknown
}
export interface TraceRow {
  id: string
  kb_id: string
  question: string
  status: string
  reason?: string | null
  error?: string | null
  provider?: string
  model?: string
  input_tokens: number
  output_tokens: number
  latency_ms: number
  created_at: string
}
export interface ApiKey {
  id: string
  name: string
  role: 'admin' | 'user'
  user_id?: string | null
  prefix: string
  created_at: string
  last_used_at?: string | null
  revoked_at?: string | null
  key?: string
}
export interface Chunk {
  id: string
  ordinal: number
  text: string
  page?: number | null
  section?: string | null
  relations?: { subject: string; relation: string; object: string; verification: string }[]
}
