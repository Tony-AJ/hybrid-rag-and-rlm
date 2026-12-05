// react-query hooks over the /v1 API. Keys are arrays rooted at the resource name,
// so one invalidate (['kbs']) refreshes every view of it.

import { useQuery } from '@tanstack/react-query'
import { get, type Conversation, type DocumentRow, type KnowledgeBase, type Page } from './api'

export const keys = {
  kbs: ['kbs'] as const,
  kb: (id: string) => ['kbs', id] as const,
  docs: (kbId: string) => ['docs', kbId] as const,
  conversations: (kbId?: string) => ['conversations', kbId ?? 'all'] as const,
  conversation: (id: string) => ['conversation', id] as const,
  history: ['history'] as const,
}

export function useKbs() {
  return useQuery({
    queryKey: keys.kbs,
    queryFn: () => get<Page<'knowledge_bases', KnowledgeBase>>('/v1/knowledge-bases', { limit: 200 }),
  })
}

export function useKb(id?: string) {
  return useQuery({
    queryKey: keys.kb(id || ''),
    queryFn: () => get<KnowledgeBase>(`/v1/knowledge-bases/${id}`),
    enabled: !!id,
  })
}

const BUSY = new Set(['pending', 'processing', 'deleting'])

/** Documents of a KB; polls every 1.5 s while any is still being read. */
export function useDocs(kbId?: string) {
  return useQuery({
    queryKey: keys.docs(kbId || ''),
    queryFn: () => get<Page<'documents', DocumentRow>>(`/v1/knowledge-bases/${kbId}/documents`, { limit: 500 }),
    enabled: !!kbId,
    refetchInterval: (q) => (q.state.data?.documents.some((d) => BUSY.has(d.status)) ? 1500 : false),
  })
}

export function useConversations(kbId?: string) {
  return useQuery({
    queryKey: keys.conversations(kbId),
    queryFn: () => get<Page<'conversations', Conversation>>('/v1/conversations', { kb_id: kbId, limit: 100 }),
  })
}
