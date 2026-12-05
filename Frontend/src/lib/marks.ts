// Splitting an answer into marked sentences, and naming a citation's source.

import type { Citation, Sentence } from './api'

export type Kind = 'fact' | 'uncertain'
export interface Segment {
  text: string
  kind?: Kind
  sentence?: Sentence
  mark?: number // index among marked segments
}

/** Split the answer into plain runs and marked sentences, in reading order. */
export function segment(answer: string, facts: Sentence[] = [], uncertain: Sentence[] = []) {
  const items: { s: Sentence; kind: Kind }[] = [...facts.map((s) => ({ s, kind: 'fact' as Kind })), ...uncertain.map((s) => ({ s, kind: 'uncertain' as Kind }))]
  const ranges: { start: number; end: number; s: Sentence; kind: Kind }[] = []
  const unplaced: { s: Sentence; kind: Kind }[] = []
  for (const it of items) {
    const text = it.s.text.trim()
    let from = 0
    let at = -1
    // the first occurrence that does not overlap a sentence already placed
    while ((at = answer.indexOf(text, from)) >= 0) {
      const end = at + text.length
      if (!ranges.some((r) => at < r.end && end > r.start)) break
      from = at + 1
    }
    if (at >= 0 && text) ranges.push({ start: at, end: at + text.length, s: it.s, kind: it.kind })
    else unplaced.push(it)
  }
  ranges.sort((a, b) => a.start - b.start)
  const out: Segment[] = []
  let pos = 0
  let mark = 0
  for (const r of ranges) {
    if (r.start > pos) out.push({ text: answer.slice(pos, r.start) })
    out.push({ text: answer.slice(r.start, r.end), kind: r.kind, sentence: r.s, mark: mark++ })
    pos = r.end
  }
  if (pos < answer.length) out.push({ text: answer.slice(pos) })
  for (const u of unplaced) out.push({ text: ' ' + u.s.text, kind: u.kind, sentence: u.s, mark: mark++ })
  return out
}

export function sourceLabel(c?: Citation) {
  if (!c) return 'Unknown source'
  const parts = [c.title || c.filename || 'Document']
  if (c.page != null) parts.push(`page ${c.page}`)
  else if (c.section) parts.push(c.section.split(' > ').slice(-1)[0])
  return parts.join(', ')
}
