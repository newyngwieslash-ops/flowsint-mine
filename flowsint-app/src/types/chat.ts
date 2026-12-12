import type { UIMessage } from 'ai'

export interface ChatMessage {
  id: string
  content: string
  is_bot: boolean
  created_at: string
  context?: any
  chatId?: string
}

export type ChatContextFormat = ChatContextFormatRel | ChatContextFormatNode

export type ChatContextFormatRel = {
  type: 'relation'
  fromType: string
  fromLabel: string
  fromColor: string | null
  toType: string
  toLabel: string
  toColor: string | null
  label: string
}
export type ChatContextFormatNode = {
  type: 'node'
  nodeLabel: string
  nodeColor: string | null
  nodeType: string
}

export interface Chat {
  id: string
  title: string
  description: string
  created_at: string
  last_updated_at: string
}

// getById returns the chat's messages inline, unlike the list endpoints.
export interface ChatDetail extends Chat {
  messages: ChatMessage[]
  investigation_id?: string | null
}

export interface StatisticsReport {
  kind: 'statistics_report'
  sketch_id: string
  title: string
  body: string
  status: 'pending' | 'cancelled' | 'saved'
  report_id?: string
}

export function isCanvasStatistics(
  value: unknown
): value is { nodes: number; relationships: number } {
  return (
    !!value &&
    typeof value === 'object' &&
    'nodes' in value &&
    Number.isSafeInteger(value.nodes) &&
    'relationships' in value &&
    Number.isSafeInteger(value.relationships)
  )
}

export function isStatisticsReport(value: unknown): value is StatisticsReport {
  if (!value || typeof value !== 'object') return false
  const draft = value as Partial<StatisticsReport>
  return (
    draft.kind === 'statistics_report' &&
    typeof draft.sketch_id === 'string' &&
    typeof draft.title === 'string' &&
    typeof draft.body === 'string' &&
    (draft.status === 'pending' || draft.status === 'cancelled' || draft.status === 'saved')
  )
}

export function toUIMessage(msg: ChatMessage): UIMessage {
  return {
    id: msg.id,
    role: msg.is_bot ? 'assistant' : 'user',
    parts: [
      { type: 'text', text: msg.content },
      ...(msg.is_bot && isStatisticsReport(msg.context)
        ? [{ type: 'data-report' as const, data: msg.context }]
        : []),
      ...(msg.is_bot &&
      msg.context?.kind === 'canvas_statistics' &&
      isCanvasStatistics(msg.context.statistics)
        ? [{ type: 'data-statistics' as const, data: msg.context.statistics }]
        : [])
    ]
  }
}

export function reconcileChatHistory(live: UIMessage[], snapshot: ChatMessage[]): UIMessage[] {
  return snapshot.length < live.length ? live : snapshot.map(toUIMessage)
}
