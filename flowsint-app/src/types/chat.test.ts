import { describe, expect, it } from 'vitest'
import { isStatisticsReport, reconcileChatHistory, toUIMessage, type ChatMessage } from './chat'

const preview = {
  kind: 'statistics_report',
  sketch_id: 'canvas',
  title: 'Stats',
  body: 'Nodes: 3',
  status: 'pending'
}
const message: ChatMessage = {
  id: 'message',
  content: 'Review',
  is_bot: true,
  created_at: '',
  context: preview
}

describe('chat report approval previews', () => {
  it('preserves a streamed answer when an earlier user-only snapshot arrives late', () => {
    const question = { ...message, is_bot: false, id: 'question' }
    const live = [toUIMessage(question), toUIMessage(message)]
    expect(reconcileChatHistory(live, [question])).toBe(live)
    const saved = { ...message, context: { ...preview, status: 'saved' } }
    expect(reconcileChatHistory(live, [question, saved])).toEqual([
      toUIMessage(question),
      toUIMessage(saved)
    ])
  })
  it('restores the decision and original message ID from history', () => {
    for (const status of ['pending', 'saved', 'cancelled']) {
      const context = { ...preview, status }
      const result = toUIMessage({ ...message, context })
      expect(result.id).toBe(message.id)
      expect(result.parts).toContainEqual({ type: 'data-report', data: context })
    }
  })
  it('treats user context and ordinary messages as text', () => {
    expect(toUIMessage({ ...message, is_bot: false }).parts).toHaveLength(1)
    expect(toUIMessage({ ...message, context: ['selected node'] }).parts).toHaveLength(1)
    expect(isStatisticsReport({ ...preview, status: 'untrusted' })).toBe(false)
  })
})
