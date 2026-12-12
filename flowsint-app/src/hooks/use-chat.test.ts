import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, expect, it, vi } from 'vitest'
import { chatCRUDService } from '@/api/chat-service'
import { queryKeys } from '@/api/query-keys'
import { useChatState } from '@/stores/use-chat-store'
import type { ChatDetail } from '@/types/chat'
import { useChat } from './use-chat'

const sendMessage = vi.hoisted(() => vi.fn())
vi.mock('@ai-sdk/react', () => ({ useChat: () => ({ sendMessage }) }))
vi.mock('./use-chat-location', () => ({
  useChatLocation: () => ({ investigationId: 'investigation', sketchId: 'canvas' })
}))
vi.mock('@/stores/use-chat-store', async () => {
  const { create } = await import('zustand')
  return {
    useChatState: create(() => ({
      currentChatId: 'existing',
      setCurrentChatId: vi.fn(),
      deleteChat: vi.fn()
    }))
  }
})

afterEach(() => {
  vi.restoreAllMocks()
  sendMessage.mockReset()
})

it('waits for an existing conversation before routing a canvas follow-up', async () => {
  const detail: ChatDetail = {
    id: 'existing',
    title: 'Existing conversation',
    description: '',
    created_at: '',
    last_updated_at: '',
    messages: [],
    investigation_id: 'investigation'
  }
  let resolveDetail!: (chat: ChatDetail) => void
  const pending = new Promise<ChatDetail>((resolve) => {
    resolveDetail = resolve
  })
  const get = vi.spyOn(chatCRUDService, 'getById').mockReturnValue(pending)
  const create = vi.spyOn(chatCRUDService, 'create').mockResolvedValue({ ...detail, id: 'new' })
  const client = new QueryClient()
  const fetching = client.prefetchQuery({
    queryKey: queryKeys.chats.detail(detail.id),
    queryFn: () => chatCRUDService.getById(detail.id)
  })
  let followUp!: ReturnType<typeof useChat>['sendMessage']
  function Probe() {
    followUp = useChat().sendMessage
    return null
  }
  renderToStaticMarkup(createElement(QueryClientProvider, { client }, createElement(Probe)))
  const sending = followUp('Save the previous counts', ['selected'])
  resolveDetail(detail)
  await Promise.all([fetching, sending])
  expect(get).toHaveBeenCalledTimes(1)
  expect(create).not.toHaveBeenCalled()
  expect(useChatState.getState().currentChatId).toBe(detail.id)
  expect(sendMessage).toHaveBeenCalledWith(
    { role: 'user', parts: [{ type: 'text', text: 'Save the previous counts' }] },
    { body: { sketch_id: 'canvas', context: ['selected'] } }
  )
  client.clear()
})
