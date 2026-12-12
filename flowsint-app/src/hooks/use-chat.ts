import { useEffect, useMemo, useRef } from 'react'
import { useChat as useAIChat } from '@ai-sdk/react'
import { useMutation, useQueryClient, useQuery } from '@tanstack/react-query'
import { toast } from 'sonner'
import { chatCRUDService } from '@/api/chat-service'
import { createChatTransport } from '@/api/chat-transport'
import { useChatState } from '@/stores/use-chat-store'
import { useChatLocation } from './use-chat-location'
import { queryKeys } from '@/api/query-keys'
import { reconcileChatHistory } from '@/types/chat'

export const useChat = () => {
  const currentChatId = useChatState((s) => s.currentChatId)
  const setCurrentChatId = useChatState((s) => s.setCurrentChatId)
  const deleteChat = useChatState((s) => s.deleteChat)
  const { investigationId, sketchId } = useChatLocation()
  const queryClient = useQueryClient()

  const transport = useMemo(
    () => (currentChatId ? createChatTransport(currentChatId) : undefined),
    [currentChatId]
  )

  const detailQuery = {
    queryKey: queryKeys.chats.detail(currentChatId!),
    queryFn: () => chatCRUDService.getById(currentChatId!)
  }
  const { data: currentChat, isLoading: isLoadingChat } = useQuery({
    ...detailQuery,
    enabled: !!currentChatId,
    refetchOnWindowFocus: false
  })

  // AI SDK useChat
  const { messages, status, sendMessage, stop, setMessages } = useAIChat({
    id: currentChatId ?? undefined,
    transport,
    onFinish: async () => {
      if (currentChatId) {
        const detail = { queryKey: queryKeys.chats.detail(currentChatId), exact: true }
        await queryClient.cancelQueries(detail)
        await queryClient.invalidateQueries(detail)
      }
    },
    onError: (error) => {
      console.error('Chat error:', error)
      toast.error(
        'Failed to get AI response: ' + (error instanceof Error ? error.message : 'Unknown error')
      )
    }
  })

  // Sync server-loaded messages when switching chats
  const prevChatIdRef = useRef(currentChatId)
  useEffect(() => {
    if (currentChatId !== prevChatIdRef.current) {
      setMessages([])
      prevChatIdRef.current = currentChatId
    }
  }, [currentChatId, setMessages])

  useEffect(() => {
    if (currentChat?.messages?.length && status !== 'submitted' && status !== 'streaming') {
      setMessages((live) => reconcileChatHistory(live, currentChat.messages))
    }
  }, [currentChat, status, setMessages])

  // Mutation to create a new chat
  const createChatMutation = useMutation({
    mutationFn: async ({ title, description }: { title: string; description?: string }) => {
      const chatData = {
        title,
        description: description || '',
        investigation_id: investigationId
      }
      return await chatCRUDService.create(JSON.stringify(chatData))
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.chats.list })
      toast.success('New chat created successfully!')
    },
    onError: (error) => {
      console.error('Error creating chat:', error)
      toast.error(
        'Failed to create chat: ' + (error instanceof Error ? error.message : 'Unknown error')
      )
    }
  })

  // Mutation to delete a chat
  const deleteChatMutation = useMutation({
    mutationFn: async (chatId: string) => {
      deleteChat(chatId)
      return await chatCRUDService.delete(chatId)
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.chats.list })
      toast.success('Chat deleted successfully!')
    },
    onError: (error) => {
      console.error('Error deleting chat:', error)
      toast.error(
        'Failed to delete chat: ' + (error instanceof Error ? error.message : 'Unknown error')
      )
    }
  })

  const handleSendMessage = async (text: string, context?: string[]) => {
    if (!text.trim()) {
      toast.error('Please enter a prompt')
      return
    }

    const body = { context, sketch_id: sketchId }
    let conversation = currentChat
    if (currentChatId && sketchId && !conversation) {
      try {
        conversation = await queryClient.ensureQueryData(detailQuery)
      } catch {
        toast.error('Could not load the conversation. Please try again.')
        return
      }
      if (useChatState.getState().currentChatId !== currentChatId) return
    }

    // Auto-create chat if none exists
    if (!currentChatId || (sketchId && conversation?.investigation_id !== investigationId)) {
      const chatTitle = 'New Chat'

      try {
        const newChat = await createChatMutation.mutateAsync({
          title: chatTitle,
          description: 'Chat created from analysis'
        })
        if (!newChat?.id) return
        // sendMessage will fire once transport updates via the new currentChatId
        // but we need to wait for the next render, so we queue the send
        queuedMessageRef.current = { text, body, chatId: newChat.id }
        setCurrentChatId(newChat.id)
      } catch (error) {
        console.error('Failed to create chat:', error)
      }
      return
    }

    sendMessage({ role: 'user', parts: [{ type: 'text', text }] }, { body })
  }

  // Handle queued message after chat creation
  const queuedMessageRef = useRef<{
    text: string
    body: { context?: string[]; sketch_id?: string }
    chatId: string
  } | null>(null)
  useEffect(() => {
    if (
      queuedMessageRef.current &&
      currentChatId === queuedMessageRef.current.chatId &&
      transport
    ) {
      const { text, body } = queuedMessageRef.current
      queuedMessageRef.current = null
      sendMessage({ role: 'user', parts: [{ type: 'text', text }] }, { body })
    }
  }, [currentChatId, transport, sendMessage])

  const createNewChat = async (title?: string) => {
    const chatTitle = title || 'New Chat #' + (Math.floor(Math.random() * 900) + 1000)

    try {
      const newChat = await createChatMutation.mutateAsync({
        title: chatTitle,
        description: 'Chat created from analysis'
      })
      setCurrentChatId(newChat.id)
    } catch (error) {
      console.error('Failed to create new chat:', error)
    }
  }

  const deleteCurrentChat = async () => {
    if (!currentChatId) {
      toast.error('No chat to delete')
      return
    }
    try {
      await deleteChatMutation.mutateAsync(currentChatId)
    } catch (error) {
      console.error('Failed to delete chat:', error)
    }
  }

  const switchToChat = (chatId: string) => {
    setCurrentChatId(chatId)
  }

  return {
    messages,
    status,
    sendMessage: handleSendMessage,
    stop,
    setMessages,
    currentChat,
    isLoadingChat,
    createNewChat,
    deleteCurrentChat,
    switchToChat,
    currentChatId,
    createChatMutation,
    deleteChatMutation
  }
}
