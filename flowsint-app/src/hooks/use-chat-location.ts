import { useParams } from '@tanstack/react-router'

export function useChatLocation() {
  const investigation = useParams({
    from: '/_auth/dashboard/investigations/$investigationId',
    shouldThrow: false
  })
  const canvas = useParams({
    from: '/_auth/dashboard/investigations/$investigationId/$type/$id',
    shouldThrow: false
  })
  return {
    investigationId: investigation?.investigationId,
    sketchId: canvas?.type === 'graph' ? canvas.id : undefined
  }
}
