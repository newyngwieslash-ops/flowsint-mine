import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import { useChatLocation } from '@/hooks/use-chat-location'
import { chatCRUDService } from '@/api/chat-service'
import { queryKeys } from '@/api/query-keys'
import type { StatisticsReport } from '@/types/chat'
import { Button } from '../ui/button'

export function ReportPreview({
  chatId,
  messageId,
  draft
}: {
  chatId: string
  messageId: string
  draft: StatisticsReport
}) {
  const { investigationId, sketchId } = useChatLocation()
  const client = useQueryClient()
  const mutation = useMutation({
    mutationFn: (decision: 'confirm' | 'cancel') =>
      chatCRUDService.decideReport(chatId, messageId, draft.sketch_id, decision),
    onSuccess: (result) => {
      client.invalidateQueries({ queryKey: queryKeys.chats.detail(chatId) })
      if (result.status === 'saved' && investigationId) {
        client.invalidateQueries({ queryKey: queryKeys.analyses.list })
        client.invalidateQueries({ queryKey: queryKeys.investigations.analyses(investigationId) })
      }
    }
  })
  const status = mutation.data?.status ?? draft.status
  const reportId = mutation.data?.report_id ?? draft.report_id
  return (
    <section className="mt-2 space-y-2 rounded-md border p-3" aria-label="Statistics report">
      <strong>{draft.title}</strong>
      <p className="whitespace-pre-line">{draft.body}</p>
      {status === 'pending' && sketchId === draft.sketch_id ? (
        <div className="flex gap-2">
          <Button
            size="sm"
            disabled={mutation.isPending}
            onClick={() => mutation.mutate('confirm')}
          >
            Save report
          </Button>
          <Button
            size="sm"
            variant="outline"
            disabled={mutation.isPending}
            onClick={() => mutation.mutate('cancel')}
          >
            Cancel
          </Button>
        </div>
      ) : (
        <span role="status">
          {status === 'saved'
            ? 'Report saved'
            : status === 'cancelled'
              ? 'Cancelled'
              : 'Open the original canvas to review.'}
        </span>
      )}
      {status === 'saved' && reportId && investigationId && sketchId === draft.sketch_id && (
        <Link
          to="/dashboard/investigations/$investigationId/$type/$id"
          params={{ investigationId, type: 'analysis', id: reportId }}
          className="ml-2 underline"
        >
          Open report
        </Link>
      )}
      {mutation.error && <p role="alert">{mutation.error.message}</p>}
    </section>
  )
}
