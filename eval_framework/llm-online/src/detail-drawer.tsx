import { useState } from "react";
import { AlertTriangle, ArrowUpRight, Clock3, Database, Fingerprint, MessageSquareText, ShieldAlert } from "lucide-react";

import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Separator } from "@/components/ui/separator";
import { StatusBadge } from "./components";
import { getChatbotName, getIncidentMetric, getIncidentName } from "./data";
import { Button } from "@/components/ui/button";
import { updateReviewStatus } from "./api";
import type { IncidentEvent, RequestRecord, ReviewStatus } from "./types";

const REVIEW_STATUS_OPTIONS: ReviewStatus[] = ["Needs review", "In review", "Resolved"];

export function RequestDetailDrawer({ request: initial, onClose, onUpdated }: { request: RequestRecord | null; onClose: () => void; onUpdated?: () => void }) {
  // Local changes (status / feedback) so they show before the next poll.
  const [patch, setPatch] = useState<{ id: string; data: Partial<RequestRecord> } | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<{ id: string; message: string } | null>(null);
  const request = initial && patch?.id === initial.requestId ? { ...initial, ...patch.data } : initial;
  const errorMessage = request && saveError?.id === request.requestId ? saveError.message : null;

  const run = async (action: () => Promise<void>, changes: Partial<RequestRecord>) => {
    if (!request) return;
    setSaving(true);
    setSaveError(null);
    try {
      await action();
      setPatch((current) => ({
        id: request.requestId,
        data: { ...(current?.id === request.requestId ? current.data : {}), ...changes },
      }));
      onUpdated?.();
    } catch (error) {
      setSaveError({ id: request.requestId, message: error instanceof Error ? error.message : "Could not save" });
    } finally {
      setSaving(false);
    }
  };

  const flags = request
    ? [
        request.suspiciousInput && "Suspicious input",
        request.refused && "Refused",
        (request.emptyRetrieval || request.notFound) && "Empty retrieval / not found",
        request.personalDataDetected && "Personal data (masked)",
      ].filter((flag): flag is string => Boolean(flag))
    : [];

  return (
    <Sheet open={request !== null} onOpenChange={(open) => { if (!open) onClose(); }}>
      <SheetContent side="right" className="w-full overflow-y-auto border-border sm:max-w-xl">
        {request ? (
          <>
            <SheetHeader className="pr-8 text-left">
              <div className="flex flex-wrap items-center gap-2"><span className="rounded-sm bg-muted px-2 py-1 font-mono text-xs text-muted-foreground">{request.requestId}</span><StatusBadge status={request.status} /></div>
              <SheetTitle className="mt-2 text-left">Request detail</SheetTitle>
              <SheetDescription>{request.timeLabel} · {getChatbotName(request.chatbot)} · {request.version}</SheetDescription>
            </SheetHeader>
            <div className="mt-6 space-y-5">
              <DetailSection title="User question" icon={MessageSquareText}><p className="text-sm leading-6 text-foreground">{request.question}</p></DetailSection>
              <DetailSection title="Generated answer" icon={ArrowUpRight}><p className="text-sm leading-6 text-foreground">{request.answer}</p></DetailSection>
              <DetailSection title={`Retrieved contexts · ${request.contexts.length}`} icon={Database}>
                {request.contexts.length ? <div className="space-y-2">{request.contexts.map((context, index) => <div key={context} className="rounded-md border border-border bg-muted/40 p-3 text-xs leading-5 text-muted-foreground"><span className="mb-1 block font-semibold text-foreground">Context {index + 1}</span>{context}</div>)}</div> : <p className="rounded-md border border-observe-warning/25 bg-observe-warning/10 p-3 text-xs text-foreground">No context was retrieved for this request.</p>}
              </DetailSection>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <DetailMetric label="Route" value={request.rawRoute ?? "n/a"} icon={Fingerprint} />
                <DetailMetric label="Latency" value={`${request.latency.toFixed(2)}s`} icon={Clock3} />
                <DetailMetric label="Input tokens" value={request.inputTokens.toLocaleString()} icon={Database} />
                <DetailMetric label="Output tokens" value={request.outputTokens.toLocaleString()} icon={Database} />
              </div>
              {request.error ? <div className="rounded-md border border-observe-negative/25 bg-observe-negative/5 p-3"><p className="mb-1 flex items-center gap-2 text-xs font-semibold text-observe-negative"><AlertTriangle className="size-3.5" />Error details</p><p className="text-xs leading-5 text-muted-foreground">{request.error}</p></div> : null}
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4"><Score label="Groundedness" value={request.groundedness} /><Score label="Relevance" value={request.relevance} /><Score label="Context relevance" value={request.contextRelevance} /><Score label="Hallucination risk" value={request.hallucinationRisk} /></div>
              {flags.length ? <div className="flex flex-wrap gap-2">{flags.map((flag) => <StatusBadge key={flag} status={`Warning: ${flag}`} />)}</div> : null}
              {request.reviewReason ? <div className="flex items-start gap-2 rounded-md border border-border bg-muted/40 p-3"><ShieldAlert className="mt-0.5 size-4 shrink-0 text-observe-violet" /><div><p className="text-xs font-semibold text-foreground">Review signal</p><p className="mt-1 text-xs text-muted-foreground">{request.reviewReason} · {request.reviewStatus}</p></div></div> : null}
              <div className="space-y-2 rounded-md border border-border p-3">
                <p className="text-xs font-semibold text-foreground">Review status</p>
                <div className="flex flex-wrap gap-2">
                  {REVIEW_STATUS_OPTIONS.map((status) => <Button key={status} type="button" size="sm" variant={request.reviewStatus === status ? "default" : "outline"} className="h-8 rounded-md text-xs" disabled={saving} onClick={() => run(() => updateReviewStatus(request.requestId, status), { reviewStatus: status })}>{status}</Button>)}
                </div>
                <p className="pt-1 text-xs text-muted-foreground">User feedback (from the chatbot): {request.feedback === "up" ? "Thumbs up" : request.feedback === "down" ? "Thumbs down" : "None"}{request.feedbackComment ? ` · “${request.feedbackComment}”` : ""}</p>
                {errorMessage ? <p className="text-xs text-observe-negative">{errorMessage}</p> : null}
              </div>
              <Separator />
              <p className="text-[10px] text-muted-foreground">Live request · saved by the evaluation backend. Emails and phone numbers are masked before storage.</p>
            </div>
          </>
        ) : null}
      </SheetContent>
    </Sheet>
  );
}

export function AlertDetailDrawer({ incident, onClose }: { incident: IncidentEvent | null; onClose: () => void }) {
  return (
    <Sheet open={incident !== null} onOpenChange={(open) => { if (!open) onClose(); }}>
      <SheetContent side="right" className="w-full overflow-y-auto border-border sm:max-w-md">
        {incident ? (
          <>
            <SheetHeader className="pr-8 text-left"><div className="flex items-center gap-2"><StatusBadge status={incident.severity} /><span className="text-xs text-muted-foreground">{incident.timestamp}</span></div><SheetTitle className="mt-2 text-left">
  {incident.ruleName || getIncidentName(incident.type)}
</SheetTitle><SheetDescription>
  {incident.source === "live"
    ? "Live alert · Detected from chatbot requests"
    : "Alert rule configuration"}
</SheetDescription></SheetHeader>
            <div className="mt-6 space-y-4">
              <div className="rounded-md border border-border bg-muted/40 p-4"><div className="mb-2 flex items-center gap-2 text-sm font-semibold text-foreground"><AlertTriangle className="size-4 text-observe-warning" />Triggered metric</div><p className="text-sm text-muted-foreground">{incident.metric ?? getIncidentMetric(incident.type)}</p></div>
              <div className="grid grid-cols-2 gap-3"><DetailMetric label="Chatbot" value={incident.chatbot === "all" ? "All chatbots" : getChatbotName(incident.chatbot)} icon={Fingerprint} /><DetailMetric
  label="Alert status"
  value={incident.status ?? (incident.source === "baseline" ? "Rule" : "Active")}
  icon={ShieldAlert}
/></div>
              <div className="rounded-md border border-border p-4"><p className="text-xs font-semibold text-foreground">Guardrails</p><p className="text-sm text-muted-foreground">
  Fires only after the rule's minimum sample is reached for the selected chatbot.
</p></div>
              <p className="text-[10px] text-muted-foreground"> Live alerts are detected from actual chatbot requests using the configured thresholds.</p>
            </div>
          </>
        ) : null}
      </SheetContent>
    </Sheet>
  );
}

function DetailSection({ title, icon: Icon, children }: { title: string; icon: typeof MessageSquareText; children: React.ReactNode }) {
  return <section><h3 className="mb-2 flex items-center gap-2 text-xs font-semibold text-foreground"><Icon className="size-3.5 text-muted-foreground" />{title}</h3>{children}</section>;
}

function DetailMetric({ label, value, icon: Icon }: { label: string; value: string; icon: typeof MessageSquareText }) {
  return <div className="min-w-0 rounded-md border border-border bg-card p-3"><p className="flex items-center gap-1.5 text-[10px] text-muted-foreground"><Icon className="size-3" />{label}</p><p className="mt-1 truncate text-xs font-semibold text-foreground">{value}</p></div>;
}


function Score({
  label,
  value,
}: {
  label: string;
  value: number | null;
}) {
  return (
    <div className="rounded-md border border-border bg-card p-3">
      <p className="text-[10px] text-muted-foreground">
        {label}
      </p>
      <p className="mt-1 text-base font-semibold tabular-nums text-foreground">
        {value === null ? "N/A" : value.toFixed(2)}
      </p>
    </div>
  );
}
