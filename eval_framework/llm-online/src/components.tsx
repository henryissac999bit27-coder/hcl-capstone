import type { ReactNode, ElementType } from "react";
import { cn } from "@/lib/utils";

export function PageHeader({ eyebrow, title, description, action }: { eyebrow: string; title: string; description?: string; action?: ReactNode }) {
  return <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between"><div><p className="mb-1 text-xs font-semibold uppercase tracking-[.16em] text-primary">{eyebrow}</p><h1 className="text-2xl font-semibold tracking-tight text-foreground">{title}</h1>{description && <p className="mt-1 max-w-3xl text-sm text-muted-foreground">{description}</p>}</div>{action && <div>{action}</div>}</div>;
}
export function Panel({ title, description, action, children, className }: { title: string; description?: string; action?: ReactNode; children: ReactNode; className?: string }) {
  return <section className={cn("min-w-0 rounded-xl border bg-card p-4 shadow-sm",className)}><div className="mb-4 flex items-start justify-between gap-3"><div><h2 className="text-sm font-semibold text-foreground">{title}</h2>{description && <p className="mt-1 text-xs text-muted-foreground">{description}</p>}</div>{action}</div>{children}</section>;
}
const toneClasses: Record<string,string> = {blue:"bg-sky-500/10 text-sky-600",violet:"bg-violet-500/10 text-violet-600",teal:"bg-teal-500/10 text-teal-600",warning:"bg-amber-500/10 text-amber-600",negative:"bg-rose-500/10 text-rose-600"};
export function MetricCard({ label, value, suffix, comparison, change, icon: Icon, tone="blue", trend }: any) {
 return <div className="rounded-xl border bg-card p-4 shadow-sm"><div className="flex items-center justify-between gap-2"><p className="text-xs text-muted-foreground">{label}</p>{Icon && <span className={cn("rounded-lg p-2",toneClasses[tone]||toneClasses.blue)}><Icon className="size-4"/></span>}</div><div className="mt-3 flex items-baseline gap-1"><span className="text-2xl font-semibold tracking-tight tabular-nums">{value}</span>{suffix && <span className="text-xs text-muted-foreground">{suffix}</span>}</div><div className="mt-2 flex flex-wrap gap-1 text-[10px] text-muted-foreground"><span>{change}</span><span>· {comparison}</span></div></div>;
}
export function StatusBadge({ status }: { status: string }) {
 const cls = /critical|failed|negative/i.test(status) ? "bg-rose-500/10 text-rose-600" : /warning|review|in review/i.test(status) ? "bg-amber-500/10 text-amber-600" : /success|resolved|positive|information/i.test(status) ? "bg-emerald-500/10 text-emerald-600" : "bg-muted text-muted-foreground";
 return <span className={cn("inline-flex rounded-full px-2 py-1 text-[10px] font-medium",cls)}>{status}</span>;
}
export function formatCompact(value:number) { return Intl.NumberFormat("en",{notation:"compact",maximumFractionDigits:1}).format(value); }
export function formatPercent(value:number) { return `${(value*100).toFixed(1)}%`; }
export function ChartTooltip({ active, payload, label }: any) {
 if (!active || !payload?.length) return null;
 return <div className="rounded-lg border bg-popover p-3 text-xs shadow-lg"><p className="mb-2 font-medium">{label}</p>{payload.map((p:any,i:number)=><p key={i} className="flex gap-3"><span>{p.name || p.dataKey}</span><strong className="ml-auto tabular-nums">{typeof p.value==="number"?p.value.toLocaleString():p.value}</strong></p>)}</div>;
}
