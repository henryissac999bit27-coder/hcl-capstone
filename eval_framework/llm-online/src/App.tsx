import { useEffect, useState } from "react";
import { API_URL, checkBackend } from "./api";
import { Activity, AlertTriangle, BarChart3, Bell, Bot, FolderKanban, Database, FlaskConical, Gauge, LayoutDashboard, ListChecks, Lock, MessageSquare, ShieldCheck, Menu, X } from "lucide-react";
import { DashboardProvider, useDashboard } from "./context";
import { OverviewPage } from "./overview-page";
import { LiveRequestsPage } from "./live-requests-page";
import { PerformancePage, TokenUsagePage, FeedbackPage, QualityPage, AlertsPage, ReviewRequestsPage } from "./section-pages";
import { OfflineEvaluationPage } from "./offline-page";
import { QuestionSetPage } from "./question-sets-page";
import { ProjectPage, ProjectsPage } from "./projects-page";
import { ChatbotsPage } from "./chatbots-page";
import { fetchQuestionSets } from "./offline-api";
import { cn } from "@/lib/utils";

const pages = [
 {id:"overview",label:"Overview",icon:LayoutDashboard,component:OverviewPage},
 {id:"requests",label:"Live requests",icon:Activity,component:LiveRequestsPage},
 {id:"performance",label:"Performance",icon:Gauge,component:PerformancePage},
 {id:"tokens",label:"Token usage",icon:Database,component:TokenUsagePage},
 {id:"feedback",label:"Feedback",icon:MessageSquare,component:FeedbackPage},
 {id:"quality",label:"Quality",icon:ShieldCheck,component:QualityPage},
 {id:"alerts",label:"Alerts",icon:Bell,component:AlertsPage},
 {id:"review",label:"Review requests",icon:AlertTriangle,component:ReviewRequestsPage},
 {id:"offline",label:"Offline evaluation",icon:FlaskConical,component:OfflineEvaluationPage},
] as const;

// Shown until the backend answers (and if it is down); the real list comes from eval_framework/question_sets.yaml.
const DEFAULT_SETS = [
 {id:"dev",name:"Dev set",private:false},
 {id:"test",name:"Test set",private:true},
 {id:"henry-100",name:"Henry's 100",private:false},
 {id:"added",name:"Added questions",private:false},
];

function Dashboard() {
 const [page,setPage]=useState<string>("overview");
 const [mobileOpen,setMobileOpen]=useState(false);
 const {timeWindow,setTimeWindow,chatbot,setChatbot,lastUpdated}=useDashboard();
 const [backendUp,setBackendUp]=useState<boolean|null>(null);
 useEffect(()=>{let active=true;const ping=async()=>{const ok=await checkBackend();if(active)setBackendUp(ok)};ping();const id=window.setInterval(ping,15000);return()=>{active=false;window.clearInterval(id)}},[]);
 const [sets,setSets]=useState(DEFAULT_SETS);
 useEffect(()=>{fetchQuestionSets().then(data=>setSets(data.filter(s=>!s.project_id).map(s=>({id:s.id,name:s.name,private:s.private})))).catch(()=>undefined)},[]);
 const projectId=page.startsWith("project:")?Number(page.slice(8)):null;
 const extra=page==="projects"||page==="chatbots"||projectId!==null;
 const setId=page.startsWith("set:")?page.slice(4):null;
 const currentSet=setId?sets.find(s=>s.id===setId):undefined;
 const current=pages.find(p=>p.id===page)||pages[0];
 const Page=current.component;
 const title=setId?(currentSet?.name??setId):page==="chatbots"?"Chatbots":page==="projects"||projectId!==null?"Projects":current.label;
 return <div className="min-h-screen bg-background text-foreground md:flex">
  <aside className={cn("fixed inset-y-0 left-0 z-40 w-64 border-r bg-card p-4 transition-transform md:sticky md:top-0 md:flex md:h-screen md:translate-x-0 md:flex-col",mobileOpen?"translate-x-0":"-translate-x-full")}>
   <div className="mb-8 flex items-center justify-between gap-2 px-2"><div className="flex items-center gap-2"><span className="rounded-lg bg-primary p-2 text-primary-foreground"><BarChart3 className="size-5"/></span><div><p className="font-semibold">Observe</p><p className="text-[10px] text-muted-foreground">LLM MONITORING</p></div></div><button className="md:hidden" onClick={()=>setMobileOpen(false)}><X/></button></div>
   <p className="mb-2 px-3 text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">Monitor</p>
   <nav className="space-y-1">{pages.map(item=><div key={item.id}>{item.id==="offline"&&<p className="mb-2 mt-6 px-3 text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">Evaluate</p>}<button key={item.id} onClick={()=>{setPage(item.id);setMobileOpen(false)}} className={cn("flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-sm transition-colors",page===item.id?"bg-primary/10 font-semibold text-primary":"text-muted-foreground hover:bg-muted hover:text-foreground")}><item.icon className="size-4"/>{item.label}</button></div>)}
    {[{id:"projects",label:"Projects",icon:FolderKanban},{id:"chatbots",label:"Chatbots",icon:Bot}].map(item=><button key={item.id} onClick={()=>{setPage(item.id);setMobileOpen(false)}} className={cn("flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-sm transition-colors",page===item.id||(item.id==="projects"&&projectId!==null)?"bg-primary/10 font-semibold text-primary":"text-muted-foreground hover:bg-muted hover:text-foreground")}><item.icon className="size-4"/>{item.label}</button>)}
    <p className="mb-1 mt-4 px-3 text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">Question sets</p>
    {sets.map(s=><button key={s.id} onClick={()=>{setPage(`set:${s.id}`);setMobileOpen(false)}} className={cn("flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left text-sm transition-colors",page===`set:${s.id}`?"bg-primary/10 font-semibold text-primary":"text-muted-foreground hover:bg-muted hover:text-foreground")}>{s.private?<Lock className="size-4"/>:<ListChecks className="size-4"/>}{s.name}</button>)}
   </nav>
   <div className="mt-auto rounded-lg border bg-muted/40 p-3"><div className="flex items-center gap-2 text-xs font-medium"><span className={cn("size-2 rounded-full",backendUp===false?"bg-rose-500":backendUp?"bg-emerald-500":"bg-muted-foreground")}/> {backendUp===false?"Backend unreachable":backendUp?"Live backend":"Connecting…"}</div><p className="mt-1 truncate text-[10px] text-muted-foreground" title={API_URL}>{API_URL}</p></div>
  </aside>
  {mobileOpen&&<div className="fixed inset-0 z-30 bg-black/30 md:hidden" onClick={()=>setMobileOpen(false)}/>}
  <main className="min-w-0 flex-1">
   <header className="sticky top-0 z-20 flex flex-wrap items-center justify-between gap-3 border-b bg-background/90 px-4 py-3 backdrop-blur md:px-8">
    <div className="flex items-center gap-3"><button className="md:hidden" onClick={()=>setMobileOpen(true)}><Menu className="size-5"/></button><div><p className="text-sm font-semibold">{title}</p><p className="text-[10px] text-muted-foreground">Last updated {lastUpdated}</p></div></div>
    {page!=="offline"&&!setId&&!extra&&<div className="flex flex-wrap gap-2"><select aria-label="Chatbot filter" value={chatbot} onChange={e=>setChatbot(e.target.value as any)} className="h-9 max-w-52 rounded-md border bg-card px-2 text-xs"><option value="all">All chatbots</option><option value="fine-tuned-slm">Fine-tuned SLM</option><option value="agentic-rag-embedding">Agentic RAG Embedding</option></select><select aria-label="Time window" value={timeWindow} onChange={e=>setTimeWindow(e.target.value as any)} className="h-9 rounded-md border bg-card px-2 text-xs"><option value="1h">Last hour</option><option value="24h">24 hours</option><option value="7d">7 days</option><option value="1m">1 month</option></select></div>}
   </header>
   <div className="mx-auto max-w-[1700px] space-y-5 p-4 md:p-8">{setId?<QuestionSetPage key={setId} setId={setId}/>:page==="chatbots"?<ChatbotsPage/>:page==="projects"?<ProjectsPage onOpen={id=>setPage(`project:${id}`)}/>:projectId!==null?<ProjectPage key={projectId} projectId={projectId} onBack={()=>setPage("projects")}/>:<Page/>}</div>
  </main>
 </div>;
}
export default function App(){return <DashboardProvider><Dashboard/></DashboardProvider>}
