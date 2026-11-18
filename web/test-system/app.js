"use strict";
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const state = {status:null, queue:[], selected:0, run:null, history:[], analysis:null, job:null, request:0};
const fmt = (v, n=3) => v === null || v === undefined ? "—" : Number(v).toFixed(n);
const pct = (v) => v === null || v === undefined ? "—" : `${(v*100).toFixed(1)}%`;
function el(tag, text, cls) { const n=document.createElement(tag); if(text!==undefined)n.textContent=text; if(cls)n.className=cls; return n; }
let toastTimer;
function toast(message) { clearTimeout(toastTimer); $("#toast").textContent=message; $("#toast").hidden=false; toastTimer=setTimeout(()=>$("#toast").hidden=true,9000); }
async function api(path, body) {
  const options=body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json","X-Lab-Token":state.status?.token||""},body:JSON.stringify(body)};
  const response=await fetch(path, options); const value=await response.json();
  if(!response.ok)throw new Error(value.error||`请求失败 ${response.status}`); return value;
}
function tab(name) { $$(".page").forEach(n=>n.classList.toggle("active",n.id===name)); $$(".nav").forEach(n=>n.classList.toggle("active",n.dataset.tab===name)); if(name==="robustness")preview(); }
$$(".nav").forEach(b=>b.onclick=()=>tab(b.dataset.tab));
$$('[data-go]').forEach(b=>b.onclick=()=>tab(b.dataset.go));
function readFile(file) { return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(new Error("读取文件失败"));reader.readAsDataURL(file);}); }
async function addFiles(files) {
  try {
    if(state.queue.length+files.length>100)throw new Error("每次最多 100 张图片");
    for(const file of files){
      if(!["image/jpeg","image/png"].includes(file.type))throw new Error(`${file.name} 不是 JPEG/PNG`);
      if(file.size>12*1024*1024)throw new Error(`${file.name} 超过 12 MB`);
      const data=await readFile(file);
      state.queue.push({name:file.name,data,label:"unknown",group:"",split:"test"});
    }
  }catch(e){toast(e.message);}finally{renderQueue();}
}
$("#files").onchange=e=>{addFiles([...e.target.files]);e.target.value="";};
const drop=$("#dropzone");
drop.onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();$("#files").click();}};
drop.ondragover=e=>{e.preventDefault();drop.classList.add("drag");};
drop.ondragleave=()=>drop.classList.remove("drag");
drop.ondrop=e=>{e.preventDefault();drop.classList.remove("drag");addFiles([...e.dataTransfer.files]);};
$("#clear-queue").onclick=()=>{state.queue=[];renderQueue();};
function makeSelect(options,value,change,label){const s=el("select");s.setAttribute("aria-label",label);for(const [v,t] of options){const o=el("option",t);o.value=v;s.append(o);}s.value=value;s.onchange=()=>change(s.value);return s;}
function renderQueue(){
  $("#queue-count").textContent=state.queue.length?`${state.queue.length} 张图片 · 点击名称切换预览`:"尚未添加图片";
  $("#queue").replaceChildren();
  state.queue.forEach((item,index)=>{
    const row=el("div",undefined,"queue-item"),img=el("img");img.src=item.data.startsWith("data:")?item.data:`data:image/png;base64,${item.data}`;img.alt=item.name;
    const middle=el("div"),name=el("button",item.name,"queue-name");name.onclick=()=>{state.selected=index;renderPreview();};
    const meta=el("div",undefined,"queue-meta");
    meta.append(makeSelect([["unknown","未标注"],["real","真实 / real"],["ai","生成 / AI"]],item.label,v=>item.label=v,`${item.name} 真实标签`));
    const group=el("input");group.placeholder="来源 / 生成器";group.value=item.group;group.setAttribute("aria-label",`${item.name} 来源`);group.oninput=()=>item.group=group.value;
    meta.append(group,makeSelect([["test","test"],["validation","validation"],["calibration","calibration"]],item.split,v=>item.split=v,`${item.name} 数据划分`));
    middle.append(name,meta);const remove=el("button","×","remove");remove.setAttribute("aria-label",`移除 ${item.name}`);remove.onclick=()=>{state.queue.splice(index,1);renderQueue();};row.append(img,middle,remove);$("#queue").append(row);
  });renderPreview();
}
function renderPreview(){
  state.selected=Math.min(state.selected,Math.max(0,state.queue.length-1));const item=state.queue[state.selected];
  $("#main-image").hidden=!item;$(".empty-art").hidden=!!item;
  $("#preview-name").textContent=item?item.name:"待选择";
  if(item){const src=item.data.startsWith("data:")?item.data:`data:image/png;base64,${item.data}`;$("#main-image").src=src;$("#main-image").onload=()=>$("#image-meta").textContent=`${$("#main-image").naturalWidth} × ${$("#main-image").naturalHeight} px`;}
  else{$("#image-meta").textContent="保留原始图像尺寸";}
  if($("#robustness").classList.contains("active"))preview();
}
$("#load-fixtures").onclick=async()=>{try{const result=await api("/api/fixtures");state.queue=result.images.map(i=>({...i,split:"test"}));renderQueue();toast("已加载两张真实参考图片。运行检测需要缓存的模型权重；样例不构成正式评估集。");}catch(e){toast(e.message);}};
let previewId=0;
async function preview(){
  const id=++previewId,item=state.queue[state.selected];$("#before-image").hidden=!item;$("#after-image").hidden=true;
  if(!item)return;
  $("#before-image").src=item.data.startsWith("data:")?item.data:`data:image/png;base64,${item.data}`;
  $("#preview-tip").textContent="正在生成退化预览…";
  try{const result=await api("/api/preview",{data:item.data,condition:$("#preview-condition").value,seed:Number($("#seed").value)});if(id!==previewId)return;$("#after-image").src=result.preview;$("#after-image").hidden=false;$("#preview-tip").textContent=`${item.name} · 仅预览，不执行检测；模型将处理完整尺寸图片。`;}catch(e){if(id===previewId)$("#preview-tip").textContent=e.message;}
}
$("#preview-condition").onchange=preview;$("#seed").onchange=preview;
$("#select-all").onclick=()=>{const checks=$$(".condition-check");const all=checks.every(c=>c.checked);checks.forEach(c=>c.checked=!all);};
$("#run-single").onclick=()=>start(["clean"]);
$("#run-robustness").onclick=()=>start(["clean",...$$(".condition-check:checked").map(c=>c.value)]);
async function start(conditions){
  if(!state.queue.length){toast("请先添加图片，或加载参考图片。");tab("workbench");return;}
  if(state.job){toast("已有实验运行中。");return;}
  try{
    $("#run-single").disabled=$("#run-robustness").disabled=true;
    const result=await api("/api/jobs",{images:state.queue,conditions,seed:Number($("#seed").value)});
    state.job=result.id;$("#progress-panel").hidden=false;$("#cancel-job").disabled=false;poll();
  }catch(e){toast(e.message);$("#run-single").disabled=$("#run-robustness").disabled=false;}
}
async function poll(){
  if(!state.job)return;
  try{
    const job=await api(`/api/jobs/${state.job}`);
    $("#job-status").textContent=job.status==="cancelling"?"正在取消…":"真实模型推理中";$("#job-progress").textContent=`${job.done} / ${job.total}`;$("#progress").value=job.done/job.total*100;
    if(["queued","running","cancelling"].includes(job.status)){setTimeout(poll,1200);return;}
    state.job=null;$("#progress-panel").hidden=true;$("#run-single").disabled=$("#run-robustness").disabled=false;
    setRun(job);if(job.errors.length){toast(`实验${job.rows.length?"部分完成":"未完成"}：${job.errors[0].error}\n${job.errors[0].hint||"详情见实验记录与导出 JSON。"}`);if(!job.rows.length)tab("records");}else toast(`实验完成：${job.rows.length} 条真实预测，${job.elapsed_seconds} 秒。${job.reference_checks?.some(r=>!r.score_match||!r.label_match)?'\n参考样例与仓库基准存在差异，请查看实验记录中的容差核验。':''}`);
  }catch(e){toast(`连接中断，实验可能仍在运行：${e.message}`);setTimeout(poll,3000);}
}
$("#cancel-job").onclick=async()=>{try{await api("/api/cancel",{id:state.job});$("#cancel-job").disabled=true;}catch(e){toast(e.message);}};
function setRun(run,remember=true){
  state.run=run;state.analysis=null;if(remember){state.history.unshift(run);state.history=state.history.slice(0,10);}
  const rows=run.rows||[];
  fillFilter("#filter-condition",[...new Set(rows.map(r=>r.condition||"clean"))],false, v=>state.status.conditions[v]||v);
  fillFilter("#filter-split",[...new Set(rows.map(r=>r.split||"test"))]);
  if([...$("#filter-condition").options].some(o=>o.value==="clean"))$("#filter-condition").value="clean";
  if([...$("#filter-split").options].some(o=>o.value==="test"))$("#filter-split").value="test";
  fillFilter("#filter-group",[...new Set(rows.map(r=>r.group||"未分组"))],true);
  resetThreshold();renderRecord();renderSingle();
  $("#source-banner").classList.toggle("demo",run.source==="demo");
  $("#source-banner").textContent=run.source==="demo"?"教学示例 · 人工构造的分数，仅用于体验界面，不是模型运行结果，不能作为论文证据。":run.source==="live"?`真实推理 · ${run.id} · ${rows.length} 条预测 · ${run.model_version}`:`导入结果 · ${rows.length} 条预测 · 未独立核验来源与划分，不能自动视为复现结果。`;
}
function fillFilter(selector,values,all=false,label=x=>x){const target=$(selector);target.replaceChildren();if(all){const o=el("option","全部来源");o.value="";target.append(o);}values.forEach(v=>{const o=el("option",label(v));o.value=v;target.append(o);});}
function resetThreshold(){const t=state.run?.threshold??state.status?.threshold??0.8605600703803945;$("#threshold").step="any";$("#threshold").value=t;$("#threshold-value").textContent=fmt(t,5);refreshAnalysis();}
$("#reset-threshold").onclick=resetThreshold;
let thresholdTimer;
$("#threshold").oninput=()=>{$("#threshold-value").textContent=fmt($("#threshold").value,5);clearTimeout(thresholdTimer);thresholdTimer=setTimeout(refreshAnalysis,130);};
["#filter-condition","#filter-split","#filter-group"].forEach(s=>$(s).onchange=refreshAnalysis);
async function refreshAnalysis(){
  const id=++state.request;
  if(!state.run?.rows?.length){renderMetrics(null);renderTable();return;}
  try{
    const result=await api("/api/analyze",{rows:state.run.rows,threshold:Number($("#threshold").value),condition:$("#filter-condition").value,split:$("#filter-split").value,group:$("#filter-group").value});
    if(id!==state.request)return;state.analysis=result;renderMetrics(result);renderTable();
    const frozen=state.run.threshold??state.status.threshold;
    $("#threshold-note").textContent=Math.abs(result.threshold-frozen)<1e-10?"当前使用记录的基准阈值。分数未校准；覆盖率曲线仅为探索性诊断。":`探索阈值 ${fmt(result.threshold,5)}（基准 ${fmt(frozen,5)}）。原始预测不变，不得在测试集上选择部署阈值。`;
  }catch(e){toast(e.message);}
}
function metricTable(target,rows,key){
  if(!rows?.length){target.replaceChildren(el("div","暂无数据","empty"));return;}
  const table=el("table"),head=el("tr");[key==="group"?"来源 / 生成器":"条件","标注样本","AUROC","FPR","TPR","ECE"].forEach(t=>head.append(el("th",t)));table.append(head);
  rows.forEach(r=>{const tr=el("tr");[state.status.conditions[r[key]]||r[key],r.labeled,fmt(r.auroc),pct(r.fpr),pct(r.tpr),fmt(r.ece)].forEach(t=>tr.append(el("td",String(t))));table.append(tr);});target.replaceChildren(table);
}
function chart(target,points,{diagonal=false,label="图表"}={}){
  target.replaceChildren();if(!points?.length){target.append(el("div","需要相应标签和足够的预测结果","empty"));return;}
  const ns="http://www.w3.org/2000/svg",svg=document.createElementNS(ns,"svg");svg.setAttribute("viewBox","0 0 420 230");svg.setAttribute("role","img");svg.setAttribute("aria-label",label);
  function part(tag,attrs,text){const n=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;svg.append(n);return n;}
  const x=v=>40+v*355,y=v=>200-v*180;
  for(let t=0;t<=1.001;t+=.25){part("line",{x1:40,y1:y(t),x2:395,y2:y(t),class:"grid"});part("text",{x:27,y:y(t)+4,"text-anchor":"end"},t.toFixed(2));part("text",{x:x(t),y:220,"text-anchor":"middle"},t.toFixed(2));}
  if(diagonal)part("path",{d:`M40 200L395 20`,class:"diagonal"});
  part("path",{d:points.map((p,i)=>`${i?"L":"M"}${x(p[0])} ${y(p[1])}`).join(" "),class:"data"});
  if(points.length<=15)points.forEach(p=>{const c=part("circle",{cx:x(p[0]),cy:y(p[1]),r:4});const t=document.createElementNS(ns,"title");t.textContent=`${fmt(p[0])}, ${fmt(p[1])}`;c.append(t);});
  target.append(svg);
}
function renderMetrics(a){
  const m=a?.metrics;
  const cards=[["AUROC",fmt(m?.auroc),"区分能力 / 越高越好"],["误报率 FPR",pct(m?.fpr),"真实图片误判为 AI"],["检出率 TPR",pct(m?.tpr),"AI 图片正确检出"],["ECE",fmt(m?.ece),"10 bins / 原始分数诊断"],["Brier score",fmt(m?.brier),"原始分数的均方误差"],["已标注样本",m?.labeled??"—",`当前选择共 ${m?.n??0} 条`]];
  $("#metric-cards").replaceChildren(...cards.map(([title,value,note])=>{const n=el("div",undefined,"metric");n.append(el("span",title),el("strong",String(value)),el("small",note));return n;}));
  chart($("#roc-chart"),m?.roc,{diagonal:true,label:"ROC：横轴误报率，纵轴检出率"});chart($("#reliability-chart"),m?.reliability.filter(r=>r.n).map(r=>[r.score,r.frequency]),{diagonal:true,label:"可靠性：平均分数与实际 AI 比例"});chart($("#selective-chart"),m?.selective.map(r=>[r.coverage,r.error]),{label:"覆盖率与错误率"});
  const matrix=el("div",undefined,"matrix");[["tn","真实 → 真实"],["fp","真实 → AI / 误报"],["fn","AI → 真实 / 漏检"],["tp","AI → AI"]].forEach(([k,title])=>{const box=el("div",undefined,["fp","fn"].includes(k)?"error":"");box.append(el("span",title),el("strong",String(m?.confusion[k]??"—")));matrix.append(box);});$("#confusion").replaceChildren(matrix);
  metricTable($("#condition-table"),a?.conditions,"condition");metricTable($("#groups-table"),a?.groups,"group");
}
function visibleRows(){
  const query=$("#search").value.toLowerCase(),errors=$("#only-errors").checked,threshold=Number($("#threshold").value);
  return (state.run?.rows||[]).filter(r=>(r.condition||"clean")===$("#filter-condition").value&&(r.split||"test")===$("#filter-split").value&&(!$("#filter-group").value||(r.group||"未分组")===$("#filter-group").value)&&(`${r.filename||r.sample_id} ${r.group}`).toLowerCase().includes(query)&&(!errors||(r.label!==null&&r.label!==undefined&&(r.model_score>threshold)!==!!Number(r.label))));
}
function renderTable(){
  const rows=visibleRows(),table=el("table"),header=el("tr");["文件 / 样本","来源","真实标签","Model score","当前判定","状态"].forEach(t=>header.append(el("th",t)));table.append(header);
  rows.slice(0,500).forEach(r=>{const tr=el("tr"),prediction=r.model_score>Number($("#threshold").value)?1:0,labeled=r.label!==null&&r.label!==undefined;[r.filename||r.sample_id,r.group||"未分组",labeled?(Number(r.label)?"AI":"真实"):"未标注",fmt(r.model_score,5),prediction?"AI":"真实",!labeled?"待核验":prediction===Number(r.label)?"正确":"错误"].forEach((v,i)=>tr.append(el("td",v,i===5&&labeled&&prediction!==Number(r.label)?"bad":"")));table.append(tr);});
  $("#predictions").replaceChildren(table,el("p",`符合筛选 ${rows.length} 条；界面最多显示 500 条，CSV 导出全部当前筛选记录。`,"small muted"));
}
$("#search").oninput=renderTable;$("#only-errors").onchange=renderTable;
function renderSingle(){
  const rows=(state.run?.rows||[]).filter(r=>r.condition==="clean").slice(0,12);$("#single-results").hidden=!rows.length;
  $("#result-cards").replaceChildren(...rows.map(r=>{const box=el("div",undefined,"result-item"),line=el("div",undefined,"score-line"),threshold=state.run.threshold??state.status.threshold;box.append(el("strong",r.filename||r.sample_id));line.append(el("b",fmt(r.model_score,4)),el("span",r.model_score>threshold?"AI 生成":"真实图片",`pill ${r.model_score>threshold?"":"real"}`));box.append(line);
    const track=el("div",undefined,"score-track"),fill=el("i"); // width set through CSSOM, never untrusted HTML
    fill.style.width=`${r.model_score*100}%`;track.append(fill);box.append(track,el("p",`阈值 ${fmt(threshold,5)} · 未校准模型分数`));if(r.reference_check&&!r.reference_check.score_match)box.append(el("p",`参考分数偏差 ${fmt(r.reference_check.absolute_error,5)}，超出容差；标签${r.reference_check.label_match?'一致':'不一致'}。`));return box;}));
}
function renderRecord(){
  const r=state.run;if(!r)return;
  const details=[["实验 ID",r.id||"external"],["结果来源",r.source==="demo"?"教学示例（非实验）":r.source==="live"?"真实模型推理":"外部导入"],["状态",r.status||"imported"],["模型版本",r.model_version||r.rows?.[0]?.model_version||"unspecified"],["基准阈值",fmt(r.threshold??state.status.threshold,8)],["模型 SHA256",r.model_sha256||"未提供"],["创建时间",r.created_at||"未提供"],["随机种子",r.seed??"未提供"],["记录数",r.rows?.length||0],["错误数",r.errors?.length||0]];
  $("#run-details").replaceChildren(...details.flatMap(([k,v])=>[el("dt",k),el("dd",String(v))]));
  if(r.errors?.length){$("#run-details").append(el("dt","错误详情"),el("dd",r.errors.map(e=>e.error).join("\n")));}
  if(r.reference_checks?.length){$("#run-details").append(el("dt","参考样例核验"),el("dd",r.reference_checks.map(c=>`${c.filename}: 标签${c.label_match?'一致':'不一致'}；分数${c.score_match?'通过':'超容差'}（实际 ${fmt(c.observed_score,6)} / 基准 ${fmt(c.expected_score,6)} / 容差 ${c.tolerance}）`).join('\n')));}
  $("#history").replaceChildren(...state.history.map(run=>{const n=el("div",undefined,"history-item"),d=el("div",run.id||"external");d.append(el("small",`${run.source} · ${run.rows?.length||0} 条 · ${run.created_at||""}`));const b=el("button","打开记录 →","text-button");b.onclick=()=>{setRun(run,false);tab("analysis");};n.append(d,b);return n;}));
}
async function download(name,text,type="text/plain;charset=utf-8"){
  try{const result=await api("/api/export",{name,content:text});const link=el("a");link.href=result.url;link.download=name;document.body.append(link);link.click();link.remove();toast(`已保存到本地：${result.path}\n同时已请求浏览器下载。`);}catch(e){toast(`导出失败：${e.message}`);}
}
function requireRun(){if(!state.run){toast("还没有可导出的实验记录。");return false;}return true;}
$("#export-json").onclick=()=>{if(requireRun())download(`detection-lab-${state.run.id||"import"}.json`,JSON.stringify({...state.run,analysis:state.analysis},null,2),"application/json");};
function csvCell(v){let s=String(v??"");if(/^[=+@\-\t\r]/.test(s))s="'"+s;return `"${s.replaceAll('"','""')}"`;}
$("#export-csv").onclick=()=>{if(!requireRun())return;const fields=["sample_id","filename","label","group","condition","split","model_score","model_version"];const records=visibleRows();download("predictions.csv","\ufeff"+[fields.join(","),...records.map(r=>fields.map(k=>csvCell(r[k])).join(","))].join("\r\n"),"text/csv;charset=utf-8");};
$("#export-report").onclick=()=>{
  if(!requireRun())return;const a=state.analysis,m=a?.metrics;if(!m){toast("需要有效预测记录才能生成报告。");return;}
  download("evaluation-report.md",`# Detection Lab evaluation\n\n- Source: ${state.run.source}\n- Model: ${state.run.model_version||"unspecified"}\n- Run: ${state.run.id}\n- Condition: ${a.condition}\n- Split: ${a.split}\n- Group: ${$("#filter-group").value||"all"}\n- Frozen/baseline threshold: ${state.run.threshold??state.status.threshold}\n- Exploratory threshold: ${a.threshold}\n- Labeled samples: ${m.labeled}\n\n| Metric | Value |\n|---|---:|\n| AUROC | ${fmt(m.auroc)} |\n| FPR | ${pct(m.fpr)} |\n| TPR | ${pct(m.tpr)} |\n| ECE (10 equal-width bins) | ${fmt(m.ece)} |\n| Brier | ${fmt(m.brier)} |\n\n## Interpretation limits\n\n${a.warnings.map(w=>"- "+w).join("\n")}\n- Teaching examples are not experimental evidence. Imported predictions have not been independently verified.\n- No calibration model is fitted. No deployment threshold is selected here.\n- No confidence intervals are computed; small samples are descriptive only.\n`);
};
const template="sample_id,filename,label,group,condition,split,model_score,model_version\nimage-001,photo.jpg,real,ImageNet,clean,test,0.24,your-model-version\nimage-002,generated.png,ai,BigGAN,clean,test,0.93,your-model-version\n";
$("#download-template").onclick=()=>download("prediction-template.csv",template,"text/csv");
function parseCSV(text){
  const rows=[];let row=[],field="",quoted=false;text=text.replace(/^\uFEFF/,"");
  for(let i=0;i<text.length;i++){const c=text[i];if(c==='"'){if(quoted&&text[i+1]==='"'){field+='"';i++;}else quoted=!quoted;}else if(c===","&&!quoted){row.push(field);field="";}else if((c==="\n"||c==="\r")&&!quoted){if(c==="\r"&&text[i+1]==="\n")i++;row.push(field);if(row.some(x=>x!==""))rows.push(row);row=[];field="";}else field+=c;}
  if(quoted)throw new Error("CSV 引号未闭合");if(field||row.length){row.push(field);rows.push(row);}const header=rows.shift()?.map(s=>s.trim());if(!header?.includes("model_score")||!header.includes("sample_id"))throw new Error("CSV 需要 sample_id 和 model_score 列");return rows.map(r=>Object.fromEntries(header.map((k,i)=>[k,r[i]??""])));
}
$("#import").onchange=async e=>{
  const file=e.target.files[0];if(!file)return;
  try{
    if(file.size>30*1024*1024)throw new Error("导入文件超过 30 MB");
    const content=await file.text(),parsed=file.name.toLowerCase().endsWith(".csv")?{rows:parseCSV(content)}:JSON.parse(content),original=Array.isArray(parsed)?{rows:parsed}:parsed;
    if(!Array.isArray(original.rows))throw new Error("JSON 需要 rows 数组");
    if(original.rows.some(r=>r.model_score===""||r.model_score===null||r.model_score===undefined))throw new Error("每行必须提供 model_score，空值不能作为零分");
    const rows=(original.rows||[]).map((r,i)=>({...r,sample_id:String(r.sample_id||`row-${i+1}`),model_score:Number(r.model_score),label:r.label===null||r.label===undefined||["","unknown"].includes(String(r.label).toLowerCase())?null:["real","0"].includes(String(r.label).toLowerCase())?0:["ai","fake","1"].includes(String(r.label).toLowerCase())?1:r.label,condition:r.condition||"clean",split:r.split||"test",group:r.group||"未分组",model_version:r.model_version||original.model_version||"unspecified"}));
    const threshold=original.threshold??state.status.threshold;
    await api("/api/analyze",{rows,threshold,condition:rows[0]?.condition||"clean",split:rows[0]?.split||"test"});
    setRun({...original,rows,threshold,source:original.source==="demo"?"demo":"imported",id:original.id||`import-${Date.now()}`,model_version:rows[0]?.model_version,created_at:original.created_at||new Date().toISOString(),status:"imported"});tab("analysis");toast("导入成功。结果来源保留为外部导入，未重新执行模型。");
  }catch(error){toast(error.message);}finally{e.target.value="";}
};
$("#demo").onclick=()=>{
  const rows=[];
  for(let i=0;i<80;i++)for(const condition of ["clean","jpeg70","blur15"]){const label=i%2,base=label?0.68+((i*13)%31)/100:0.13+((i*17)%67)/100,shift=condition==="jpeg70"?-0.04:condition==="blur15"?-0.10:0;rows.push({sample_id:`teaching-${i}`,filename:`example_${String(i+1).padStart(3,"0")}.png`,label,group:i%4<2?"教学分组 A":"教学分组 B",condition,split:"test",model_score:Math.max(0,Math.min(1,base+shift)),model_version:"TEACHING-ONLY-NOT-A-MODEL"});}
  setRun({id:`teaching-${Date.now()}`,source:"demo",model_version:"TEACHING-ONLY-NOT-A-MODEL",rows,threshold:state.status.threshold,created_at:new Date().toISOString(),status:"synthetic-example"});toast("已加载人工构造的教学数据，非真实模型结果。");
};
$("#environment").onclick=()=>$("#env-dialog").showModal();$("#close-env").onclick=()=>$("#env-dialog").close();
async function init(){
  try{
    state.status=await api("/api/status");const s=state.status;$("#frozen-number").textContent=fmt(s.threshold,5);
    const ready=Object.values(s.dependencies).every(Boolean)&&Object.values(s.cached_weights).every(Boolean);$("#env-dot").classList.toggle("amber",!ready);
    Object.entries(s.conditions).forEach(([value,label])=>{const o=el("option",label);o.value=value;$("#preview-condition").append(o);if(value!=="clean"){const n=el("label",undefined,"condition-option"),check=el("input");check.type="checkbox";check.className="condition-check";check.value=value;check.checked=["jpeg70","resize50","blur15","noise05"].includes(value);n.append(check,el("span",label));$("#condition-options").append(n);}});
    $("#preview-condition").value="jpeg70";
    const info=[["运行设备",s.device],["冻结模型",s.model_version],...Object.entries(s.dependencies).map(([k,v])=>[k,v?"已安装":"缺失"]),...Object.entries(s.cached_weights).map(([k,v])=>[k,v?"权重缓存已发现":"未发现权重"]),["允许下载",s.allow_download?"是":"否"],["结果目录",s.output_directory]];
    $("#env-content").replaceChildren(...info.map(([k,v])=>{const n=el("div",undefined,"env-row");n.append(el("span",k),el("span",v));return n;}));
    renderMetrics(null);
    if(!ready){$("#preview-tip").textContent="尚未发现模型权重。可以预览退化、导入结果；真实推理需要本地权重。";}
  }catch(e){toast(`本地服务未连接：${e.message}`);}
}
init();
