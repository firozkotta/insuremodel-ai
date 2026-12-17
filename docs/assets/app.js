"use strict";
const $=id=>document.getElementById(id);
const esc=x=>String(x??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fmt=(n,d=0)=>Number(n).toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d});
const rate=n=>fmt(n,3), pct=n=>fmt(n*100,1)+"%", dev=n=>fmt(n,4);
const pageNames={loss:"Severity & loss",explain:"SHAP comparison",overview:"Overview",experiments:"Experiments",review:"Model editor",cohorts:"Subgroup audit",monitoring:"Monitoring",governance:"Governance",assistant:"Evidence assistant"};
let report, ledger=[], featureIndex=0, candidateCounter=0;
const storageKey="insuremodel-ledger-v1";
function displayPage(){
  const requested=location.hash.slice(1), page=Object.hasOwn(pageNames,requested)?requested:"overview";
  document.querySelectorAll(".page").forEach(el=>el.classList.toggle("active",el.id===page));
  document.querySelectorAll("[data-nav]").forEach(el=>{const yes=el.dataset.nav===page;el.classList.toggle("active",yes);if(yes)el.setAttribute("aria-current","page");else el.removeAttribute("aria-current")});
  $("pageTitle").textContent=pageNames[page]; if(requested)window.scrollTo({top:0,behavior:"instant"});
}
window.addEventListener("hashchange",displayPage);
function download(obj,name){const blob=new Blob([JSON.stringify(obj,null,2)+"\n"],{type:"application/json"});const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
function metric(title,value,note){return '<div class="metric"><span>'+esc(title)+'</span><b>'+esc(value)+'</b><small>'+esc(note)+'</small></div>'}
function detail(label,value){return '<div class="detail"><span>'+esc(label)+'</span><strong>'+esc(value)+'</strong></div>'}
function leader(){return report.models.find(x=>x.id===report.validation_champion)}
function reviewer(){return report.models.find(x=>x.id===report.review_model)}
function bars(rows,mode="rate"){
  const maximum=Math.max(...rows.flatMap(x=>[x.actual_rate,x.predicted_rate]),.000001);
  return rows.map(x=>'<div class="double-row"><div>'+esc(x.group)+'</div><div class="double-bars"><div class="double-track"><div class="double-fill teal" style="width:'+100*x.actual_rate/maximum+'%"></div></div><div class="double-track"><div class="double-fill blue" style="width:'+100*x.predicted_rate/maximum+'%"></div></div></div><div class="double-values">'+rate(x.actual_rate)+' / '+rate(x.predicted_rate)+'</div></div>').join("");
}
function loadLedger(){
  try{const raw=JSON.parse(localStorage.getItem(storageKey)||"[]");ledger=Array.isArray(raw)?raw.filter(x=>x&&typeof x.id==="string"&&x.run_id===report.run_id):[]}catch{ledger=[]}
}
function persist(){try{localStorage.setItem(storageKey,JSON.stringify(ledger))}catch{$("stageStatus").textContent="Browser storage unavailable; export the ledger to keep your review records."} renderLedger()}
function init(){
  const ds=report.dataset, best=leader(), gam=reviewer();
  $("heroDataset").textContent=fmt(ds.valid_rows);
  $("heroRun").textContent=report.run_id;
  $("overviewMetrics").innerHTML=metric("Policies analyzed",fmt(ds.valid_rows),fmt(ds.exposure_years)+" policy-years")+metric("Holdout policies",fmt(report.split.test),"Kept separate from training")+metric("Best validation deviance",dev(best.validation.poisson_deviance),best.name)+metric("Review model holdout O/E",fmt(gam.test.observed_expected,3),"1.000 = aggregate balance");
  const max=Math.max(...report.models.map(x=>x.validation.poisson_deviance));
  $("leaderboard").innerHTML=report.models.map((m,i)=>'<div class="bar-row"><span class="label">'+esc(m.name)+'</span><div class="bar-track"><div class="bar-fill '+(i===0?'best':'')+'" style="width:'+m.validation.poisson_deviance/max*100+'%"></div></div><span class="bar-value">'+dev(m.validation.poisson_deviance)+'</span></div>').join("")+'<p class="footnote">Axis starts at zero. Validation deviance ranks the benchmark models; the editable GAM is a separate review candidate.</p>';
  $("calibrationMini").innerHTML='<div class="legend"><span><i class="swatch teal"></i>Observed</span><span><i class="swatch blue"></i>Predicted</span></div>'+bars(report.calibration);
  $("flowData").textContent=fmt(ds.valid_rows)+" valid records";
  $("flowModels").textContent=report.models.length+" fitted approaches";
  $("experimentMetrics").innerHTML=metric("Training",fmt(report.split.train),"60% of valid policies")+metric("Validation",fmt(report.split.validation),"Model comparisons and editing")+metric("Holdout",fmt(report.split.test),"Final benchmark only")+metric("Observed claim rate",rate(best.test.actual_rate),"Claims per policy-year");
  $("rankingLabel").textContent=best.name+" leads";
  $("modelsTable").querySelector("tbody").innerHTML=report.models.map(m=>'<tr><td><b>'+esc(m.name)+'</b>'+(m.id===best.id?' <span class="best-text">· best</span>':'')+'</td><td>'+dev(m.validation.poisson_deviance)+'</td><td>'+dev(m.test.poisson_deviance)+'</td><td>'+rate(m.test.weighted_mae)+'</td><td>'+fmt(m.test.observed_expected,3)+'</td><td>'+(m.id===report.review_model?'<a href="#review">Editable →</a>':'Benchmark')+'</td></tr>').join("");
  $("dataDetails").innerHTML=detail("Source",ds.name)+detail("Dataset ID","OpenML "+ds.openml_id)+detail("Raw policies",fmt(ds.raw_rows))+detail("Excluded invalid",fmt(ds.invalid_rows))+detail("Duplicate policy rows",fmt(ds.duplicate_policy_rows))+detail("Recorded claims",fmt(ds.claim_count))+detail("Claim-positive policies",fmt(ds.nonzero_claim_policies))+detail("Exposure",fmt(ds.exposure_years,1)+" years")+'<p class="footnote"><a href="'+esc(ds.url)+'" target="_blank" rel="noopener">Source dataset ↗</a> · '+esc(ds.attribution)+'</p>';
  const names={VehPower:"Vehicle power",VehAge:"Vehicle age",BonusMalus:"Prior bonus/malus",VehBrand:"Vehicle brand",VehGas:"Fuel type",DrivAge:"Driver age",Region:"Region",Area:"Area",Density:"Population density"};
  $("featureDetails").innerHTML='<p class="sub">Model inputs</p><div class="chips">'+report.model_features.map(x=>'<span class="chip">'+esc(names[x]||x)+'</span>').join("")+'</div><p class="sub">Audit-only attributes</p><div class="chips">'+report.audit_only_features.map(x=>'<span class="chip audit">'+esc(names[x]||x)+'</span>').join("")+'</div>';
  $("featureSelect").replaceChildren(...report.review_terms.map((x,i)=>new Option(x.label,String(i))));
  $("cohortSelect").replaceChildren(...Object.keys(report.cohorts).map(x=>new Option(x,x)));
  if(report.loss&&report.shap){renderLoss();renderShap()}else{
    for(const id of ["loss","explain"])$(id).textContent="This frequency-only run has no linked severity or SHAP analysis."
  }
  detectDevice();loadLedger();renderReview();renderCohorts();renderMonitoring();renderLedger();renderEvidence();
  $("content").hidden=false;$("loadState").hidden=true;displayPage();
}
function getTerm(){return report.review_terms[Number($("featureSelect").value)]}
function getCell(){return getTerm().bins[Number($("binSelect").value)]}
function renderReview(resetBin=true){
  const term=getTerm();
  if(resetBin){$("binSelect").replaceChildren(...term.bins.map((c,i)=>new Option(c.bin,String(i))));$("adjust").value="0"}
  const iSelected=Number($("binSelect").value);
  const maxLog=Math.max(.1,...term.bins.map(c=>Math.abs(Math.log(c.rate_factor))))*1.08;
  $("effectChart").innerHTML=term.bins.map((c,i)=>{const l=Math.log(c.rate_factor),width=Math.abs(l)/maxLog*50,left=l<0?50-width:50;return '<button class="effect-bin '+(i===iSelected?'selected':'')+'" type="button" data-bin="'+i+'" aria-pressed="'+(i===iSelected)+'"><span>'+esc(c.bin)+'</span><span class="factor-track"><span class="factor-fill '+(l<0?'negative':'')+'" style="width:'+width+'%;left:'+left+'%"></span></span><b>'+fmt(c.rate_factor,2)+'×</b></button>'}).join("");
  updateImpact();
}
function preview(){
 const c=getCell(),b=report.review_base,d=Number($("adjust").value),change=c.expected_claims*Math.expm1(d),newExpected=b.expected_claims+change;
 const newDev=b.poisson_deviance+2*(change-c.observed_claims*d)/b.exposure_years;
 const newOE=b.actual_claims/newExpected;
 return {delta:d,factor:Math.exp(d),poisson_deviance:newDev,expected_claims:newExpected,predicted_rate:newExpected/b.exposure_years,observed_expected:newOE,pass:newDev<=b.poisson_deviance*1.01&&newOE>=.95&&newOE<=1.05};
}
function updateImpact(){
 const c=getCell(),b=report.review_base,p=preview();
 $("adjustValue").textContent=(p.delta>0?"+":"")+fmt(p.delta,2)+" ("+fmt(p.factor,2)+"× rate)";
 $("affected").textContent=fmt(c.rows)+" validation policies in this bin · "+fmt(c.exposure_years,1)+" policy-years";
 $("impactTable").innerHTML='<div class="scroll-table"><table><thead><tr><th>Validation metric</th><th>Original</th><th>Scenario</th></tr></thead><tbody><tr><td>Poisson deviance</td><td>'+dev(b.poisson_deviance)+'</td><td>'+dev(p.poisson_deviance)+'</td></tr><tr><td>Expected claims</td><td>'+fmt(b.expected_claims,1)+'</td><td>'+fmt(p.expected_claims,1)+'</td></tr><tr><td>O/E</td><td>'+fmt(b.observed_expected,3)+'</td><td>'+fmt(p.observed_expected,3)+'</td></tr></tbody></table></div><p class="footnote"><strong>'+ (p.pass?"Pass":"Fail") +'</strong> · illustrative gates: ≤1% relative deviance increase and aggregate O/E within 0.95–1.05. A pass is not deployment approval.</p>';
 $("stageEdit").disabled=Math.abs(p.delta)<1e-8;
}
function renderCohorts(){
 const rows=report.cohorts[$("cohortSelect").value];
 $("cohortChart").innerHTML=bars(rows);
 $("cohortTable").querySelector("tbody").innerHTML=rows.map(x=>'<tr><td>'+esc(x.group)+(x.low_claim_count?' <span title="Fewer than 30 claims">†</span>':'')+'</td><td>'+fmt(x.rows)+'</td><td>'+rate(x.actual_rate)+'</td><td>'+rate(x.predicted_rate)+'</td><td>'+fmt(x.observed_expected,2)+'</td></tr>').join("");
}
function renderMonitoring(){
 const m=report.monitoring;
 $("monitorMetrics").innerHTML=metric("Holdout PSI",fmt(m.holdout_psi,4),"Train vs random holdout")+metric("Stress PSI",fmt(m.stress_psi,4),"Reweighted older vehicles")+metric("Score bands",fmt(m.bands.length),"Fixed reference quantiles")+metric("Live telemetry","Not connected","Research benchmark only");
 const max=Math.max(...m.reference,...m.holdout,...m.stress,.001);
 $("monitorChart").innerHTML=m.bands.map((label,i)=>'<div class="double-row" style="grid-template-columns:80px 1fr 145px;"><span>'+esc(label)+'</span><div class="double-bars">'+["reference","holdout","stress"].map((k,j)=>'<div class="double-track"><div class="double-fill '+["blue","teal","orange"][j]+'" style="width:'+100*m[k][i]/max+'%"></div></div>').join("")+'</div><div class="double-values">'+[m.reference,m.holdout,m.stress].map(a=>pct(a[i])).join(" / ")+'</div></div>').join("");
}
function renderEvidence(){
 const statuses=[["Data quality checks","Valid policy IDs. Rows are filtered by documented checks.",true],["Reproducible model training",report.models.length+" fitted benchmark approaches.",true],["Holdout model evaluation","Poisson deviance, calibration and O/E recorded.",true],["Subgroup diagnostics","Age and region are audit-only; fairness not certified.",true],["Independent candidate revalidation","Required for each proposed edit; not performed in this static prototype.",false],["Production release","Out of scope for this research project.",false]];
 $("gates").innerHTML=statuses.map(x=>'<div class="gate"><span class="gate-mark '+(x[2]?'':'pending')+'">'+(x[2]?'✓':'·')+'</span><div><strong>'+esc(x[0])+'</strong><small>'+esc(x[1])+'</small></div></div>').join("");
 $("versionInfo").innerHTML=detail("Run ID",report.run_id)+detail("Generated",new Date(report.generated_at).toISOString().slice(0,16).replace("T"," ")+" UTC")+detail("Dataset","OpenML 41214")+detail("Data hash",report.dataset.canonical_row_hash.slice(0,16)+"…")+detail("Review model",reviewer().name)+detail("Evidence type","Aggregate JSON")+ '<p class="footnote"><a href="assets/results.json" target="_blank">Read full benchmark evidence ↗</a></p>';
}
function renderLedger(){
 $("queueCount").textContent=ledger.filter(x=>x.status==="Staged").length;
 if(!ledger.length){$("ledger").innerHTML='<div class="empty">No reviews staged for this model version. <a href="#review">Open the model editor</a> to create a candidate.</div>';return}
 $("ledger").innerHTML=ledger.slice().reverse().map(x=>'<div class="entry"><div class="entry-header"><strong>'+esc(x.feature_label)+' · '+esc(x.bin)+' · '+fmt(x.delta,2)+' log-rate</strong><span class="status-pill '+(x.status==="Recommend revalidation"?"approved":x.status==="Rejected"?"rejected":"")+'">'+esc(x.status)+'</span></div><p>'+esc(x.reason)+'</p><p>Validation deviance: '+dev(x.preview.poisson_deviance)+' · O/E: '+fmt(x.preview.observed_expected,3)+' · '+(x.preview.pass?"passes illustrative gates":"fails illustrative gates")+'</p><p class="footnote">Created '+esc(x.created_at)+' · '+esc(x.id)+'</p>'+(x.status==="Staged"?'<div class="field-row"><input type="text" maxlength="100" aria-label="Reviewer name" placeholder="Reviewer name" data-reviewer="'+esc(x.id)+'"><button class="outline" data-decision="Rejected" data-id="'+esc(x.id)+'">Reject</button><button class="button" '+(x.preview.pass?'':'disabled')+' data-decision="Recommend revalidation" data-id="'+esc(x.id)+'">Recommend revalidation</button></div>':'<p><strong>Reviewer:</strong> '+esc(x.reviewer)+' · '+esc(x.decided_at)+'</p>')+'</div>').join("");
}
function stage(){
 const reason=$("reason").value.trim(),p=preview();
 if(!reason){$("stageStatus").textContent="Enter a rationale before staging a candidate.";return}
 if(Math.abs(p.delta)<1e-8){$("stageStatus").textContent="Choose a non-zero adjustment.";return}
 const term=getTerm(),c=getCell(),id=globalThis.crypto?.randomUUID?.()||"review-"+Date.now()+"-"+(++candidateCounter);
 ledger.push({id,run_id:report.run_id,status:"Staged",created_at:new Date().toISOString(),feature:term.feature,feature_label:term.label,bin:c.bin,delta:p.delta,reason,preview:p});
 persist();$("stageStatus").textContent="Candidate staged in the local governance ledger. Not deployed."; $("reason").value="";
}
function offlineAnswer(question){
 const q=question.toLowerCase(),best=leader(),g=reviewer();
 if(report.loss && /loss|severity|gamma/.test(q))return lossSummary();
 if(report.shap && /shap|importance/.test(q))return shapSummary();
 if(/limit|fair|bias|deploy|govern|safe|approval/.test(q)){return "This is a research prototype, not a production underwriting or claims engine. "+report.limits.join("\n• ").replace(/^/,"• ")+"\n\nThe current review gate requires independent candidate revalidation; a local approval is not an operational authorization."}
 if(/calibr|group|age|region|observed|expected/.test(q)){const groups=report.cohorts["Driver age (audit only)"],largest=groups.reduce((a,b)=>Math.abs(1-a.observed_expected)>Math.abs(1-b.observed_expected)?a:b);return "The additive GAM holdout O/E is "+fmt(g.test.observed_expected,3)+" (observed/expected claims). The observed rate is "+rate(g.test.actual_rate)+" versus predicted "+rate(g.test.predicted_rate)+" claims per policy-year.\n\nAmong reported age groups the largest absolute O/E departure from 1.0 is "+largest.group+" (O/E "+fmt(largest.observed_expected,2)+", "+fmt(largest.claims)+" claims). Use uncertainty and cohort size when interpreting this. Calibration is not a finding of legal fairness."}
 if(/edit|scenario|factor/.test(q)){return "The reviewable model is a binned Poisson generalized additive model. A single bin's log-rate is adjusted while all original predictions outside that bin remain unchanged. Aggregate validation Poisson deviance and O/E are recomputed exactly. A candidate is staged with rationale for independent revalidation; the holdout is not interactively edited."}
 if(/drift|monitor|stress|psi/.test(q)){return "The reference-versus-holdout PSI is "+fmt(report.monitoring.holdout_psi,4)+". Simulated reweighting of older vehicles gives PSI "+fmt(report.monitoring.stress_psi,4)+". These are non-temporal diagnostics, not actual live model drift."}
 if(/best|model|perform|deviance|benchmark/.test(q)){return best.name+" leads on validation Poisson deviance ("+dev(best.validation.poisson_deviance)+"). Its holdout deviance is "+dev(best.test.poisson_deviance)+". The reviewable additive GAM has holdout deviance "+dev(g.test.poisson_deviance)+". Model ranking and model interpretability are separate criteria. The test set is reserved for final reporting."}
 return "I can summarize the verified benchmark, model comparison, calibration, subgroup diagnostics, model editing, simulated monitoring and governance limitations. Try a question in one of those areas. No policy-level predictions or advice are available.";
}
async function ask(q){
 const answer=$("assistantAnswer");answer.replaceChildren();const h=document.createElement("h2");h.textContent=q;answer.append(h);
 const p=document.createElement("p");p.textContent="Analyzing the aggregate report…";answer.append(p);
 if(new URLSearchParams(location.search).get("assistant")==="local"){
   try{const response=await fetch("/api/explain",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question:q})});if(!response.ok)throw Error("Optional LLM service not available");const result=await response.json();p.textContent=result.answer;$("assistantMode").textContent="Optional local GenAI";$("llmNote").textContent="GenAI output is based on aggregate evidence and may contain errors. Verify it against results.json. No keys or policy records are in the browser."}
   catch{p.textContent=offlineAnswer(q)+"\n\nOptional GenAI endpoint unavailable; showing deterministic evidence summary.";$("assistantMode").textContent="Deterministic fallback";}
 } else {
   const evidence=offlineAnswer(q);
   p.textContent=evidence;$("assistantMode").textContent="Deterministic offline mode";
   if($("useDevice").checked){
     try{const response=await summarize(evidence);if(p.isConnected){p.textContent="Generated summary\n"+response+"\n\nReport evidence\n"+evidence;$("assistantMode").textContent="On-device GenAI"}}
     catch{p.textContent=evidence+"\n\nOn-device generation unavailable. Showing report evidence."}
   }
 }
 const a=document.createElement("a");a.href="assets/results.json";a.textContent="Inspect benchmark evidence ↗";a.className="evidence-link";a.target="_blank";a.rel="noopener";answer.append(a);
}
$("exportReport").addEventListener("click",()=>{if(report)download(report,"insuremodel-"+report.run_id+".json")});
$("exportLedger").addEventListener("click",()=>download({schema_version:1,run_id:report.run_id,exported_at:new Date().toISOString(),warning:"Local advisory ledger; not authenticated or production approval.",reviews:ledger},"insuremodel-review-ledger.json"));
$("featureSelect").addEventListener("change",()=>renderReview(true));
$("binSelect").addEventListener("change",()=>renderReview(false));
$("effectChart").addEventListener("click",e=>{const b=e.target.closest("[data-bin]");if(b){$("binSelect").value=b.dataset.bin;renderReview(false)}});
$("adjust").addEventListener("input",updateImpact);
$("resetEdit").addEventListener("click",()=>{$("adjust").value=0;$("reason").value="";$("stageStatus").textContent="";updateImpact()});
$("stageEdit").addEventListener("click",stage);
$("cohortSelect").addEventListener("change",renderCohorts);
$("ledger").addEventListener("click",e=>{
 const b=e.target.closest("[data-decision]");if(!b||b.disabled)return;
 const entry=ledger.find(x=>x.id===b.dataset.id);if(!entry||entry.status!=="Staged")return;
 const field=b.closest(".entry").querySelector("[data-reviewer]");const name=field.value.trim();if(!name){field.setCustomValidity("Enter a reviewer name.");field.reportValidity();field.setCustomValidity("");return}
 if(b.dataset.decision==="Recommend revalidation"&&!entry.preview.pass)return;
 entry.status=b.dataset.decision;entry.reviewer=name;entry.decided_at=new Date().toISOString();persist();
});
$("quickPrompts").addEventListener("click",e=>{const b=e.target.closest("[data-question]");if(b)ask(b.dataset.question)});
$("questionForm").addEventListener("submit",e=>{e.preventDefault();const q=$("question").value.trim();if(q)ask(q)});
fetch("assets/results.json").then(r=>{if(!r.ok)throw Error("Benchmark report unavailable");return r.json()})
.then(x=>{if(x.schema_version!==1||!Array.isArray(x.models)||!x.models.length)throw Error("Unexpected benchmark schema");report=x;init()})
.catch(e=>{$("loadState").textContent="Unable to load a benchmark report. Run python -m src.train and serve the docs directory. "+e.message;$("loadState").classList.add("error")});

function lossSummary(){
 const l=report.loss;
 return l.selected+" won on validation Gamma deviance. Expected loss was "+fmt(l.expected[l.selected])+" versus "+fmt(l.observed)+" observed in source monetary units ("+pct(l.relative_error)+" signed error). The model expected "+fmt(l.expected_claims,1)+" claims versus "+fmt(l.split_claims[2])+" observed. The implied average amount was "+fmt(l.expected[l.selected]/l.expected_claims)+" versus "+fmt(l.observed_mean)+" observed. Excluding policies with unmatched counts may bias this analysis.";
}
function shapSummary(){
 const s=report.shap;
 return "Mean absolute SHAP measures prediction movement in claims per policy-year. The leading factor in each model was "+Object.entries(s.models).map(([k,m])=>{
 const [name,val]=Object.entries(m.importance).sort((a,b)=>b[1]-a[1])[0];return report.models.find(x=>x.id===k).name+" — "+name+" ("+dev(val)+")"}).join(", ")+". These sample estimates describe predictive associations only.";
}
function renderLoss(){
 const l=report.loss,expected=l.expected[l.selected],diff=l.relative_error;
 $("lossMetrics").innerHTML=metric("Holdout policies",fmt(l.split_policies[2]),fmt(l.exposure)+" policy-years")+metric("Observed claims",fmt(l.split_claims[2]),fmt(l.expected_claims,1)+" expected")+metric("Observed mean severity",fmt(l.observed_mean,2),fmt(expected/l.expected_claims,2)+" implied by model")+metric("Loss estimation error",(diff>=0?"+":"")+pct(diff),diff>0?"Model overestimated loss":"At or below observed loss");
 $("reconciliation").innerHTML=detail("Source claim amounts",fmt(l.source_claims))+detail("Claims without policy match",fmt(l.unmatched_claims))+detail("Policies with inconsistent counts",fmt(l.mismatched_policies))+detail("Claims on inconsistent policies",fmt(l.source_claims-l.unmatched_claims-l.eligible_claims))+detail("Retained policies",fmt(l.eligible_policies))+detail("Retained claims",fmt(l.eligible_claims))+'<a href="https://www.openml.org/d/41215">Open severity dataset ↗</a>';
 $("severityResults").innerHTML='<table><thead><tr><th>Model</th><th>Validation deviance</th><th>Holdout deviance</th><th>Holdout MAE</th><th>Expected loss</th></tr></thead><tbody>'+Object.keys(l.validation).map(k=>'<tr><td>'+esc(k)+(k===l.selected?' <b class="best-text">· selected</b>':'')+'</td><td>'+dev(l.validation[k].gamma_deviance)+'</td><td>'+dev(l.test[k].gamma_deviance)+'</td><td>'+fmt(l.test[k].mae,2)+'</td><td>'+fmt(l.expected[k])+'</td></tr>').join("")+'</tbody></table>';
 $("tail").textContent="The largest claim accounts for "+pct(l.largest_claim_share)+" of observed holdout loss. Both estimates use the same frequency model refitted on reconciled training policies. Amounts use the source dataset’s units.";
 function scenario(){
   const delta=Number($("stress").value)/100,total=expected*(1+delta),scale=Math.max(expected*1.3,l.observed);
   $("stressValue").textContent=pct(delta);
   $("lossBars").innerHTML=[["Observed",l.observed,"teal"],["Model estimate",expected,"blue"],["Scenario",total,"orange"]].map(([label,v,color])=>'<div class="lossrow"><header><span>'+label+'</span><b>'+fmt(v)+'</b></header><div class="bar-track"><i class="'+color+'" style="width:'+100*v/scale+'%"></i></div></div>').join("");
   $("stressNote").textContent="Holding claim frequency fixed, this scenario changes estimated loss by "+fmt(total-expected)+" source units. It leaves the benchmark unchanged.";
 }
 $("stress").oninput=scenario;$("clearStress").onclick=()=>{$("stress").value=0;scenario()};scenario();
}
function renderShap(){
 const s=report.shap,models=Object.entries(s.models),colors=["teal","blue","orange"];
 const max=Math.max(...models.flatMap(([,m])=>Object.values(m.importance)));
 const names=models.map(([k])=>report.models.find(m=>m.id===k).name);
 $("shapLegend").innerHTML=names.map((name,i)=>'<span><i class="swatch '+colors[i]+'"></i>'+esc(name)+'</span>').join("");
 $("shapChart").innerHTML=Object.entries(s.models.boost.importance).sort((a,b)=>b[1]-a[1]).map(([name])=>'<div class="shaprow"><strong>'+esc(name)+'</strong><div>'+models.map(([,m],i)=>'<div class="shapline" aria-label="'+esc(names[i])+'"><div class="bar-track"><i class="'+colors[i]+'" style="width:'+100*m.importance[name]/max+'%"></i></div>'+dev(m.importance[name])+'</div>').join("")+'</div></div>').join("");
 $("shapCaption").textContent="All 32 feature combinations evaluated for "+s.sample+" holdout policies against "+s.background+" training examples. The largest reconstruction error was "+Math.max(...models.map(([,m])=>m.max_residual)).toExponential(2)+".";
}
async function detectDevice(){
 try{if(!location.search.includes("assistant=local") && globalThis.LanguageModel && await LanguageModel.availability()==="available") $("deviceOption").hidden=false}catch{}
}
async function summarize(evidence){
 const session=await LanguageModel.create();
 try{return await session.prompt("Write a short English summary of this benchmark evidence. Preserve all numbers and caveats. Do not give individual recommendations or add information. Evidence: "+evidence)}finally{session.destroy()}
}
