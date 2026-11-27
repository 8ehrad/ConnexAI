const ink='#142E3D',muted='#466472',teal='#087C72',bg='#F8FAF8',rules='#CCD9D9';
function box(s,n,x,y,w,h,fill,geometry='rect',stroke='none',sw=0){return s.shapes.add({name:n,geometry,position:{left:x,top:y,width:w,height:h},fill,line:{fill:stroke,width:sw}});}
function text(s,n,t,x,y,w,h,size=22,bold=false,color=ink,align='left'){const a=box(s,n,x,y,w,h,'none','textbox');a.text=t;a.text.style={typeface:'Arial',fontSize:size,bold,color,alignment:align,verticalAlignment:'middle',insets:{top:0,right:0,bottom:0,left:0},wrap:'wrap'};return a;}
function line(s,n,x,y,w,h,c=rules,width=1){return s.shapes.add({name:n,geometry:'line',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:c,width}});}
function dash(s,n,x,y,w,c){for(let d=0;d<w;d+=13)box(s,n+d,x+d,y,Math.min(7,w-d),1.4,c);}
function page(p,s,title,subtitle,footer){for(const t of [...s.tables.items])p.delete(t.toSnapshot().aid);s.shapes.deleteAll();s.background.fill=bg;text(s,'title',title,55,42,1170,67,41,true);text(s,'subtitle',subtitle,56,118,1168,48,21,false,muted);box(s,'rule',56,178,1168,2,rules);text(s,'footnote',footer,56,662,1168,36,13,false,muted);}
const config={bm25:['BM25 · CPU','#8B705B'],starter_int8:['BGE-small INT8 · CPU','#0B8278'],starter:['Starter BGE-small · CPU','#0D4E79'],'bge-base':['BGE-base · CPU','#6465AC'],hybrid:['BGE-base + BM25 · CPU','#76848B'],qwen:['Qwen3 0.6B · CPU','#A14863'],qwen06_mps:['Qwen3 0.6B · GPU FP16','#694168'],qwen8_q4_metal:['Qwen3 8B · GPU Q4','#167A72'],qwen06_reranker:['Qwen reranker · GPU BF16','#A3851B']};
const signed=(v,k=3)=>(v<0?'−':'+')+Math.abs(v).toFixed(k);
export async function updateMethod({presentation}) {
 const s=presentation.slides.items.length?presentation.slides.getItem(0):presentation.slides.add({width:1280,height:720});
 page(presentation,s,'Evaluation design and validity','Retrieve policy evidence during live calls; compare ranking quality with single-request tail latency.',
 'Intent-disjoint 36/89 split. Matched quality: 76 test IDs; nDCG 74, Recall 68 Jev / 70 GPT. GPT leaves 15 of 125 queries unannotated.');
 const stages=[['Preserve inputs','20 full articles · 125 queries\n42 original + 83 synthetic'],['Judge independently','Jev: 2,500 pairs\nGPT: 2,200 pairs / 110 queries'],['Calibrate settings','36 queries; no encoder training\nRRF and rejection thresholds'],['Evaluate held-out','89 test; 76 judge-matched\nExact search over full articles']];
 for(const [i,[title,body]]of stages.entries()){const x=55+i*302;box(s,'stage-rule-'+i,x,211,263,4,i===3?teal:'#96B8B2');text(s,'stage-'+i,title,x,229,263,39,23,true);text(s,'stage-body-'+i,body,x,284,275,74,19,false,muted);if(i<3)text(s,'arrow-'+i,'→',x+267,230,32,39,25,false,teal,'center');}
 line(s,'middle',56,388,1168,0,rules);
 text(s,'judges-heading','Independent labels; limited human validation',55,407,570,40,25,true);
 text(s,'rubric','0 irrelevant · 1 topical · 2 substantial · 3 sufficient',55,464,560,32,19);
 text(s,'judge-protocol','Jev probabilities → modal grade; 3 human-reviewed pairs.\nGPT is a separate batched annotation set.',55,510,560,58,20);
 text(s,'judge-agreement','Binary agreement: 95.9% overall, 60.4% among\npairs either judge calls relevant. Neither judge is ground truth.',55,584,560,58,20,false,muted);
 text(s,'measurement-heading','Controlled measurement',670,407,548,40,25,true);
 text(s,'measurement','nDCG@5: gains 0, 1, 3, 7. Recall@5: grade ≥2.\n13 configurations: dense, BM25, RRF and optimised paths.\nBatch 1; dense precomputed; reranker scores 20 pairs.\nM4 Pro, 24 GB, 4 CPU threads; 12 warm-up queries.\n3 shuffled passes: 267 test timings per configuration.\n5,000 paired bootstrap draws, grouped by intent.',670,460,552,180,20);
 s.speakerNotes.text='Sources: PLAN.md; data/documents.json, data/queries.json and data/manifest.json; data/judgments/qrels.json; data/judgments/openai_gpt55_batched/protocol.json and qrels_subset.json; comparison/integrated_strong_models/judge_agreement.json; results/strong_models/runtime_manifest.json. Jev frozen qrels retain the three user-authorised human labels. GPT-5.5 snapshot gpt-5.5-2026-04-23 labels 110 queries including 34 calibration and 76 test; 15 missing queries are not imputed. Grade 2 is substantial but incomplete evidence, grade 3 sufficient evidence. nDCG uses exponential grade gains and log2 discounts; zero ideal gain is excluded. Calibration chooses score gates retaining at least 90% of queries with grade >=2 evidence, and original fusion choices; no embedding weights are trained. Request caching preserves provider, input and rubric identities. Only local inference and recorded judge results are used. The original 20 articles and 42 original queries remain byte-preserved in the starter notebook. Original CPU baselines remain separate. All queries are single-turn. Expanded candidate testing followed inspection of earlier held-out results; this is exploratory.';
 await presentation.render({slide:0});return{slides:presentation.slides.items.length};
}
export async function updateCharts({presentation,input}) {
 const s=presentation.slides.getItem(1),e=input.evidence;const by=Object.fromEntries(input.rows.map(r=>[r.model,r]));
 page(presentation,s,'Ranking quality improves; reranking costs seconds','Circle: nDCG@5 · triangle: Recall@5 · dotted horizontal line: 0.90 nDCG target.',
 'Quality: 76 test IDs (nDCG 74; Recall 68/70). Timing: 89 × 3. GPU control: 89/89 top-five rankings unchanged; 271 → 85 ms. Full table in package.');
 const all=input.rows,a=Math.floor(Math.log10(Math.min(...all.map(r=>r.p95_ms)))),b=Math.ceil(Math.log10(Math.max(...all.map(r=>r.p95_ms))));
 for(const [panel,judge,title]of [[0,'jev_frozen','Original Jev labels'],[1,'secondary_llm','GPT-5.5 labels']]){
  const x=panel?490:95,w=290,yt=251,yb=473;const X=v=>x+(Math.log10(v)-a)/(b-a)*w,Y=v=>yb-(v-.65)/.35*(yb-yt);
  text(s,'panel-'+panel,title,x-20,198,w+40,34,23,true);
  for(const v of [.65,.70,.75,.80,.85,.90,.95,1]){line(s,'grid'+panel+v,x,Y(v),w,0,rules);text(s,'y'+panel+v,v.toFixed(2),x-42,Y(v)-10,34,20,13,false,muted,'right');}
  dash(s,'target'+panel,x,Y(.9),w,'#B5673A');
  for(let k=a;k<=b;k++){const v=10**k;line(s,'xtick'+panel+k,X(v),yb,0,4,muted);text(s,'x'+panel+k,v<1?String(v):v.toLocaleString('en-US'),X(v)-28,yb+8,56,21,13,false,muted,'center');}
  for(const metric of ['ndcg','recall']){const key=judge+'_'+metric;const front=all.filter(r=>!all.some(o=>o.p95_ms<=r.p95_ms&&o[key]>=r[key]&&(o.p95_ms<r.p95_ms||o[key]>r[key]))).sort((r,o)=>r.p95_ms-o.p95_ms);
   for(let i=1;i<front.length;i++){const x1=X(front[i-1].p95_ms),y1=Y(front[i-1][key]),dx=X(front[i].p95_ms)-x1,dy=Y(front[i][key])-y1,L=Math.hypot(dx,dy);if(L===0)continue;const piece=(j,n)=>{const z=box(s,`front-${panel}-${metric}-${i}-${j}`,x1+dx*(j+n/2)/L-n/2,y1+dy*(j+n/2)/L-.6,n,1.2,'#96ABA9');z.position.rotation=Math.atan2(dy,dx)*180/Math.PI;};if(metric==='ndcg')piece(0,L);else for(let j=0;j<L;j+=11)piece(j,Math.min(5,L-j));}
  }
  for(const r of [...all].sort((r,o)=>Number(!!config[r.model])-Number(!!config[o.model]))){const focus=!!config[r.model],color=focus?config[r.model][1]:'#BBC5C9',d=focus?9:6,t=focus?11:8;box(s,'ndcg-'+panel+r.model,X(r.p95_ms)-d/2,Y(r[judge+'_ndcg'])-d/2,d,d,color,'ellipse');box(s,'recall-'+panel+r.model,X(r.p95_ms)-t/2,Y(r[judge+'_recall'])-t/2,t,t,bg,'triangle',color,focus?1.6:1.2);}
  text(s,'axis'+panel,'Warm p95 latency (ms, log scale)',x-22,511,w+44,23,15,false,muted,'center');
 }
 for(const [i,[id,[name,color]]]of Object.entries(config).entries()){const x=58+(i%3)*262,y=548+Math.floor(i/3)*22;box(s,'key'+i,x,y+6,7,7,color,'ellipse');text(s,'legend'+i,name,x+14,y,244,20,13.5);}
 box(s,'otherkey',58,620,7,7,'#BBC5C9','ellipse');text(s,'otherlegend','Other dense: MiniLM, BGE-small + prefix, Jina v5, Qwen3 4B',72,614,723,23,13.5,false,muted);
 line(s,'column-divider',818,207,0,441,rules);
 text(s,'table-title','Key profiles · nDCG@5',847,203,377,34,24,true);
 const profiles=[['starter','Starter CPU'],['qwen','0.6B CPU'],['qwen06_mps','0.6B GPU'],['qwen8_q4_metal','8B Q4'],['qwen06_reranker','Reranker']];
 const values=[['Profile','Jev','GPT','p95 ms'],...profiles.map(([id,name])=>[name,by[id].jev_frozen_ndcg.toFixed(4),by[id].secondary_llm_ndcg.toFixed(4),by[id].p95_ms<100?by[id].p95_ms.toFixed(1):Math.round(by[id].p95_ms).toLocaleString('en-US')])];
 const tab=s.tables.add({rows:values.length,columns:4,left:847,top:246,width:377,height:192,columnWidths:[131,76,76,94],values});tab.borders.assign({fill:rules,width:.6,style:'solid'});
 for(let r=0;r<values.length;r++)for(let c=0;c<4;c++){const cell=tab.getCell(r,c);cell.fill=r===0?'#DCEDE8':bg;cell.text.style={typeface:'Arial',fontSize:17.5,color:ink,bold:r===0||r===4,alignment:c?'right':'left',verticalAlignment:'middle',insets:{top:4,bottom:4,left:6,right:6}};}
 const p=e.paired;text(s,'paired',`Reranker − 8B: ${signed(p.estimate)} GPT nDCG\n95% CI [${signed(p.lower95)}, ${signed(p.upper95)}]\n${e.reranker_latency_ratio.toFixed(1)}× p95; gain remains uncertain.`,847,457,377,78,19);
 text(s,'fusion',`RRF − BGE-base: ${signed(e.hybrid.estimate)}\nCI [${signed(e.hybrid.lower95)}, ${signed(e.hybrid.upper95)}] · Jev full test`,847,548,377,43,17.5);
 text(s,'robustness',`8B multilingual: ${e.multilingual.ndcg.toFixed(3)} GPT (n=${e.multilingual.queries}).\nMoving abroad: rank 1 gets GPT grade 0.`,847,602,377,48,17.5);
 const stable=e.ranking_stability;
 s.speakerNotes.text=input.notes+`\nSlide 2 sources: results/integrated/model_summary.csv, reranker_vs_8b_embedding.csv; original results/bootstrap_results.csv; results/integrated/robustness.csv; q039 in results/strong_models/runs/qwen8_q4_metal.json and GPT qrels. All 13 configurations are plotted. Four unlabelled dense variants are grouped in grey; both frontiers use ALL 13 profiles. Solid curve is nDCG and dashed curve Recall. The compact table highlights four decision profiles. CPU FP32, GPU FP16 and GGUF Q4 compare execution configurations, not isolated architecture or quantization effects. No FP16 8B control was measured. The 0.6B control preserves all ${stable.same_top5}/${stable.test_queries} test top-five rankings and changes p95 ${stable.cpu_p95_ms.toFixed(1)}→${stable.gpu_p95_ms.toFixed(1)} ms. GPT reranker nDCG is 0.900836, absolute CI 0.847341–0.940567; Jev is 0.877548. The paired GPT improvement over 8B is 0.022236, CI −0.013601 to +0.059556 (same 74 eligible queries). Full-corpus reranking scores all 20 pairs. Fusion is the original BM25+BGE-base RRF calibrated at constant 5; its paired Jev result uses 87 eligible queries from the original 89-query test scope, explicitly distinct from the matched 76-query graph. It does not establish a gain. Multilingual GPT nDCG uses 4 eligible queries and is descriptive. q039 asks about taking a contract abroad: 8B ranks Switching Between Plans first (GPT grade0), with nDCG@5 0.382. The full query and article evidence remain in the local package.`;
 const d=presentation.slides.getItem(2),eight=by.qwen8_q4_metal;
 page(presentation,d,'Pilot 8B Q4 within budget; strengthen the fallback','A conditional GPU candidate for fresh validation; the primary Jev nDCG target remains unmet.',
 'Illustrative budgets on the M4 Pro. Warm retrieval p95 excludes transcription, answer generation, startup and concurrent serving load.');
 text(d,'recommendation',`8B Q4: ${Math.round(eight.p95_ms)} ms p95 · nDCG@5 ${eight.jev_frozen_ndcg.toFixed(3)} Jev / ${eight.secondary_llm_ndcg.toFixed(3)} GPT`,55,201,1170,53,33,true,teal);
 text(d,'rationale','Highest embedding quality on both judges; Jev calibration favors it without reranking.',56,264,1168,37,23);
 line(d,'decision-rule',56,320,1168,0,rules);
 for(const [x,title]of [[55,'Choose by budget'],[450,'Rejection remains weak'],[845,'Validate before rollout']])text(d,'heading'+x,title,x,338,377,40,24,true);
 const budget=[['≤25 ms','BGE-small INT8',by.starter_int8.p95_ms],['≤100 ms','Qwen3 0.6B GPU',by.qwen06_mps.p95_ms],['≤250 ms','Qwen3 8B Q4',eight.p95_ms]];
 for(const [i,[limit,name,ms]]of budget.entries()){const y=396+i*59;text(d,'budget'+i,limit,55,y,99,32,21,true);text(d,'option'+i,`${name}\n${Math.round(ms)} ms measured p95`,165,y-2,250,49,20);}
 text(d,'defer','Defer full-corpus reranking for live calls:\n2.49 s p95, with uncertain paired gain.',55,585,352,58,20,false,muted);
 const ja=e.gates.jev_frozen,ga=e.gates.secondary_llm;
 text(d,'gate-counts',`Jev ${ja.false_accept}/${ja.insufficient} · GPT ${ga.false_accept}/${ga.insufficient}`,450,394,350,47,31,true,'#A35F34');
 text(d,'gate-meaning','Unsupported turns accepted by the\n8B model’s calibrated score gate.',450,453,350,57,21);
 text(d,'gate-definition','No grade 2–3 article in the corpus.\nMatched 76-query scope; small samples.\nGenerated-answer errors not measured.',450,526,350,70,18,false,muted);
 text(d,'fallback','Test clarification and an explicit\nanswer-support check before generation.',450,608,350,43,19,true);
 text(d,'fresh-title','Fresh queries and human review',845,393,377,29,21,true);
 text(d,'fresh-body','Production traffic and independent\nadjudication of judge disagreements.',845,432,377,49,20);
 text(d,'serving-title','Measure the serving system',845,495,377,29,21,true);
 text(d,'serving-body','Larger corpus, concurrency and\nend-to-end conversational latency.',845,533,377,49,20);
 text(d,'limits','Limits: 20 articles; single-turn queries.\nNew models tested after prior test review.\nFresh confirmatory evaluation required.',845,591,377,64,17.5,false,muted);
 d.speakerNotes.text=input.notes+'\nSlide 3 uses results/integrated/model_summary.csv and comparison/integrated_strong_models/rejection_frozen_thresholds.csv. These budgets are illustrative, not promised production SLOs. Original BGE-small INT8 p95 13.6ms; Qwen0.6 MPS FP16 85.1ms; Qwen8 Q4 222.5ms; reranker BF16 backbone/FP32 head 2488.0ms. Reject gate threshold 0.449374 is selected only on the original 36 Jev calibration queries to retain >=90% of queries with at least one grade2+ article, then fixed across judges. It accepts 5 of 8 corpus-unsupported test queries under Jev and 3 of 6 under GPT; it accepts all 68/70 supported queries respectively. These are retrieval-gate decisions, not observed generated-answer correctness. Calibration comparison of reranking shortlist sizes0/5/10/20 selects no reranking. A 20-article exact-search experiment does not establish ANN recall, serving concurrency or production scale. All queries are single-turn and 83 are authored synthetic challenges, not sampled production frequencies. Only three human-reviewed pairs leave label validity unresolved. Expanded candidates were observed after initial held-out results, so there is no fresh confirmatory test for the extension. Benchmark chosen profiles on actual serving hardware; monitor supported-answer rate, clarification rate, latency and drift. Jina has CC-BY-NC-4.0 and was not selected. No production rollout has been authorised or performed.';
 await presentation.render({slide:[1,2]});return{slides:presentation.slides.items.length};
}
