const ink='#142E3D',muted='#466472',teal='#087C72',bg='#F8FAF8',rules='#CCD9D9';
function box(s,n,x,y,w,h,fill,geometry='rect',stroke='none',sw=0){return s.shapes.add({name:n,geometry,position:{left:x,top:y,width:w,height:h},fill,line:{fill:stroke,width:sw}});}
function text(s,n,t,x,y,w,h,size=22,bold=false,color=ink,align='left'){const a=box(s,n,x,y,w,h,'none','textbox');a.text=t;a.text.style={typeface:'Arial',fontSize:size,bold,color,alignment:align,verticalAlignment:'middle',insets:{top:0,right:0,bottom:0,left:0},wrap:'wrap'};return a;}
function line(s,n,x,y,w,h,c=rules,width=1){return s.shapes.add({name:n,geometry:'line',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:c,width}});}
function dash(s,n,x,y,w,c){for(let d=0;d<w;d+=13)box(s,n+d,x+d,y,Math.min(7,w-d),1.4,c);}
function page(s,title,subtitle,footer){s.shapes.deleteAll();s.background.fill=bg;text(s,'title',title,55,42,1170,67,43,true);text(s,'subtitle',subtitle,56,118,1168,48,21,false,muted);box(s,'rule',56,178,1168,2,rules);text(s,'footnote',footer,56,662,1168,36,14,false,muted);}
const config={
 minilm:['MiniLM · CPU','#D59143'],'bge-small':['BGE-small + prefix · CPU','#68A260'],hybrid:['BGE-base + BM25 · CPU','#76848B'],
 bm25:['BM25 · CPU','#8B705B'], starter_int8:['Starter INT8 · CPU','#0B8278'], starter:['Starter BGE-small · CPU','#0D4E79'],
 'bge-base':['BGE-base · CPU','#6465AC'],qwen:['Qwen3 0.6B · CPU','#A14863'],qwen06_mps:['Qwen3 0.6B · GPU FP16','#694168'],
 jina5_mps:['Jina v5 · GPU FP16','#1C71A8'],qwen4_mps:['Qwen3 4B · GPU FP16','#E06038'],qwen8_q4_metal:['Qwen3 8B · GPU Q4','#167A72'],
 qwen06_reranker:['Qwen reranker · GPU BF16','#A3851B']
};
export async function updateCharts({presentation,input}) {
 const s=presentation.slides.getItem(1);
 page(s,'Ranking quality and recall against latency','Circle: nDCG@5. Triangle: Recall@5. The dashed horizontal line marks the 0.90 nDCG target.',
 'Quality: same 76 test queries, with metric-specific eligibility. Latency: all 89 test queries, 3 passes. Solid / dotted curves trace the nDCG / recall frontiers.');
 const rows=input.rows.filter(r=>config[r.model]);const min=Math.min(...rows.map(r=>r.p95_ms)),max=Math.max(...rows.map(r=>r.p95_ms));
 const a=Math.floor(Math.log10(min)),b=Math.ceil(Math.log10(max));
 for(const [panel,judge,title,nrec] of [[0,'jev_frozen','Original Jev labels',68],[1,'secondary_llm','GPT-5.5 labels',70]]) {
   const x=panel===0?105:735,w=465,yt=245,yb=495;
   const X=v=>x+(Math.log10(v)-a)/(b-a)*w;const Y=v=>yb-(v-.65)/.35*(yb-yt);
   text(s,'panel-'+judge,title,x-3,196,w,35,25,true);
   for(const v of [.65,.70,.75,.80,.85,.90,.95,1]){line(s,'grid'+panel+v,x,Y(v),w,0,rules);text(s,'tick'+panel+v,v.toFixed(2),x-50,Y(v)-11,41,22,14,false,muted,'right');}
   dash(s,'target'+panel,x,Y(.9),w,'#B5673A');
   for(let p=a;p<=b;p++){const v=10**p;line(s,'xtick'+panel+p,X(v),yb,0,5,muted);text(s,'xval'+panel+p,v<1?String(v):v.toLocaleString('en-US'),X(v)-32,yb+9,64,23,14,false,muted,'center');}
   for(const metric of ['ndcg','recall']){
    const key=judge+'_'+metric;
    const front=rows.filter(r=>!rows.some(o=>o.p95_ms<=r.p95_ms&&o[key]>=r[key]&&(o.p95_ms<r.p95_ms||o[key]>r[key]))).sort((r,o)=>r.p95_ms-o.p95_ms);
    for(let i=1;i<front.length;i++){
      const x1=X(front[i-1].p95_ms),y1=Y(front[i-1][key]),x2=X(front[i].p95_ms),y2=Y(front[i][key]);
      const dx=x2-x1,dy=y2-y1,L=Math.hypot(dx,dy),theta=Math.atan2(dy,dx)*180/Math.PI;
      const piece=(offset,len)=>{const a=box(s,`front-${panel}-${metric}-${i}-${offset}`,x1+dx*(offset+len/2)/L-len/2,y1+dy*(offset+len/2)/L-.6,len,1.2,'#96ABA9');a.position.rotation=theta;};
      if(metric==='ndcg')piece(0,L);else for(let j=0;j<L;j+=11)piece(j,Math.min(5,L-j));
    }
   }
   for(const r of rows){const c=config[r.model][1];box(s,'ndcg-'+panel+r.model,X(r.p95_ms)-5,Y(r[judge+'_ndcg'])-5,10,10,c,'ellipse');box(s,'recall-'+panel+r.model,X(r.p95_ms)-6,Y(r[judge+'_recall'])-6,12,12,bg,'triangle',c,1.7);}
   text(s,'axis'+panel,'Warm p95 retrieval latency (ms, log scale)',x-20,532,w+40,24,16,false,muted,'center');
   text(s,'denominator'+panel,`nDCG: 74 eligible queries · Recall: ${nrec}`,x,559,w,22,14,false,muted,'center');
 }
 for(const [i,r] of rows.entries()){const col=i%5,row=Math.floor(i/5),x=58+col*235,y=592+row*22;box(s,'key'+i,x,y+5,8,8,config[r.model][1],'ellipse');text(s,'legend'+i,config[r.model][0],x+16,y,214,20,14,false,ink);}
 s.speakerNotes.text='Source: results/integrated/model_summary.csv. All model summaries and bootstrap uncertainty are in the package. Both judges use the same 76 test query IDs. nDCG omits two zero-gain queries under each judge (74). Recall uses grade >=2 and has 68 eligible queries for Jev and 70 for GPT; compare common 68-query recall in comparison/integrated_strong_models/common_query_comparison.csv. Latency uses 267 raw observations from all 89 original test queries. CPU FP32, GPU FP16 and GPU Q4 are separate execution configurations. The cross-encoder scores all 20 articles and includes pair tokenisation. Original models, BM25 and calibration-selected RRF remain in the complete results. The stronger shortlist was added after inspecting the earlier test results.';
 const d=presentation.slides.getItem(2);
 page(d,input.headline,input.subtitle,'Exploratory extension on a small exercise corpus. Validate the chosen model and abstention gate on fresh traffic and serving hardware.');
 text(d,'best-label','Best measured nDCG@5',56,210,560,36,25,true);
 text(d,'best-gpt',input.gptMetric,55,257,530,74,59,true,teal);
 text(d,'best-gpt-detail',input.gptDetail,56,336,540,70,23);
 text(d,'best-jev',input.jevDetail,56,419,540,61,23);
 text(d,'runtime',input.runtimeDetail,56,502,540,85,23);
 line(d,'divider',626,211,0,408,rules);
 text(d,'audit-title','Judge choice changes the score',670,210,548,36,25,true);
 text(d,'audit-copy','The original Qwen run rose from 0.826 to 0.851 when scored against GPT labels on the same queries. The model’s ranking stayed fixed.',670,266,535,104,23);
 text(d,'disagreement','Held-out binary agreement: 95.9% overall; 60.4% among pairs either judge calls relevant. Human review remains necessary.',670,394,535,96,23);
 text(d,'next',input.nextStep,670,515,535,113,22);
 d.speakerNotes.text=input.notes;
 await presentation.render({slide:[1,2]});
 return {slides:presentation.slides.items.length};
}
export async function updateMethod({presentation}) {
 const s = presentation.slides.items.length ? presentation.slides.getItem(0) : presentation.slides.add({width:1280,height:720});
 page(s,'Stronger retrieval, independently judged','Target: nDCG@5 > 0.90 on the fixed corpus, with quality and latency reported separately.',
 '20 articles · 125 queries · 36 calibration / 89 test · Stronger-model extension is exploratory');
 const stages=[['Preserve the data','20 original articles\n42 original + 83 new queries'],['Keep two label sets','Jev: 2,500 pair scores\nGPT-5.5: 2,200 pair scores'],['Benchmark locally','CPU and Mac GPU\nThree shuffled timing passes'],['Compare fairly','Same 76 test queries for\nboth judges; fixed K = 5']];
 for(const [i,[title,detail]] of stages.entries()){const x=55+i*302;box(s,'top-'+i,x,224,263,4,i===3?teal:'#96B8B2');text(s,'stage-'+i,title,x,247,263,44,24,true);text(s,'detail-'+i,detail,x,300,270,78,19,false,muted);if(i<3)text(s,'arrow-'+i,'→',x+267,248,33,43,26,false,teal,'center');}
 box(s,'middle-divider',56,402,1168,1,rules);
 text(s,'systems-caption','Stronger candidates',55,426,533,42,26,true);
 text(s,'systems-copy','Qwen3 embeddings at 4B and 8B, Jina v5 small, plus a Qwen cross-encoder. GPU FP16 and 8B Q4 test the quality–latency trade-off.',55,479,535,132,24);
 text(s,'measures-caption','What the measurements answer',670,426,544,42,26,true);
 text(s,'measures-copy','nDCG@5 measures graded ranking quality. Recall@5 measures coverage of grade 2–3 evidence. Warm p95 measures single-request tail latency.',670,479,550,132,24);
 s.speakerNotes.text='The two frozen annotation sets remain separate. GPT-5.5 snapshot gpt-5.5-2026-04-23 labels 110 of 125 queries; 76 are test and 34 calibration. Missing queries are excluded identically when comparing judges. nDCG uses gains 0,1,3,7 with logarithmic discount and averages only positive ideal-gain queries. Binary relevance is grade >=2. Original baseline evidence remains unchanged. Stronger candidates were added after the original test results were inspected; validate on fresh queries. The reranker uses a BF16 backbone and FP32 yes/no scoring. Original exercise plan and notebook are retained byte for byte.';
 await presentation.render({slide:0});
 return {slides:presentation.slides.items.length};
}
