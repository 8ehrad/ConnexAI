const C = {paper:'#FAFAF6',ink:'#132F3A',muted:'#48616A',teal:'#00776E',gold:'#B05F26',rule:'#D6DFDC',pale:'#E5F2EC',white:'#FFFFFF'};
const modelNames = {
  starter:'BGE-small v1.5 (starter)', 'bge-small':'BGE-small + prefix', starter_int8:'BGE-small INT8',
  minilm:'MiniLM-L6-v2', 'bge-base':'BGE-base v1.5', bm25:'BM25', hybrid:'BM25 + BGE-base (RRF)',
  qwen:'Qwen3 0.6B CPU', qwen06_mps:'Qwen3 0.6B FP16', jina5_mps:'Jina v5 text-small',
  qwen4_mps:'Qwen3 4B FP16', qwen8_q4_metal:'Qwen3 8B Q4', qwen06_reranker:'Qwen3 0.6B reranker'
};
function text(s,name,value,x,y,w,h,size=24,bold=false,color=C.ink,align='left'){
  const a=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  a.text=value;
  a.text.style={typeface:'Arial',fontSize:size,bold,color,alignment:align,verticalAlignment:'middle',insets:0,wrap:'wrap'};
  return a;
}
function line(s,name,x,y,w,color=C.rule,thickness=1){
  s.shapes.add({name,geometry:'rect',position:{left:x,top:y,width:w,height:thickness},fill:color,line:{fill:'none',width:0}});
}
function reset(p,i){
  const s=p.slides.items[i]??p.slides.add({width:1280,height:720});
  for(const item of [...s.charts.items,...s.tables.items])p.delete(item.toSnapshot().aid);
  s.shapes.deleteAll(); s.background.fill=C.paper; return s;
}
function title(s,label,heading,sub){
  text(s,'section',label,54,28,1172,30,18,true,C.teal);
  text(s,'title',heading,52,62,1182,67,45,true);
  text(s,'subtitle',sub,54,134,1172,55,25,false,C.muted);
}
const index = rows=>Object.fromEntries(rows.map(r=>[r.model,r]));
const metric = v=>v.toFixed(3);
const ms = v=>v<1?v.toFixed(2):v<10?v.toFixed(1):String(Math.round(v));
function notesData(rows){
  return rows.map(r=>modelNames[r.model]+' — '+metric(r.ndcg)+' nDCG@5, '+metric(r.recall)+' Recall@5, '+r.p95_ms.toFixed(2)+' ms p95.').join('\n');
}
export async function describeData({presentation,input}){
  const s=reset(presentation,0);
  title(s,'Evaluation data','20 support articles, 125 customer questions',
    'Each retriever searched the same telecom knowledge base for the five most useful articles.');
  text(s,'question-set','Where the questions came from',54,231,585,44,30,true);
  text(s,'original','42',54,304,101,65,48,true,C.teal);
  text(s,'original-copy','original questions from the starter notebook',158,300,428,71,25);
  text(s,'added','83',54,395,101,65,48,true,C.teal);
  text(s,'added-copy','authored questions, including paraphrases, speech errors and unsupported requests',158,380,433,101,25);
  text(s,'labels','What counted as relevant',657,231,562,44,30,true);
  text(s,'pairs','Jev scored all 2,500 question–article pairs on a 0–3 relevance scale.',657,298,550,83,26);
  text(s,'grades-low','0   Irrelevant\n1   Topical only',657,389,244,77,23,false,C.muted);
  text(s,'grades-high','2   Partial answer\n3   Sufficient answer',917,389,307,77,23,false,C.muted);
  line(s,'scope-rule',54,516,1171);
  text(s,'holdout','89 test questions',54,544,392,62,38,true,C.teal);
  text(s,'split','We used 36 questions to calibrate the score thresholds and kept each intent in a single split.',454,540,754,80,25);
  text(s,'eligible','87 test questions had a graded match for nDCG@5. 80 had a grade 2–3 article for Recall@5.',54,655,1172,34,21,false,C.muted);
  s.speakerNotes.text='The starter notebook supplies 20 full telecom support articles and 42 standalone utterances. We retained all of them and authored 83 challenges after examining nearby intents, for example a temporary contract pause versus cancellation, as well as multilingual phrasing, transcription errors and requests with no supporting article. These are single-turn examples. There are no live call histories or measured customer-traffic frequencies. Jev 1.14.0 returned probabilities for grades 0 to 3. Frozen labels use the most probable grade with three human-reviewed pairs. Grade 2 means substantial but incomplete support. We used 36 intent-disjoint calibration queries for retrieval settings and score thresholds, with 89 test queries. Ranking uses nDCG@5 with exponential gains and logarithmic position discounts. Two test queries have zero ideal gain. Recall@5 averages the share of articles graded at least 2 in the first five results, excluding nine test queries with no grade 2–3 article. Sources: data/manifest.json, data/queries.json, data/corpus_notes.md, data/judgments/qrels.json, results/integrated/all_scope_metrics.csv (jev_full_test).';
}
const candidates = [
  {id:'starter',name:'Starter BGE-small',symbol:'square',glyph:'■',color:'#36649D'},
  {id:'qwen06_mps',name:'Qwen3 0.6B GPU',symbol:'circle',glyph:'●',color:'#BF6519'},
  {id:'jina5_mps',name:'Jina v5 small',symbol:'triangle',glyph:'▲',color:'#8D4D98'},
  {id:'qwen4_mps',name:'Qwen3 4B FP16',symbol:'diamond',glyph:'◆',color:'#258DA2'},
  {id:'qwen8_q4_metal',name:'Qwen3 8B Q4',symbol:'square',glyph:'■',color:'#08754F'},
  {id:'qwen06_reranker',name:'Qwen3 0.6B reranker',symbol:'triangle',glyph:'▲',color:'#BA4647'}
];
function logMs(v){return Number(Math.log10(v).toFixed(10));}
function dashKey(s,x,y,color){
  for(let i=0;i<4;i++)line(s,'recall-dash-'+i,x+10*i,y,6,color,3);
}
export async function compareLatency({presentation,input}){
  const s=reset(presentation,1),by=index(input.rows);
  const rows=candidates.map(c=>({...c,...by[c.id]}));
  text(s,'section','Quality versus retrieval latency',54,24,1170,32,18,true,C.teal);
  text(s,'title','Qwen3 8B Q4 puts both scores in the Pareto area',52,57,1180,66,42,true);
  text(s,'subtitle','Six configurations on the Jev test. The shaded area marks an illustrative quality and latency target.',54,128,1170,45,24,false,C.muted);
  const ink='#253E4A',slate='#647885',clear={fill:'none',width:0};
  line(s,'ndcg-key',92,193,42,ink,3);text(s,'ndcg-label','nDCG@5',146,176,151,36,21,true,ink);
  dashKey(s,304,193,slate);text(s,'recall-label','Recall@5',352,176,149,36,21,true,slate);
  const left=109.5,right=855.5,top=228.5,bottom=554.5;
  s.shapes.add({name:'Pareto area',geometry:'rect',position:{left,top,width:(right-left)/2,height:(bottom-top)/2},fill:'#E0F2D9',line:{fill:'#58995B',width:1.6}});
  const metrics=[['ndcg','nDCG@5',ink,'solid'],['recall','Recall@5',slate,'dashed']];
  const xValues=rows.map(r=>logMs(r.p95_ms));
  const series=metrics.map(([key,name,color,style])=>({name,xValues,values:rows.map(r=>Number(r[key].toFixed(8))),
    categories:rows.map(r=>r.name),marker:{symbol:'none'},fill:color,line:{fill:color,width:2.6,style},smooth:false}));
  for(const r of rows){
    series.push({name:r.name,xValues:[logMs(r.p95_ms),logMs(r.p95_ms)],values:[Number(r.ndcg.toFixed(8)),Number(r.recall.toFixed(8))],
      categories:['nDCG@5','Recall@5'],fill:r.color,line:clear,marker:{symbol:r.symbol,fill:r.color,size:10}});
  }
  s.charts.add('scatter',{position:{left:52,top:222,width:820,height:339},scatterOptions:{style:'lineWithMarkers'},series,hasLegend:false,
    chartFill:'none',plotAreaFill:'none',chartLine:clear,plotAreaLine:clear,
    xAxis:{min:1,max:logMs(6250),tickLabelPosition:'none',line:{fill:C.rule,width:1},majorGridlines:null},
    yAxis:{min:.76,max:.92,majorUnit:.04,tickLabelPosition:'low',numberFormatCode:'0.00',textStyle:{typeface:'Arial',fontSize:18,fill:C.muted},line:clear,majorGridlines:{fill:'#D9E2DA',width:1}}});
  text(s,'area-name','Pareto area',left+10,top+3,184,32,21,true,'#23613A');
  text(s,'area-bounds','Score ≥ 0.84   •   p95 ≤ 250 ms',left+10,top+35,295,27,17,false,'#23613A');
  for(const t of [10,50,250,1250,6250]){
    const x=left+(right-left)*(logMs(t)-1)/(logMs(6250)-1);
    line(s,'tick-'+t,x,bottom,1,C.muted,6);
    text(s,'tick-label-'+t,t.toLocaleString('en-US'),x-42,bottom+8,84,26,17.5,false,C.muted,'center');
  }
  text(s,'x-axis','Warm p95 retrieval latency (ms, log scale)',105,594,749,35,22,true,C.ink,'center');
  text(s,'selected','Configuration',895,190,235,36,23,true);
  text(s,'latency-label','p95 ms',1120,190,104,36,21,true,C.muted,'right');
  for(const [i,r] of rows.entries()){
    const y=245+i*51;
    text(s,'model-key-'+r.id,r.glyph,894,y,33,36,26,true,r.color,'center');
    text(s,'model-'+r.id,r.name,934,y,238,36,20,r.id==='qwen8_q4_metal',r.id==='qwen8_q4_metal'?r.color:C.ink);
    text(s,'ms-'+r.id,Math.round(r.p95_ms).toLocaleString('en-US'),1161,y,63,36,20,r.id==='qwen8_q4_metal',C.ink,'right');
  }
  line(s,'bottom-rule',54,641,1172);
  text(s,'takeaway','8B Q4 scored 0.875 nDCG@5 and 0.844 Recall@5 at 223 ms. Full reranking took 2,488 ms.',54,653,1170,46,22,false,C.muted);
  s.speakerNotes.text='The green rectangle is an illustrative decision region called the Pareto area. Its upper-left quarter bounds come from a log-scaled latency axis spanning 10 to 6,250 ms (midpoint 250 ms) and a score axis from 0.76 to 0.92 (midpoint 0.84). It describes a latency and quality preference. Formal Pareto efficiency is a separate pairwise non-dominance calculation. The original nDCG goal remains above 0.90. Markers represent measured configurations and the connecting segments guide visual comparison across latency. Shapes and colors identify the same configuration on both traces. The six shown cover the starter, a faster GPU option, the Jina alternative, the larger Qwen3 encoders and a full-corpus reranking comparison. The full benchmark tested 13 configurations. The 4B and Jina nDCG points fall in the shaded region, while their recall points fall below it. Only the 8B Q4 configuration places both points inside.\n'+notesData(rows)+'\nSources: results/integrated/all_scope_metrics.csv (jev_full_test), model_summary.csv (warm p95). 89 test queries, 87 eligible for nDCG and 80 for Recall.';
}
export async function chooseModel({presentation,input}){
  const s=reset(presentation,2),by=index(input.rows),eight=by.qwen8_q4_metal,small=by.qwen06_mps;
  title(s,'Model choice and limitations','Pilot Qwen3 8B Q4 if retrieval has 250 ms',
    'It had the highest embedding nDCG@5. Full reranking added 0.002 at roughly 11 times the latency.');
  text(s,'candidate','Qwen3 8B Q4',54,225,491,54,34,true);
  text(s,'latency',ms(eight.p95_ms)+' ms',52,291,510,91,73,true,C.teal);
  text(s,'metric','warm p95 retrieval time',55,386,504,42,27);
  text(s,'quality',metric(eight.ndcg)+' nDCG@5     '+metric(eight.recall)+' Recall@5',55,445,516,42,26,true);
  text(s,'lower-budget','At a 100 ms budget, Qwen3 0.6B on GPU reached '+metric(small.ndcg)+' nDCG@5 in '+ms(small.p95_ms)+' ms.',55,509,493,92,24,false,C.muted);
  text(s,'limits','What the pilot needs to verify',604,225,617,54,32,true);
  text(s,'support','Can the system tell when to ask for help?',604,300,620,39,25,true,C.teal);
  text(s,'support-body','The score threshold accepted '+input.gate.false_accept+' of '+input.gate.unsupported+' test queries with no supporting article. Check abstention on fresh, human-reviewed calls.',604,344,604,93,24);
  text(s,'serving','Does it fit the live call budget?',604,461,620,40,25,true,C.teal);
  text(s,'serving-body','We timed warm, single requests on an M4 Pro over 20 articles. Measure the full voice turn on a larger index under load.',604,505,605,96,24);
  line(s,'bottom',54,629,1172);
  text(s,'caveat','Human review covered three query–article pairs. No configuration reached 0.90 Jev nDCG@5.',54,649,1172,44,21,false,C.muted);
  s.speakerNotes.text='The exercise supplies no production latency target. The 250 and 100 ms budgets are illustrative. For a 25 ms budget, the starter BGE-small was the highest-nDCG system that fit (0.801 at 17.5 ms). The 8B Q4 run used official Q4_K_M weights on Metal. No matched full-precision 8B run isolated the quality cost of quantization. The gain over 0.6B is +0.043 nDCG (95% intent-bootstrap interval +0.019 to +0.072). The 8B score threshold '+input.gate.threshold.toFixed(4)+' was chosen using 36 calibration queries to retain at least 90% of supported queries. On test it accepted all 80 supported queries and six of nine unsupported queries. This describes retrieval decisions, not generated answer errors. The candidate list expanded after inspecting earlier test results. Treat these results as exploratory and confirm them on fresh traffic. Local p95 aggregates 267 requests per configuration, with speech and generation excluded. Sources: results/integrated/paired_vs_qwen06.csv, reranker_vs_8b_embedding.csv, results/strong_models/shortlist_calibration.json, presentation/source/input.json.';
}
