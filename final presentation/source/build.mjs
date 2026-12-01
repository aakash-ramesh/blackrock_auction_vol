import fs from 'node:fs/promises';
import path from 'node:path';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
import {finalizePresentation} from '/Users/aramesh/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations/container_tools/artifact_tool_utils.mjs';
const root=path.resolve(import.meta.dirname,'..');
process.env.RUNTIME_NODE_MODULES='/Users/aramesh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
await fs.mkdir(path.join(root,'output'),{recursive:true});
const skill='/Users/aramesh/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations';
const p=Presentation.create({slideSize:{width:1280,height:720}});
const C={ink:'#101B2B',muted:'#526174',teal:'#087E83',orange:'#CB5B31',grid:'#DBE2E8',paper:'#FAFBFC'};
const csv=async f=>{const [h,...rs]=(await fs.readFile(path.join(root,'data',f),'utf8')).trim().split('\n').map(l=>l.split(','));return rs.map(r=>Object.fromEntries(h.map((k,i)=>[k,r[i]])));};
const annual=await csv('annual_target_coverage.csv');const dec=await csv('target_coverage_by_size_decile.csv');
function t(s,text,x,y,w,h,size=26,color=C.ink,bold=false){const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=text;a.text.style={fontFamily:'Arial',fontSize:size,color,bold};a.text.insets=0;return a;}
function slide(title,num,source){const s=p.slides.add();s.background.fill=C.paper;t(s,title,64,46,1152,80,44,C.ink,true);t(s,source,64,665,1080,30,14,C.muted);t(s,String(num).padStart(2,'0'),1170,665,50,30,16,C.muted);return s;}
function note(s,body){s.speakerNotes.text=body;}
function chart(s,kind,cats,series,x,y,w,h,opts={}){return s.charts.add(kind,{position:{left:x,top:y,width:w,height:h},categories:cats,series,hasLegend:series.length>1,legend:{position:'bottom',textStyle:{typeface:'Arial',fontSize:18,fill:C.muted}},chartFill:C.paper,plotAreaFill:C.paper,xAxis:{textStyle:{typeface:'Arial',fontSize:17,fill:C.muted},line:{fill:C.grid,width:1}},yAxis:{min:0,textStyle:{typeface:'Arial',fontSize:17,fill:C.muted},majorGridlines:{fill:C.grid,width:1},numberFormatCode:'#,##0'},...opts});}
{
const s=p.slides.add();s.background.fill=C.ink;
t(s,'BLACKROCK CAPSTONE',72,68,1100,36,20,'#A9B8CC',true);
t(s,'Closing-Auction\nVolume Forecasting',72,180,1120,200,72,'#FFFFFF',true);
t(s,'Daily model',76,422,1100,65,38,'#56CDC2',true);
t(s,'Forecasting stock-level auction shares using information\navailable by the previous trading day’s close',76,510,1120,90,27,'#D1D9E4');
note(s,'Both groups contributed to the daily and intraday modeling work. We have divided the presentations by forecasting stage. Our group covers the daily forecast, and the next group covers intraday updates. We study official NYSE closing-auction volume at the stock-date level. Suggested time: 20 seconds.');
}
{
const s=slide('The daily forecasting task',2,'Scope: official NYSE closing-auction shares for each stock and trading date');
t(s,'Objective',64,151,250,40,24,C.teal,true);
t(s,'Estimate auction liquidity before the trading day begins',64,199,1120,70,36,C.ink,true);
const xs=[64,470,876],heads=['Previous trading day','Daily forecast','Trading day'];
const descriptions=['Observed auction history\nDaily stock and market data','One volume forecast\nper stock and date','Closing-auction shares\nrealized at the close'];
for(let i=0;i<3;i++){t(s,heads[i],xs[i],329,340,48,29,i===1?C.teal:C.ink,true);t(s,descriptions[i],xs[i],395,340,100,25,C.muted);}
t(s,'Known calendar events can describe the forecast date',64,548,1120,40,25,C.teal);
t(s,'The next presentation adds information observed during that day',64,597,1120,35,23,C.muted);
note(s,'Explain the information cutoff: realized market and stock predictors end at t−1. Calendar events known in advance may refer to t. The response is official closing-auction shares, not auction price. This forecast can support auction participation planning, but accuracy alone does not establish execution savings. Same-day cumulative volume and order-flow updates belong to the next presentation. Suggested time: 40 seconds. Source: master_research/01_raw_data_eda_and_imputation.ipynb; reports/daily_model_experiments/daily_model_experiments_report.md, shared evaluation protocol.');
}
{
const s=slide('Data sources and observation unit',3,'Sources: source inventory and project universe configuration');
t(s,'One row represents a stock on a trading date',64,141,1150,50,30,C.teal,true);
const rows=[['Auction daily','2015–2025','3.59M rows','Official auction shares and price'],['CRSP daily','2011–2025','4.93M rows','Stock history, volume and characteristics'],['Market and sector daily','2011–2025','49,036 rows','Market context and sector conditions']];
for(let i=0;i<rows.length;i++){let y=239+i*112;t(s,rows[i][0],64,y,360,42,27,C.ink,true);t(s,rows[i][1],470,y,220,40,26,C.muted);t(s,rows[i][2],760,y,400,40,26,C.teal,true);t(s,rows[i][3],64,y+45,1100,40,24,C.muted);}
t(s,'NYSE common-equity universe · PERMNO and date identify observations',64,594,1152,45,24,C.ink);
note(s,'Auction daily contains 3,594,398 rows across 2,766 dates and 2,149 distinct securities, from January 2, 2015 through December 31, 2025. CRSP daily contains 4,927,078 rows, 3,772 dates and 2,414 securities from January 3, 2011. Market daily has 3,772 rows and sector daily 45,264, totaling 49,036. Counts describe source inventories, not the final model sample. The source configuration selects NYSE primary exchange, US-incorporated corporate common equities, with the listed share and trading-status restrictions. Earlier CRSP history supports trailing features. Trade checkpoint data are reserved for intraday modeling. Sources: outputs/eda/01_data_quality/dataset_inventory.csv; blackrock_data/config/project_config.json. Suggested time: 35 seconds.');
}
{
const s=slide('Auction labels cover eleven years',4,'Source: annual_target_coverage.csv · Coverage uses the stock-day spine before the anomaly exclusion');
t(s,'Observed auction labels (thousands)',64,149,650,40,27,C.ink,true);
chart(s,'bar',annual.map(r=>r.year),[{name:'Observed labels',values:annual.map(r=>+r.observed_targets/1000),fill:C.teal}],64,211,725,365,{barOptions:{direction:'column',gapWidth:55},yAxis:{min:0,max:400,majorUnit:100,numberFormatCode:'0',textStyle:{typeface:'Arial',fontSize:18,fill:C.muted},majorGridlines:{fill:C.grid,width:1}}});
t(s,'93.0–99.0%',850,233,365,60,44,C.teal,true);
t(s,'annual target coverage',850,298,365,75,27,C.ink);
t(s,'2,149',850,402,365,60,44,C.teal,true);
t(s,'distinct securities in\nthe auction source',850,466,365,80,26,C.ink);
t(s,'The security universe changes over time',64,604,1100,42,27,C.muted);
note(s,'The bars show observed targets before removing the separately flagged 2019 anomaly. Annual coverage is observed targets divided by stock-days. It ranges from 93.024% in 2022 to 98.964% in 2017. The auction source contains 2,149 securities across all years, not a balanced panel of 2,149 every day. Annual source securities range from 1,306 to 1,477. The eligible EDA sample after dropping missing labels and the anomaly is 3,499,401 rows. Model eligibility and rolling-history requirements can reduce the sample further. Sources: outputs/eda/01_data_quality/annual_target_coverage.csv; dataset_inventory.csv; master_research/01_raw_data_eda_and_imputation.ipynb. Suggested time: 35 seconds.');
}
{
const s=slide('Auction volumes vary in scale and over time',5,'Source: executed raw-data EDA · Eligible observed labels, 2015–2025 · Values in thousands of shares');
t(s,'A long upper tail',64,151,550,42,28,C.ink,true);
chart(s,'bar',['Median','90th percentile','99th percentile'],[{name:'Auction shares (000s)',values:[55.226,420.623,2075.293],fill:C.orange}],64,220,550,325,{barOptions:{direction:'column',gapWidth:75},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'#,##0',textStyle:{typeface:'Arial',fontSize:18,fill:C.ink}},yAxis:{min:0,max:2500,majorUnit:500,numberFormatCode:'#,##0',textStyle:{typeface:'Arial',fontSize:17,fill:C.muted},majorGridlines:{fill:C.grid,width:1}}});
t(s,'Rising annual median',680,151,550,42,28,C.ink,true);
const med=[26179.5,33463,36875,46948,52923,60827.5,52176.5,62564.5,74877,93278.5,123273];
chart(s,'line',annual.map(r=>r.year),[{name:'Median shares (000s)',values:med.map(v=>v/1000),line:{fill:C.teal,width:3},marker:{symbol:'circle',size:6,fill:C.teal}}],680,220,550,325,{yAxis:{min:0,max:140,majorUnit:35,numberFormatCode:'0',textStyle:{typeface:'Arial',fontSize:17,fill:C.muted},majorGridlines:{fill:C.grid,width:1}}});
t(s,'Large spikes and changing volume levels motivate the target design',64,594,1152,55,28,C.teal,true);
note(s,'Across 3,499,401 eligible observed stock-days, median auction volume is 55,226 shares and the 99th percentile is 2,075,293, about 37.6 times the median. The maximum is 205,378,788 shares and is outside the three displayed percentile summaries. This is a percentile comparison, not a histogram. Annual medians rise from 26,179.5 in 2015 to 123,273 in 2025, about 4.7 times. These are pooled stock-day statistics on a changing universe, not a within-stock causal growth estimate. Avoid explaining the log or median-relative formula until the target-definition section. Source: master_research/01_raw_data_eda_and_imputation.ipynb, Distribution summary and Target distribution by year. Suggested time: 45 seconds.');
await fs.writeFile(path.join(root,'data','auction_scale_summary.json'),JSON.stringify({source:'master_research/01_raw_data_eda_and_imputation.ipynb',eligible_rows:3499401,percentiles:{median:55226,p90:420623,p99:2075293},annual_median:annual.map((r,i)=>({year:+r.year,median_shares:med[i]}))},null,2));
}
{
const s=slide('Missing auction labels concentrate in smaller stocks',6,'Source: target_coverage_by_size_decile.csv · Decile 1 is smallest · Missing labels remain unobserved');
t(s,'Observed target coverage by market-cap decile',64,151,760,45,27,C.ink,true);
chart(s,'bar',dec.map(r=>r.size_decile),[{name:'Observed label coverage',values:dec.map(r=>Number(Number(r.target_coverage).toFixed(10))),fill:C.teal}],64,225,730,345,{barOptions:{direction:'column',gapWidth:70},yAxis:{min:0,max:1,majorUnit:0.25,numberFormatCode:'0%',textStyle:{typeface:'Arial',fontSize:17,fill:C.muted},majorGridlines:{fill:C.grid,width:1}}});
t(s,'Data decisions',850,216,365,45,29,C.ink,true);
t(s,'Keep missing labels\nout of supervised scoring',850,286,365,85,25,C.muted);
t(s,'Exclude the flagged\n12 Aug 2019 source anomaly',850,393,365,85,25,C.muted);
t(s,'Fit predictor imputation\non historical data only',850,500,365,85,25,C.muted);
t(s,'Coverage falls to 86.0% in the smallest size decile',64,606,1152,42,28,C.teal,true);
note(s,'Missing target values are not zero auction volume. They remain missing and are excluded from supervised fitting/scoring. Size deciles use the audit definition; the smallest decile has 85.959% coverage, while decile 9 has 99.977%. This matters for how broadly we interpret model performance. August 12, 2019 is the supplied source anomaly with unusually incomplete condition-6 auction observations. Raw integrity checks find zero duplicate auction date-PERMNO groups and zero negative auction volumes. Preserve missing predictors until fitting; fit imputation, transformations and scaling on earlier training data within each fold. Sources: outputs/eda/01_data_quality/target_coverage_by_size_decile.csv; master_research/01_raw_data_eda_and_imputation.ipynb. Suggested time: 40 seconds.');
}
await fs.mkdir(path.join(root,'previews'),{recursive:true});
for(let i=0;i<p.slides.items.length;i++){const b=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(path.join(root,'previews',`slide-${i+1}.png`),new Uint8Array(await b.arrayBuffer()));}
await (await PresentationFile.exportPptx(p)).save(path.join(root,'.build','candidate.pptx'));
await finalizePresentation({workspaceDir:root,candidatePath:path.join(root,'.build','candidate.pptx'),finalPath:path.join(root,'output','daily_model_opening_v1.pptx'),pythonExecutable:'/Users/aramesh/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit'],fontPolicy:{basis:'design',families:['Arial']},explicitTotalSlideCount:6,requiredNativeChartOwnerSlides:[4,5,6],materializeLiteralChartWorkbooks:true,verifyArtifactToolImport:true,receiptPath:path.join(root,'.build','validation.json')});
console.log('Saved opening deck and six previews.');
