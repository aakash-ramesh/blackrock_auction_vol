from pathlib import Path
import re,json
H=Path(__file__).resolve().parent;B=H.parent/'beamer'
mac={m.group(1):m.group(2) for m in re.finditer(r'\\def\\(\w+)\{([^\n]*)\}',(B/'chart_data.tex').read_text())}
def plain(s):
 s=re.sub(r'(?<!\\)%[^\n]*','',s)
 s=s.replace('\\%','%').replace('\\&','and').replace('\\_','_').replace('\\times','×').replace('\\quad',' ').replace('\\qquad',' ').replace('\\par','\n').replace('\\item','\n• ')
 for k,v in {'log1p':'log(1+x)','\\widehat A':'Forecast shares','\\hat A':'Forecast shares','\\log':'log','\\sum':'Σ','\\sqrt':'√','\\alpha':'α','\\beta':'β','\\lambda':'λ','\\mu':'μ','\\delta':'δ','\\sigma':'σ','\\infty':'∞'}.items():s=s.replace(k,v)
 s=re.sub(r'\\(?:vspace|hspace|fontsize|setlength|renewcommand|color|textcolor|arraystretch|note|source)\*?(?:\[[^]]*\])?\{[^}]*\}(?:\{[^}]*\})?','',s)
 s=re.sub(r'\\(?:begin|end)\{[^}]*\}(?:\[[^]]*\])?(?:\{[^}]*\})?','',s)
 s=re.sub(r'\\(?:smallskip|medskip|bigskip|vfill|centering|raggedright|noindent|selectfont|scriptsize|small|large|Large|bfseries|textbf|emph|text|mathrm|left|right|displaystyle|toprule|bottomrule|midrule|top|hat|widehat|overline|bar|underbrace|frac|shortstack|mathbf|textrm|begin|end)','',s)
 s=re.sub(r'\\[a-zA-Z]+','',s);s=s.replace('\\',' ').replace('{','').replace('}','').replace('$','').replace('~',' ').replace('--','–')
 s=re.sub(r'\[[0-9.-]+cm\]','',s);s=re.sub(r'[ \t]+',' ',s);s=re.sub(r'\n\s*\n+','\n',s)
 return s.strip()
def parse(p):
 s=p.read_text();title=re.search(r'\\begin\{frame\}(?:\[[^]]*\])?\{([^}]+)\}',s);title=title[1] if title else 'Closing-Auction Volume Forecasting'
 notes=s[s.find('\\note{')+6:s.rfind('}\n\\end{frame}')];source=re.search(r'\\source\{([^\n]+)\}',s)
 axes=[]
 for a in re.findall(r'\\begin\{axis\}(.*?)\\end\{axis\}',s,re.S):
  for k,v in mac.items():a=a.replace('\\'+k,v)
  pts=[]
  for m in re.finditer(r'\\addplot(.*?)coordinates\s*\{([^}]+)\}',a,re.S):
   pairs=re.findall(r'\(([-+\d.eE]+),\s*([-+\d.eE]+)\)',m[2]);
   if pairs:pts.append([[float(x),float(y)] for x,y in pairs])
  ym=re.search(r'yticklabels=\{(.*)\},xmajorgrids',a,re.S) or re.search(r'yticklabels=\{(.*?)\},',a,re.S)
  labels=[plain(x) for x in re.split(r'\},\s*\{',ym[1].strip('{}'))] if ym else []
  titlem=re.search(r'title=\{([^}]+)\}',a);xl=re.search(r'xlabel=\{([^}]+)\}',a)
  if pts:axes.append({'horizontal':'xbar' in a,'bar':'ybar' in a or 'xbar' in a,'series':pts,'labels':labels,'title':plain(titlem[1]) if titlem else '', 'xlabel':plain(xl[1]) if xl else ''})
 tables=[]
 for tb in re.findall(r'\\begin\{tabularx?\}.*?\\toprule(.*?)\\bottomrule',s,re.S):
  rows=[]
  for row in re.split(r'\\\\(?:\[[^]]*\])?',tb):
   cols=[plain(x) for x in row.split('&')]
   if len(cols)>1:rows.append(cols)
  if rows:tables.append(rows)
 body=s.split('\\begin{frame}',1)[-1];body=re.sub(r'^\[[^]]*\]','',body);body=re.sub(r'^\{[^}]*\}','',body)
 body=re.sub(r'\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}','',body,flags=re.S)
 body=re.sub(r'\\begin\{tabularx?\}.*?\\end\{tabularx?\}','',body,flags=re.S)
 body=body.split('\\source{')[0].split('\\note{')[0]
 return {'title':plain(title),'body':plain(body),'tables':tables,'axes':axes,'notes':plain(notes),'source':plain(source[1]) if source else '', 'key':p.name}
sl=[]
for p in sorted((B/'slides').glob('*.tex')):
 n=int(p.name[:2]);
 if n in [28,29,33]:continue
 d=parse(p);d['section']='PROJECT' if n<15 else 'RIDGE' if n<20 else 'TREE METHODS' if n<26 else 'PERSISTENT FORECAST PROBLEMS' if n<30 else 'CONCLUSIONS' if n<33 else 'BACKUP'
 if n==26:d['title']='Persistent problems: smooth nonlinear effects'
 if n==27:d['title']='Persistent problems: auction spikes'
 if n==30:
  for key in ['post_bias','bias_features','regime']:
   sl.append({'key':key,'title':{'post_bias':'Persistent problems: stock-level bias correction','bias_features':'Persistent problems: bias as model inputs','regime':'Persistent problems: market-state covariates'}[key],'section':'PERSISTENT FORECAST PROBLEMS','body':'','tables':[],'axes':[],'notes':'','source':''})
 if n==36:
  d['body']='2025 was previously inspected. All performance evidence is retrospective.\nPublished tuned results and fresh recipe refits differ slightly with samples and runtime.\nStudies use different samples and controls.\nPaired intervals condition on fitted forecasts and omit repeated research choices.'
 if n==8:d['body']=''
 if n==9:d['body']='Selected target: r = log(1 + auction shares) − log(1 + trailing median20).\nReconstruct shares from the historical median and predicted residual.\nThis compresses extremes and adapts to each stock’s volume scale.'
 if n==12:d['body']='Historical preprocessing: log skewed inputs; fit clipping, imputation, category encoding and scaling inside each training window.\nThree relative-activity features:\nlog[(1 + prior auction)/(1 + median20)]\nlog[(1 + average5 auction)/(1 + median20)]\nlog[(1 + prior auction)/(1 + median60)]\nEvery realized input ends at the preceding stock row.'
 if n==15:d['body']='Ridge minimizes residual squared error plus λ × Σβ².\nOne pooled model across stocks, with an unpenalized intercept.\nValidate shrinkage historically; test windows, weights, features and segmentation.\nSelected: 58 sources, median-relative log target, uniform weights and five-year rolling history.'
 if n==26:d['body']='Additive cubic splines model smooth nonlinear feature effects.\nA second candidate adds a shrunk stock-specific residual effect.\nBoth remain behind the verified compact tree; the stock correction adds little.'
 if n==27:d['body']='A historical spike classifier supplies probability p.\nNormal and spike regressors predict z₀ and z₁.\nLog mixture: (1 − p)z₀ + pz₁.\nGain: 0.00090 log RMSE, below the 0.002 replacement threshold.'
 sl.append(d)
(H/'deck_content.json').write_text(json.dumps(sl,indent=2));print('slides',len(sl))
