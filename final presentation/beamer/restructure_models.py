"""Reorganize model chapters; preserve the current opening and archive old frames."""
from pathlib import Path
import re, shutil, json
import pandas as pd

H=Path(__file__).resolve().parent
R=H.parents[1]
S=H/'slides'
archive=H/'revisions/before_model_restructure/slides'
archive.mkdir(parents=True,exist_ok=True)
old={p.name:p.read_text() for p in S.glob('*.tex')}
for p in list(S.glob('*.tex')):
    if int(p.name[:2])>=15:
        shutil.move(str(p),str(archive/p.name))

def write(name,title,body,source,notes,time):
    (S/name).write_text('% Model chapter revision. Edit this frame directly.\n'+r'\begin{frame}{'+title+'}\n'+body+'\n'+r'\source{'+source+'}\n'+r'\note{'+notes+f' Suggested time: {time} seconds.'+'}\n'+r'\end{frame}'+'\n')

def reuse(src,dest,title=None):
    s=old[src]
    if title is not None:s=re.sub(r'\\begin\{frame\}\{[^}]*\}',lambda m:r'\begin{frame}{'+title+'}',s,count=1)
    (S/dest).write_text(s)

reuse('15_ridge_model.tex','15_ridge_model.tex','1. Ridge: model specification')
reuse('16_baselines.tex','16_baselines.tex','Ridge: historical baselines')
reuse('17_ridge_selection.tex','17_ridge_selection.tex','Ridge: specification exploration')
reuse('18_segmentation.tex','18_segmentation.tex','Ridge: global and segmented models')

coef_path=R/'outputs/eda/09_global_finalists/global_finalist_coefficients.csv'
coef=pd.read_csv(coef_path)
shutil.copyfile(coef_path,H/'data/ridge_coefficient_evidence.csv')
q=coef[(coef.candidate=='rolling5_residual_auction_calendar_liquidity')&(coef.test_year<=2024)&(coef.output_feature==coef.source_feature)]
g=q.groupby('source_feature').coefficient.agg(['mean','min','max'])
names=['quarterly_options_expiry','is_last_trading_day_month','is_early_close','lag1_auction_volume','avg5_auction_volume','avg20_dollar_volume']
labels=['Quarterly options expiry','Month-end','Early close','Previous auction','5-row mean auction','20-row mean dollar volume']
plot=r'''\begin{center}\begin{tikzpicture}\begin{axis}[deck,width=12cm,height=4cm,xmin=-0.8,xmax=1.9,ymin=0.4,ymax=6.6,ytick={1,...,6},yticklabels={{20-row mean dollar volume},{5-row mean auction},{Previous auction},{Early close},{Month-end},{Quarterly options expiry}},ymajorgrids=false,xmajorgrids=true,xlabel={Coefficient in transformed inputs},xtick={-0.5,0,0.5,1,1.5}]
\addplot[Muted,dashed] coordinates {(0,0.4)(0,6.6)};
'''
for i,n in enumerate(names):
    v=g.loc[n];y=6-i
    plot+=f'\\addplot[Teal,thick] coordinates {{({v["min"]:.7f},{y})({v["max"]:.7f},{y})}};\n'
    plot+=f'\\addplot[only marks,Teal,mark=*,mark size=2.5pt] coordinates {{({v["mean"]:.7f},{y})}};\n'
plot+=r'\end{axis}\end{tikzpicture}\end{center}'
write('19_ridge_importance.tex','Ridge: coefficients and variable interpretation',plot+r'''
\small Dots show mean coefficients across development fits. Lines show the fitted minimum--maximum range.\par\medskip
Signs are stable for these inputs. Coefficient magnitudes are not a universal importance ranking across flags and scaled continuous variables.
''','Source: selected compact ridge, coefficients from the 2022--2024 evaluation fits. Ranges are not confidence intervals.',
'Interpret coefficients jointly with model specification and feature-family tests. These are conditional associations, not causal effects. Correlated histories can share or offset signal. The negative median20 coefficient partly reflects target normalization, so this display uses selected calendar, auction and liquidity inputs rather than ranking all slopes by magnitude. Full evidence remains in data/ridge\_coefficient\_evidence.csv.',40)

write('20_tree_methods.tex','2. Tree methods',r'''
\small
\renewcommand{\arraystretch}{1.25}
\par\noindent\begin{tabularx}{\textwidth}{@{}p{2.0cm}p{3.8cm}X@{}}
\toprule\textbf{Model} & \textbf{Fitting approach} & \textbf{Tuning explored}\\\midrule
LightGBM & Leaf-wise boosted trees & Leaves, learning rate, minimum leaf size, row/feature sampling and penalties. Eight final configurations.\\[0.2cm]
CatBoost & Symmetric boosted trees & Depth 6/8 and L2 penalty 3/10, with learning rate 0.08. Four configurations.\\[0.2cm]
XGBoost & Regularized histogram-based boosting & Depth 4/6/8, learning rate, child weight, sampling and penalties. Four declared configurations.\\\bottomrule
\end{tabularx}
\par\medskip
\textbf{Common comparison:} median-relative log target, 61 sources, historical validation and the same eligible evaluation rows.\par\medskip
Trees allow thresholds and interactions between auction history, liquidity and known events.
''','Sources: saved LightGBM search and fresh CatBoost/XGBoost experiment plan. Grids are bounded research searches.',
'Open the tree section as its own model-development stage. The starting LightGBM fit uses the 58 compact sources; its later ratios make 61. The fresh three-family comparison uses 750k tuning, 150k validation and 1M refit caps with shared samples and preprocessing. LightGBM historical choices came from eight configurations; CatBoost and XGBoost each search four. The learning procedures differ, so this is a comparison of declared recipes, not exhaustive family optimization.',45)

reuse('20_lightgbm_steps.tex','21_lightgbm_development.tex','LightGBM: development and specification')
p=S/'21_lightgbm_development.tex';s=p.read_text().replace('A: 58-source control','A: initial 58-source fit').replace('Source: published LightGBM improvement series.','Source: LightGBM development study.');p.write_text(s)

lt_path=R/'outputs/eda/16a_lightgbm_improvements/hyperparameter_validation.csv'
bt_path=R/'outputs/experiments/28_daily_booster_comparison/validation_trials.csv'
l=pd.read_csv(lt_path);b=pd.read_csv(bt_path)
shutil.copyfile(lt_path,H/'data/tree_tuning_lightgbm.csv');shutil.copyfile(bt_path,H/'data/tree_tuning_catboost_xgboost.csv')
def curve(d,x,y,title):
    co=' '.join(f'({int(r[x])+1},{float(r[y]):.7f})' for _,r in d.sort_values(x).iterrows())
    return r'\begin{tikzpicture}\begin{axis}[deck,width=4.5cm,height=3.6cm,title={'+title+r'},title style={font=\small\bfseries},xtick=data,xlabel={Configuration},tick label style={font=\tiny},label style={font=\tiny},ymin=0.565,ymax=0.585,ytick={0.565,0.575,0.585},yticklabel style={/pgf/number format/.cd,fixed,precision=3} ]\addplot[Teal,thick,mark=*,mark size=2pt] coordinates {'+co+r'};\end{axis}\end{tikzpicture}'
lp=l[(l.test_year==2022)&(l.candidate=='lgbm_61_ratios_large_tuned')]
assert len(lp)==8
plots=[curve(lp,'config_id','validation_rmse_log','LightGBM'),curve(b[(b.year==2022)&(b.family=='catboost')],'config_id','validation_log_rmse','CatBoost'),curve(b[(b.year==2022)&(b.family=='xgboost')],'config_id','validation_log_rmse','XGBoost')]
write('22_tree_tuning.tex','Tree methods: chronological tuning',r'\centering\begin{tabular}{@{}ccc@{}}'+ ' & '.join(plots)+r'\end{tabular}'+r'''
\raggedright\small
\textbf{Illustration:} tune on 2016--2020 and validate on 2021 before forecasting 2022.\par\medskip
Each family selects a configuration and tree count from historical validation. Refit on 2017--2021, then score all eligible 2022 rows.\par\medskip
\textbf{Full comparison:} repeat the chronology for 2022--2025. Only 2022--2024 drive development selection.
''','Plots: historical 2022-fold LightGBM search and fresh 2022-fold CatBoost/XGBoost searches. Vertical axis: validation log RMSE.',
'Configuration numbers are display labels beginning at one. LightGBM chooses published config 0 (display 1) with 671 trees; CatBoost chooses config 3 (display 4), and XGBoost config 3 (display 4). Historical LightGBM and fresh booster searches have slightly different runtime/sample provenance. Use curves to show within-family selection, not a new matched validation ranking. The subsequent fresh out-of-time comparison supplies the matched performance conclusion.',50)

reuse('21_importance.tex','23_tree_importance.tex','Tree methods: variable importance')
reuse('22_booster_comparison.tex','24_booster_comparison.tex','LightGBM, CatBoost and XGBoost: results')
reuse('23_booster_years.tex','25_booster_years.tex','Tree methods: results by year')
reuse('24_splines.tex','26_splines.tex','3. Problem-specific methods: splines')
reuse('25_tail_mixture.tex','27_tail_mixture.tex','Problem-specific methods: tail-aware mixture')
reuse('28_hmm_motivation.tex','28_hmm_motivation.tex','4. HMM regimes: motivation and construction')
reuse('29_hmm_results.tex','29_hmm_results.tex','HMM regimes: forecast results')
reuse('30_final_decision.tex','30_final_decision.tex','Daily model selection')
p=S/'30_final_decision.tex';s=p.read_text().replace(r'\textbf{Research extensions:} event history for the champion; Tweedie for an aggregate-volume objective.',r'\textbf{Remaining work:} improve spike-day forecasts and aggregate underprediction, then validate on an untouched forward period.');p.write_text(s)
for n in ['31_forecast_example.tex','32_conclusion.tex','33_neural_appendix.tex','34_search_appendix.tex','35_extra_metrics.tex','36_limitations.tex','37_references.tex']:
    reuse(n,n)
p=S/'34_search_appendix.tex';p.write_text('\n'.join(x for x in p.read_text().split('\n') if 'Tweedie/event' not in x))
p=S/'36_limitations.tex';s=p.read_text().replace(' Tweedie/event uses 20-session circular blocks within each year.','');p.write_text(s)

# Chapters appear in the PDF outline and have explicit numbered opening titles.
files=sorted(S.glob('*.tex'))
assert len(files)==37
chapter={15:'Ridge and model specification',20:'Tree methods',26:'Splines and tail-aware mixtures',28:'HMM regimes'}
master='\\input{theme.tex}\n\\begin{document}\n'
for p in files:
    n=int(p.name[:2])
    if n in chapter:master+='\\section{'+chapter[n]+'}\n'
    if n==33:master+='\\appendix\n'
    master+='\\input{slides/'+p.name+'}\n'
master+='\\end{document}\n'
(H/'daily_model_final.tex').write_text(master)
print('Reorganized 4 model chapters. Removed former slides 19, 26 and 27; retained 32 main slides + 5 appendix slides.')
