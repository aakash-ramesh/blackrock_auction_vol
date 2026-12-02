"""Collect the published notebook figures and matching data used by the final slides."""
import base64
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'final presentation/.build/visual_assets'
OUT.mkdir(exist_ok=True, parents=True)
NB = ROOT / 'master_research'
DATA = ROOT / 'final presentation/beamer/data'
def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))
def nb_image(n, cell, label, index=0):
    book = next(NB.glob(n + '_*ipynb'))
    outputs = json.loads(book.read_text())['cells'][cell]['outputs']
    png = [o['data']['image/png'] for o in outputs if 'image/png' in o.get('data', {})][index]
    (OUT / (label + '.png')).write_bytes(base64.b64decode(png))
for spec in [('01',24,'distribution'),('01',8,'coverage'),('02',6,'hexbin'),('03',17,'ratios'),('08',8,'splines'),('06',11,'iterations',1),('04',22,'segmentation')]:
    nb_image(*spec)
ev=NB/'empirical_evidence'
daily=rows(ev/'daily_panel.csv')
annual=[(y,*[100*mean(float(r[k]) for r in daily if int(r['yr'])==y) for k in ['fraction','weighted_share']]) for y in range(2017,2026)]
window=[(int(r['offset']),100*float(r['mean_change']),100*float(r['low']),100*float(r['high'])) for r in rows(ev/'event_windows.csv') if r['event']=='quarterly_expiry' and r['outcome']=='fraction']
coeff=[r for r in rows(DATA/'ridge_coefficient_evidence.csv') if r['candidate']=='rolling5_residual_auction_calendar_liquidity']
terms={'quarterly_options_expiry':'Quarterly options expiry','is_last_trading_day_month':'Month-end','is_early_close':'Early close','lag1_auction_volume':'Previous auction','avg5_auction_volume':'Five-day mean auction','avg20_dollar_volume':'20-day mean dollar volume'}
coefs=[[label,*[float(next(r['coefficient'] for r in coeff if int(r['test_year'])==yr and r['output_feature']==term)) for yr in range(2022,2025)]] for term,label in terms.items()]
family_ids=['lightgbm_reference','catboost','xgboost']
importance=rows(ROOT/'outputs/experiments/28_daily_booster_comparison/feature_importance.csv')
ranked=[]
for family in family_ids:
    vals=defaultdict(list)
    for r in importance:
        if r['family']==family and int(r['year'])<2025:
            vals[r['feature']].append(float(r['importance_share']))
    ranked.append(sorted(vals, key=lambda k:-mean(vals[k])))
names={'quarterly_options_expiry':'Quarterly options expiry','trading_days_to_quarter_end':'Days to quarter-end','trading_days_to_month_end':'Days to month-end','ratio_lag1_med20':'Prior auction / median₂₀','ratio_avg5_med20':'Five-day mean / median₂₀','is_last_trading_day_month':'Month-end','median20_auction_volume':'20-day auction median','avg20_dollar_volume':'20-day dollar volume'}
keys=list(dict.fromkeys(k for rank in ranked for k in rank[:3]))
importance_matrix=[[names.get(k,k.replace('_',' ')),*[rank.index(k)+1 if k in rank else None for rank in ranked]] for k in keys]
reg=rows(ROOT/'final presentation/pptx/research/regime_metrics.csv')
regpairs=[[int(y),*[float(next(r['rmse_log'] for r in reg if r['year']==str(y) and r['model']==m)) for m in ['champion_control','champion_plus_regime']]] for y in range(2022,2026)]
jpm=rows(DATA/'jpm_2024_h1_forecast.csv')
peak=max(jpm,key=lambda r:float(r['auction_volume']))
cal=rows(ROOT/'outputs/experiments/22_tail_mixture/probability_calibration.csv')
calibration={str(y):[[float(r['mean_probability']),float(r['observed_rate'])] for r in cal if int(r['test_year'])==y] for y in range(2022,2026)}
# Re-layout the six notebook-02 distributions as a wide, native-unit figure.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
hist=rows(DATA/'revised_target_histograms.csv')
specs=[('raw_volume','Auction shares','Millions of shares'),('median20_ratio','Relative to 20-day median','Multiple of median'),('lag1_pct_growth','One-day growth','Fractional change'),('log_volume','Log auction size','log(1 + shares)'),('median20_log_residual','Log deviation from median','Difference in logs'),('lag1_log_growth','One-day log growth','Difference in logs')]
plt.rcParams.update({'font.family':'Arial','font.size':11,'text.color':'#0B1033','axes.labelcolor':'#3E4955','xtick.color':'#586271','ytick.color':'#586271'})
fig,axs=plt.subplots(2,3,figsize=(13.2,4.75),constrained_layout=True)
for ax,(key,title,xlabel) in zip(axs.flat,specs):
    b=[r for r in hist if r['target']==key]
    ax.bar([float(r['x']) for r in b],[float(r['share_percent']) for r in b],width=float(b[0]['width']),color='#238769' if key=='median20_log_residual' else '#377cbe',linewidth=0)
    ax.set(title=title,xlabel=xlabel,ylabel='Stock-days (%)')
    ax.xaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#AEBBC7')
fig.savefig(OUT/'target_distributions.png',dpi=160);plt.close(fig)
out=dict(annual=annual,window=window,coefs=coefs,importance=importance_matrix,regime=regpairs,peak=peak,jpm=jpm,calibration=calibration)
(OUT/'evidence.json').write_text(json.dumps(out))
print('Annual concentrations', annual[0],annual[-1], 'Rank rows', importance_matrix, 'Peak',peak)
