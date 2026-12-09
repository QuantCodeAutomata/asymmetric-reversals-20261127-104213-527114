"""Reproduce the two-period comparison from licensed monthly portfolio returns in a restored release."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
def verify_security_returns(root,only_month=None):
 out=root/"outcomes";primary="fx_last_trade_delist30_gross"
 p=pd.read_parquet(root/'model/positions.parquet');p=p[p['sample']=='paired'].copy()
 if only_month:p=p[p.holding_month==only_month].copy()
 if p.empty:raise ValueError('No paired holdings in requested window')
 p['w']=p.weight*np.where(p.side=='long',1.,-1.)
 s=pd.read_csv(out/'portfolio_months.csv');s=s[(s['sample']=='paired')&(s.execution=='lag')].set_index(['holding_month','series'])
 # Rebuild returns for all holdings from stock-level prices, dividends, FX quotes and documented floors.
 fx=pd.read_parquet(out/'foreign_cash.parquet');fx=fx[fx.execution=='lag'].set_index(['formation','ticker'])
 last=pd.read_parquet(out/'last_trades.parquet');last=last[last.execution=='lag'].set_index(['formation','ticker'])
 delta=0.; count=0
 for (form,month),g in p.groupby(['formation','holding_month']):
  q=pd.read_parquet(out/'monthly'/(str(form.date())+'.parquet'),columns=['ticker','lag_total_return','lag_status','lag_price_return','lag_cash_yield','lag_return_floor']).set_index('ticker')
  f=fx.xs(form,level='formation') if form in fx.index.get_level_values(0) else fx.iloc[0:0].droplevel(0)
  price=q.lag_price_return;cash=q.lag_cash_yield.fillna(f.known_usd_cash);r=q.lag_total_return.copy()
  exact=f.index[f.issuer_or_raw_usd_only].intersection(q.index);r.loc[exact]=price.loc[exact]+cash.loc[exact]
  known=price+cash.fillna(0.);floor=q.lag_return_floor.fillna(known)
  value=r.fillna(known).fillna(floor.clip(lower=0)).fillna(0.)
  cvr=q.lag_status.eq('terminal_claim_unpriced');value.loc[cvr]=floor[cvr]
  de=q.lag_status.eq('delisted_payoff_unobserved');marks=last.xs(form,level='formation') if form in last.index.get_level_values(0) else last.iloc[0:0].droplevel(0)
  x=marks.reindex(q.index); scenario=.7*x.last_price_gross.fillna(1.)-1+x.recorded_usd_cash_to_last.fillna(0.)
  value.loc[de]=np.maximum(floor[de].fillna(-1.),scenario[de])
  value=r.fillna(price+f.fx_cash).fillna(value)
  w=g.set_index('ticker');real=(w.w*value.reindex(w.index)).groupby(w.signal).sum()
  for sig in ['RES','ASRES']:
   err=abs(s.loc[(month,sig),primary]-real[sig]);delta=max(delta,err);count+=1
 if delta>1e-8:raise ValueError(('return mismatch',delta))
 receipt={'stock_level_portfolio_months':count,'max_return_difference':delta}
 return receipt

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('monthly',type=Path);parser.add_argument('--verify-release',type=Path,help='Independent cross-check against the signed positions and stock-level outcomes in this release directory');args=parser.parse_args()
 df=pd.read_csv(args.monthly)
 book=df[df['sample'].eq('paired')&df.execution.eq('lag')].copy()
 book['sample_window']=np.select([book.holding_month.le('2022-12'),book.holding_month.le('2026-11'),book.holding_month.eq('2026-12')],['overlap','post_2022','dec4'],default='outside')
 assert not book.duplicated(['series','holding_month']).any()
 gross='fx_last_trade_delist30_gross';net=gross+'_conditional_net_10bp'
 calc=book[book.sample_window.ne('outside')].groupby(['sample_window','series'])[[gross,net]].mean().mul(100)
 if args.verify_release:print('Security-level validation',verify_security_returns(args.verify_release))
 print(calc.rename(columns={gross:'mean gross %',net:'mean at 10 bp %'}).round(5).to_string())
if __name__=='__main__':main()
