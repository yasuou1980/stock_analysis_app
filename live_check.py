"""事前登録した live 答え合わせの集計 (G7 / インバース型SELL / 押し目候補 / 欠損日)。

使い方: python3 live_check.py  (results/signals_history.csv を使う。ネットワーク不要)
判定基準と結果は docs/signal_accuracy_2026-07.md (2026-10-06, 2026-12-01) を参照。
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import signal_tracker as st_
h = pd.read_csv('results/signals_history.csv', dtype={'signal_date': str})
h['signal_date'] = pd.to_datetime(h['signal_date'])
INV = {"SOXS","SQQQ","SPXS"}; LEV = {"SOXL","TQQQ","UPRO","TECL","TSLL","NUGT","FNGG"}
cls = lambda t: 'inverse' if t in INV else ('long_lev' if t in LEV else 'plain')
V7 = pd.Timestamp('2026-09-03'); PB = pd.Timestamp('2026-11-09')
px = st_._price_panel(h)
print(f'履歴: {h.signal_date.min().date()}〜{h.signal_date.max().date()} / 価格パネル最終 {px.index.max().date()}')
v7days = px.index[px.index >= V7]
# ベースレート (v7期間・単純保有, 10d)
f10 = px.shift(-10) / px - 1
def base(mask_cols, start):
    x = f10.loc[f10.index >= start, mask_cols].stack().dropna()
    return len(x), (x > 0).mean() * 100, x.mean() * 100
allc = list(px.columns); plain = [t for t in allc if cls(t)=='plain']; inv = [t for t in allc if cls(t)=='inverse']
for lbl, cols in (('全30銘柄', allc), ('plain', plain), ('inverse', inv)):
    n, up, avg = base(cols, V7); print(f'  v7期間ベース {lbl:<8} 10d n={n} 上昇率{up:.1f}% 平均{avg:+.2f}%')
_, up_all, _ = base(allc, V7); _, up_plain, _ = base(plain, V7); _, up_inv, _ = base(inv, V7)

def report(df, lbl, base_up_list):
    df = df.copy(); df['cls'] = df.ticker.map(cls)
    c = df.dropna(subset=['fwd_10d'])
    if c.empty: print(f'{lbl}: 10d確定 0件'); return
    win = (c.fwd_10d > 0).mean() * 100
    s = f'{lbl}: onset {len(df)}件 / 10d確定 {len(c)}件 / ユニーク銘柄 {c.ticker.nunique()} / 発火日 {c.signal_date.nunique()} / 10d勝率 {win:.1f}% 平均 {c.fwd_10d.mean()*100:+.2f}%'
    for nm, bu in base_up_list: s += f' | edge(vs {nm}) {win-(100-bu):+.1f}pt'
    print(s)

# (a) 抑制された plain SELL
sup = st_.compute_suppressed_performance(h)
sup = sup[(sup.signal_date >= V7) & (sup.signal == 'SELL') & (sup.ticker.map(cls) == 'plain')]
print('\n(a) G7が抑制した plain SELL (SELL勝率=下落した割合、edge = 勝率 − 同期間の下落率)')
report(sup, '  トレンド+逆張り計', [('全30', up_all), ('plain', up_plain)])
for s in ('トレンドフォロー', '逆張り'): report(sup[sup.strategy == s], f'    {s}', [('全30', up_all), ('plain', up_plain)])
# (b) インバース型 SELL (最終シグナル)
on = st_.compute_onset_performance(h)
inv_sell = on[(on.signal_date >= V7) & (on.signal == 'SELL') & (on.ticker.isin(INV))]
print('\n(b) インバース型 SELL (実際に出たシグナル)')
report(inv_sell, '  計', [('全30', up_all), ('inverse', up_inv)])
for s in ('トレンドフォロー', '逆張り'): report(inv_sell[inv_sell.strategy == s], f'    {s}', [('全30', up_all), ('inverse', up_inv)])
# (c) 相場局面
print('\n(c) 相場局面 (v7開始 → 最終日の終値変化)')
last = px.index.max(); first = px.index[px.index >= V7][0]
for t in ('SPY','QQQ','SOXL','SOXS','SQQQ','SPXS','IWM'):
    if t in px: print(f'  {t:<5} {px.at[last,t]/px.at[first,t]*100-100:+6.1f}%', end='')
ew = (px.pct_change().mean(axis=1) + 1).cumprod()
print(f'\n  等加重指数: 開始比 最高 {ew.loc[first:].max()/ew[first]*100-100:+.1f}% / 最安 {ew.loc[first:].min()/ew[first]*100-100:+.1f}% / 最終 {ew[last]/ew[first]*100-100:+.1f}%')
for t in ('SOXS','SQQQ','SPXS'):
    s = px[t].loc[first:]; print(f'  {t} 期間中の最高 {s.max()/s.iloc[0]*100-100:+.1f}% / 最安 {s.min()/s.iloc[0]*100-100:+.1f}%')
# 6 押し目候補
pb = on[(on.strategy == '押し目候補') & (on.signal == 'BUY') & (on.signal_date >= PB)].copy()
print('\n(6) 押し目候補 BUY onset (11-09〜)')
pbase = f10.loc[f10.index >= PB, [t for t in allc if cls(t)!='inverse']]
pb_up = pbase.stack().dropna().gt(0).mean()*100
c = pb.dropna(subset=['fwd_10d'])
tmean = pbase.mean()
if len(c):
    ex = (c.fwd_10d - c.ticker.map(tmean)).mean()*100
    print(f'  onset {len(pb)}件 / 10d確定 {len(c)}件 / ユニーク {c.ticker.nunique()} / 10d勝率 {(c.fwd_10d>0).mean()*100:.1f}% (同期間上昇率 {pb_up:.1f}%, 勝率差 {(c.fwd_10d>0).mean()*100-pb_up:+.1f}pt) / 銘柄補正超過 {ex:+.2f}pt')
else:
    print(f'  onset {len(pb)}件 / 10d確定 0件')
print('  onset一覧:', [(str(r.signal_date.date()), r.ticker, None if pd.isna(r.fwd_10d) else round(r.fwd_10d*100,1)) for r in pb.itertuples()])
# 5 欠損日
cnt = h.groupby('signal_date').size()
exp = pd.Series(np.where(cnt.index >= pd.Timestamp('2026-11-06'), 90, 60), index=cnt.index)
gaps = cnt[cnt < exp]
print('\n(5) 欠損日 (満行未満):', {str(d.date()): int(n) for d, n in gaps.items()})
