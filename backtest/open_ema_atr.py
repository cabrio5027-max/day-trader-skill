#!/usr/bin/env python3
"""Backtest: erste 5-Min-Kerze nach US-Eroeffnung vs. EMA -> Long/Short, ATR-Stop + ATR-Trailing.

Regeln
- Signal-Kerze: 5-Min-Kerze 09:30-09:35 New York (= 15:30 Schweizer Zeit, ausser in den
  Wochen, in denen USA und Europa unterschiedlich auf Sommerzeit stellen: dann 14:30).
- Close > EMA(n, 5 Min) -> Long, Close < EMA -> Short. Einstieg zum Close dieser Kerze.
- Anfangs-Stop = Einstieg -/+ k * ATR(14, 5 Min, Wilder).
- Trailing: nach jeder abgeschlossenen 5-Min-Kerze Stop = max(Stop, Close - k*ATR) (Short gespiegelt).
  Der Stop wird nur nachgezogen, nie zurueck. Kein Kursziel. Haltedauer unbegrenzt (ueber Nacht).
- Ausstieg: Kerze erreicht den Stop -> Fill am Stop; oeffnet sie schon jenseits (Gap) -> Fill am Open.
- Solange ein Trade offen ist, wird kein neues Signal genommen (max. 1 Position pro Markt).
- 1 % Risiko pro Trade auf das aktuelle Kapital (Zinseszins). R = Gewinn / Anfangsrisiko, nach Kosten.
- Kosten pro Trade: Spread+Kommission (Anteil vom Preis, Hin- und Rueckweg zusammen),
  Slippage auf Stop-Ausstieg, Finanzierung pro Nacht (CFD-Swap) als Anteil vom Preis.

Eingabe: CSV mit 1- oder 5-Min-Kerzen. Erkannt werden u. a. MetaTrader-5-Export
(<DATE> <TIME> <OPEN> <HIGH> <LOW> <CLOSE> ...) und Spalten wie time/datetime,open,high,low,close.
--tz gibt die Zeitzone der Datei an (MT5-Server meist Etc/GMT-2 bzw. "EET"-artig; TradingView UTC).
"""
import argparse, sys, re
import numpy as np, pandas as pd

COSTS = {  # roundtrip spread+kommission, slippage am stop, finanzierung pro nacht (anteil vom preis)
    "NAS100": (0.00010, 0.00005, 0.00020),
    "SPX500": (0.00010, 0.00005, 0.00020),
    "XAUUSD": (0.00015, 0.00005, 0.00020),
    "BTCUSD": (0.00100, 0.00020, 0.00030),
}

def load(path, tz):
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [re.sub(r"[<>\s]", "", c).lower() for c in df.columns]
    if "date" in df and "time" in df:
        ts = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str))
    else:
        col = next(c for c in df.columns if c in ("time", "datetime", "timestamp", "date", "gmttime", "localtime"))
        ts = pd.to_datetime(df[col], utc=False, dayfirst=False, format="mixed")
    ts = pd.DatetimeIndex(ts)
    ts = ts.tz_localize(tz) if ts.tz is None else ts
    out = pd.DataFrame({k: df[k].astype(float).values for k in ("open", "high", "low", "close")},
                       index=ts.tz_convert("America/New_York"))
    out = out[~out.index.duplicated()].sort_index()
    return out.resample("5min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()

def indicators(b, ema_n):
    ema = b["close"].ewm(span=ema_n, adjust=False).mean()
    pc = b["close"].shift()
    tr = pd.concat([b["high"] - b["low"], (b["high"] - pc).abs(), (b["low"] - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    return ema.values, atr.values

def run(b, ema_n, k, costs):
    spread, slip, swap = costs
    o, h, l, c = (b[x].values for x in ("open", "high", "low", "close"))
    ema, atr = indicators(b, ema_n)
    idx = b.index
    sig = np.where((idx.hour == 9) & (idx.minute == 30) & (idx.dayofweek < 5))[0]
    sig = sig[sig >= 60]  # warm-up fuer EMA/ATR
    trades, i_free = [], 0
    for s in sig:
        if s < i_free or c[s] == ema[s] or not atr[s] > 0:
            continue
        d = 1 if c[s] > ema[s] else -1
        e = c[s]; risk = k * atr[s]; stop = e - d * risk
        exit_px, j = None, s + 1
        while j < len(c):
            if d == 1 and l[j] <= stop:
                exit_px = min(o[j], stop); break
            if d == -1 and h[j] >= stop:
                exit_px = max(o[j], stop); break
            ns = c[j] - d * k * atr[j]
            stop = max(stop, ns) if d == 1 else min(stop, ns)
            j += 1
        if exit_px is None:
            break  # offener Trade am Datenende -> nicht gewertet
        nights = len(np.unique(idx[s:j + 1].normalize())) - 1
        cost = e * (spread + slip) + e * swap * nights
        r = (d * (exit_px - e) - cost) / risk
        trades.append((idx[s], idx[j], d, e, exit_px, r, nights))
        i_free = j + 1
    return pd.DataFrame(trades, columns=["entry_time", "exit_time", "dir", "entry", "exit", "R", "nights"])

def stats(t, risk=0.01):
    if t.empty:
        return dict(Trades=0)
    eq = np.cumprod(1 + risk * t["R"].values)
    dd = (eq / np.maximum.accumulate(np.r_[1, eq])[1:] - 1).min()
    yrs = t.groupby(t["exit_time"].dt.year)["R"].apply(lambda r: np.prod(1 + risk * r.values) - 1)
    out = dict(Trades=len(t), Treffer=f"{(t.R > 0).mean():.0%}", R_pro_Trade=round(t.R.mean(), 3),
               Rendite=f"{eq[-1] - 1:+.1%}", MaxDD=f"{dd:.1%}", Long=int((t.dir == 1).sum()),
               Naechte=round(t.nights.mean(), 1))
    out.update({str(y): f"{v:+.1%}" for y, v in yrs.items()})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="MARKT=pfad.csv, z.B. NAS100=ustec.csv (Markt: NAS100 SPX500 XAUUSD BTCUSD)")
    ap.add_argument("--tz", default="UTC", help="Zeitzone der Dateien, z.B. UTC oder Etc/GMT-2")
    ap.add_argument("--since", default="2019-01-01")
    ap.add_argument("--emas", default="9,20,50"); ap.add_argument("--atrs", default="1.5,2,3")
    ap.add_argument("--risk", type=float, default=0.01); ap.add_argument("--no-costs", action="store_true")
    ap.add_argument("--out", default="backtest_results", help="Ordner fuer Ergebnisse")
    a = ap.parse_args()
    import os; os.makedirs(a.out, exist_ok=True)
    rows = []
    for f in a.files:
        mkt, path = f.split("=", 1)
        b = load(path, a.tz); b = b[b.index >= pd.Timestamp(a.since, tz="America/New_York") - pd.Timedelta(days=5)]
        print(f"{mkt}: {len(b)} 5-Min-Kerzen {b.index[0]:%Y-%m-%d} .. {b.index[-1]:%Y-%m-%d}", file=sys.stderr)
        costs = (0, 0, 0) if a.no_costs else COSTS.get(mkt, (0.0002, 0.0001, 0.0002))
        for en in map(int, a.emas.split(",")):
            for k in map(float, a.atrs.split(",")):
                t = run(b, en, k, costs)
                t = t[t.entry_time >= pd.Timestamp(a.since, tz="America/New_York")]
                t.to_csv(f"{a.out}/trades_{mkt}_ema{en}_atr{k}.csv", index=False)
                rows.append(dict(Markt=mkt, EMA=en, ATR=k, **stats(t, a.risk)))
    res = pd.DataFrame(rows).fillna("")
    res.to_csv(f"{a.out}/zusammenfassung.csv", index=False)
    print(res.to_string(index=False))

if __name__ == "__main__":
    main()
