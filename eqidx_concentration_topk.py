""
from __future__ import annotations
import sys, math, json, datetime as dt
import numpy as np
REPO="/app"
sys.path.insert(0,f"{REPO}/scripts"); sys.path.insert(0,REPO)
import eqidx_bakeoff as B
import pandas as pd

DAY=B.DAY
COMM_BPS=B.COMM_BPS
VOL_FLOOR=B.VOL_FLOOR

def ds(ms): return B.ds(ms)

def riskadj_mom(mk, i, lb):
    ""
    c=mk["c"]
    if i<max(lb,61) or c[i-lb]<=0 or not np.isfinite(c[i]): return None
    v=mk["vol60"][i]
    if not np.isfinite(v) or v<=0: return None
    m=c[i]/c[i-lb]-1.0
    return m/max(v,VOL_FLOOR)

def run_concentration(M, days, S, k, lb, require_pos=True, cost_on=True):
    ""
    names=list(M); d0=int(days[0]); nd=len(days)
    sig_idx={g:np.searchsorted(M[g]["ts"],S+(DAY-1),side="right")-1 for g in names}
    R=len(S)
    pnl_port=np.zeros(nd)
    pnl_c={g:np.zeros(nd) for g in names}
    exp_day=np.zeros(nd)
    exp_cnt=np.zeros(nd)
    wt={g:0.0 for g in names}
    pending={g:None for g in names}
    pend_after={g:-1 for g in names}
    n_trades=0
    for r in range(R):
        s_day=int(S[r])

        scored=[]
        for g in names:
            i=int(sig_idx[g][r])
            sc=riskadj_mom(M[g],i,lb)
            if sc is None: continue

            c=M[g]["c"]; rawmom=c[i]/c[i-lb]-1.0
            scored.append((sc,rawmom,g))

        scored.sort(key=lambda x:-x[0])
        chosen=[]
        for sc,rawmom,g in scored[:k]:
            if require_pos and rawmom<=0.0:
                continue
            chosen.append(g)
        tgt={g:0.0 for g in names}
        if chosen:
            w=1.0/float(k)
            for g in chosen:
                tgt[g]=w

        s_end=s_day+DAY-1
        for g in names:
            if tgt[g]!=wt[g] or pending[g] is not None:
                pending[g]=tgt[g]; pend_after[g]=s_end

        for g in names:
            ts=M[g]["ts"]; o=M[g]["o"]; c=M[g]["c"]; tick=M[g]["tick"]
            i_s=int(sig_idx[g][r])
            E=int(sig_idx[g][r+1]) if r+1<R else len(ts)-1
            for i in range(i_s+1,E+1):
                if i<1 or i>=len(c): continue
                gp=int((ts[i]-d0)//DAY)
                if gp<0 or gp>=nd: continue
                if pending[g] is not None and ts[i]>pend_after[g]:
                    newq=pending[g]; dq=newq-wt[g]
                    if dq!=0.0:
                        slip_ret=tick/o[i] if o[i]>0 else 0.0
                        cost=abs(dq)*(COMM_BPS/1e4)+abs(dq)*slip_ret if cost_on else 0.0
                        pnl_c[g][gp]-=cost; pnl_port[gp]-=cost
                        n_trades+=1
                    wt[g]=newq; pending[g]=None
                if wt[g]!=0.0 and c[i-1]>0 and np.isfinite(c[i]):
                    rr=wt[g]*(c[i]/c[i-1]-1.0)
                    pnl_c[g][gp]+=rr; pnl_port[gp]+=rr

    exp_day, exp_cnt = _exposure_statemachine(M, days, S, k, lb, require_pos)
    return {"pnl_port":pnl_port,"pnl_c":pnl_c,"n_trades":n_trades,
            "exp_day":exp_day,"exp_cnt":exp_cnt}

def _exposure_statemachine(M, days, S, k, lb, require_pos):
    ""
    names=list(M); d0=int(days[0]); nd=len(days)
    sig_idx={g:np.searchsorted(M[g]["ts"],S+(DAY-1),side="right")-1 for g in names}
    R=len(S)

    wt_sched=[]
    for r in range(R):
        scored=[]
        for g in names:
            i=int(sig_idx[g][r]); sc=riskadj_mom(M[g],i,lb)
            if sc is None: continue
            c=M[g]["c"]; rawmom=c[i]/c[i-lb]-1.0
            scored.append((sc,rawmom,g))
        scored.sort(key=lambda x:-x[0])
        chosen=[]
        for sc,rawmom,g in scored[:k]:
            if require_pos and rawmom<=0.0: continue
            chosen.append(g)
        d={}
        if chosen:
            w=1.0/float(k)
            for g in chosen: d[g]=w
        wt_sched.append((int(S[r]), d))
    exp_day=np.zeros(nd); exp_cnt=np.zeros(nd)

    live_day=np.zeros(nd,dtype=bool)
    pos_by_day=[dict() for _ in range(nd)]

    wt={g:0.0 for g in names}

    for g in names:
        ts=M[g]["ts"]; c=M[g]["c"]
        events=[]
        for r in range(R):
            s_end=int(S[r])+DAY-1
            j=np.searchsorted(ts, s_end+1, side="left")
            if j>=len(ts): continue
            gp=int((ts[j]-d0)//DAY)
            new_w=wt_sched[r][1].get(g,0.0)
            events.append((gp,new_w))

        ev_i=0; cur=0.0

        gpos=((ts-d0)//DAY).astype(np.int64)
        livemask=np.zeros(nd,dtype=bool)
        for idx in range(len(ts)):
            gp=int(gpos[idx])
            if 0<=gp<nd and np.isfinite(c[idx]) and c[idx]>0: livemask[gp]=True
        live_day |= livemask
        events.sort()
        for d_idx in range(nd):
            while ev_i<len(events) and events[ev_i][0]<=d_idx:
                cur=events[ev_i][1]; ev_i+=1
            if cur!=0.0:
                exp_day[d_idx]+=abs(cur)
    exp_cnt=live_day.astype(float)
    return exp_day, exp_cnt

def block_bootstrap_t(excess, day_ts, L=21, NB=5000, seed=12345):
    ""
    x=np.asarray(excess,float)
    fin=np.isfinite(x)
    x=x[fin]; ts=np.asarray(day_ts,np.int64)[fin]
    n=len(x)
    if n<60: return float("nan"), float("nan")
    mean_emp=float(np.mean(x))

    months=np.array([dt.datetime.fromtimestamp(int(t)/1000,dt.timezone.utc).strftime("%Y-%m") for t in ts])
    uniq_m=np.unique(months)

    mblocks=[x[months==m] for m in uniq_m]
    nm=len(mblocks)
    if nm<12: return float("nan"), float("nan")
    rng=np.random.default_rng(seed)

    Lm=max(1,int(round(L/21)))
    boot_means=np.empty(NB)
    starts_pool=np.arange(nm)
    for b in range(NB):
        picked=[]
        total=0; target=nm
        while total<target:
            st=int(rng.integers(0,nm))
            for j in range(Lm):
                picked.append(mblocks[(st+j)%nm]); total+=1
                if total>=target: break
        allx=np.concatenate(picked)
        boot_means[b]=np.mean(allx)
    se=float(np.std(boot_means,ddof=1))
    t=mean_emp/se if se>0 else float("nan")

    centered=boot_means-np.mean(boot_means)
    p=float(np.mean(np.abs(centered)>=abs(mean_emp)))
    return round(float(t),3), round(p,4)

def main():
    M=B.load()
    days=B.build_grid(M)
    S=B.month_ends(days)
    n=len(days)
    print(f"# universe {len(M)} underlyings, grid {ds(days[0])}..{ds(days[-1])} ({n} days), {len(S)} rebal",flush=True)

    pas=B.passive_basket(M,days); pm=B.metrics(pas,days)
    ew25_cagr=float(pm["cagr_pct"])
    ndx_r=B.single_index_hold(M,days,"NDX"); ndm=B.metrics_own_window(ndx_r,M,"NDX")
    spx_r=B.single_index_hold(M,days,"SPX"); spm=B.metrics_own_window(spx_r,M,"SPX")
    print(f"BENCH EW-25: cagr={ew25_cagr} sh={pm['sharpe']} dd={pm['maxdd_pct']}",flush=True)
    print(f"BENCH NDX-hold({ndm['member']}) {ndm['span']}: cagr={ndm['cagr_pct']} sh={ndm['sharpe']} dd={ndm['maxdd_pct']}",flush=True)
    print(f"BENCH cash-anchor NDX={B.CASH_ANCHOR_CAGR_PCT['NDX']}%/yr SPX={B.CASH_ANCHOR_CAGR_PCT['SPX']}%/yr",flush=True)

    ew_daily=pas.copy()

    ndx_grid=np.zeros(n)
    d0=int(days[0]); tsn=np.asarray(ndx_r["ts"],np.int64); rn=np.asarray(ndx_r["ret"],float)
    for j in range(1,len(tsn)):
        gp=int((tsn[j]-d0)//DAY)
        if 0<=gp<n: ndx_grid[gp]=rn[j-1]

    GRID=[(1,252),(1,189),(1,126),(2,252),(2,189),(2,126)]
    REQUIRE_POS=True
    rows=[]
    for (k,lb) in GRID:
        res=run_concentration(M,days,S,k,lb,require_pos=REQUIRE_POS)
        port=res["pnl_port"]
        mt=B.metrics(port,days)

        ed=res["exp_day"]; ec=res["exp_cnt"]
        active=ec>0
        avg_exp=float(np.mean(ed[active])) if np.any(active) else float("nan")
        max_exp=float(np.max(ed)) if len(ed) else float("nan")

        eda=ed[active]
        pct_gt105=round(100.0*float(np.mean(eda>1.05)),3) if len(eda) else float("nan")
        p95_exp=round(float(np.percentile(eda,95)),3) if len(eda) else float("nan")

        exc_ew=port-ew_daily
        exc_ndx=port-ndx_grid
        t_ew,p_ew=block_bootstrap_t(exc_ew,days,L=21,NB=5000)
        t_ndx,p_ndx=block_bootstrap_t(exc_ndx,days,L=21,NB=5000)

        mid=n//2
        d_h1=days[:mid]; d_h2=days[mid:]
        m_h1=B.metrics(port[:mid],d_h1); m_h2=B.metrics(port[mid:],d_h2)
        ew_h1=B.metrics(ew_daily[:mid],d_h1); ew_h2=B.metrics(ew_daily[mid:],d_h2)
        oos_h1=m_h1["cagr_pct"]-ew_h1["cagr_pct"]
        oos_h2=m_h2["cagr_pct"]-ew_h2["cagr_pct"]
        oos_ok=(oos_h1>0) and (oos_h2>0)
        ct,cn,cpp,_=B.cluster_t_by_contract(res["pnl_c"])
        row={"k":k,"lb":lb,"cagr":mt["cagr_pct"],"sharpe":mt["sharpe"],"maxdd":mt["maxdd_pct"],
             "avg_exp":round(avg_exp,3),"max_exp":round(max_exp,3),
             "p95_exp":p95_exp,"pct_exp_gt105":pct_gt105,
             "ew25_pp":round(mt["cagr_pct"]-ew25_cagr,2),
             "ndx_pp":round(mt["cagr_pct"]-float(ndm["cagr_pct"]),2),
             "boot_t_ew25":t_ew,"boot_p_ew25":p_ew,
             "boot_t_ndx":t_ndx,"boot_p_ndx":p_ndx,
             "oos_h1_pp":round(oos_h1,2),"oos_h2_pp":round(oos_h2,2),"oos_ok":bool(oos_ok),
             "cluster_t":ct,"n_contracts":cn,"pctpos":cpp,"ntr":res["n_trades"]}
        rows.append(row)
        print(f"k={k} lb={lb}: cagr={mt['cagr_pct']:6.2f} sh={mt['sharpe']:.3f} dd={mt['maxdd_pct']:6.2f} "
              f"avg_exp={avg_exp:.3f} p95={p95_exp} %>1.05={pct_gt105} max={max_exp:.2f} | vsEW={row['ew25_pp']:+.2f}pp tEW={t_ew} pEW={p_ew} "
              f"| vsNDX={row['ndx_pp']:+.2f}pp tNDX={t_ndx} | oos[{oos_h1:+.2f},{oos_h2:+.2f}]ok={oos_ok} ntr={res['n_trades']}",flush=True)

    cand=[r for r in rows if r["avg_exp"]<=1.05]
    champ=max(cand,key=lambda r:r["ew25_pp"]) if cand else max(rows,key=lambda r:r["ew25_pp"])
    print("CHAMP="+json.dumps(champ),flush=True)
    out={"rows":rows,"champ":champ,"ew25":pm,"ndx_hold":ndm,"spx_hold":spm,
         "cash_anchor":{"ndx":B.CASH_ANCHOR_CAGR_PCT["NDX"],"spx":B.CASH_ANCHOR_CAGR_PCT["SPX"]},
         "grid":[ds(days[0]),ds(days[-1])],"n_underlyings":len(M)}
    print("JSON_RESULT="+json.dumps(out),flush=True)

    import os
    lbpath=f"{REPO}/ALPHA_LEADERBOARD.jsonl"
    appended=0
    with open(lbpath,"a") as f:
        for r in rows:
            sig=(r["boot_t_ew25"] is not None and isinstance(r["boot_t_ew25"],(int,float))
                 and abs(r["boot_t_ew25"])>=2.0 and r["oos_ok"])
            rec={"round":"R1","strategy":f"concentration_topk:k{r['k']}_lb{r['lb']}_riskadjmom",
                 "universe":"eqidx_25_fut_index","lev":1,"avg_exp":r["avg_exp"],
                 "cagr":r["cagr"],"ew25_pp":r["ew25_pp"],"spx_pp":None,"ndx_pp":r["ndx_pp"],
                 "sharpe":r["sharpe"],"maxdd":r["maxdd"],
                 "boot_t_ew25":r["boot_t_ew25"],"boot_t_spx":None,"boot_t_ndx":r["boot_t_ndx"],
                 "sharpe_ew25":pm["sharpe"],"sharpe_ndx":ndm["sharpe"],
                 "oos_h1_pp":r["oos_h1_pp"],"oos_h2_pp":r["oos_h2_pp"],
                 "oos_ok":bool(r["oos_ok"]),"sig":bool(sig),
                 "max_exp":r["max_exp"],"p95_exp":r["p95_exp"],"pct_exp_gt105":r["pct_exp_gt105"],
                 "ntr":r["ntr"]}
            f.write(json.dumps(rec)+"\n"); appended+=1
    print(f"APPENDED={appended} to {lbpath}",flush=True)

if __name__=="__main__":
    main()
