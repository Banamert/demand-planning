"""Retail demand planning: chronological ML evaluation and replenishment simulation."""
import argparse
import csv
from datetime import date, timedelta
import json
import math
from pathlib import Path
import random
from statistics import NormalDist
import numpy as np
from sklearn.linear_model import Ridge

ROOT=Path(__file__).resolve().parent
START=date(2025,1,1)
DAYS=730
HORIZON=28
SKUS=[
 ("SKU-01","Coffee","Kaffee",55,12),("SKU-02","Tea","Tee",34,6),
 ("SKU-03","Pasta","Nudeln",71,12),("SKU-04","Rice","Reis",43,10),
 ("SKU-05","Oat milk","Haferdrink",61,12),("SKU-06","Cereal","Müsli",31,8),
 ("SKU-07","Olive oil","Olivenöl",22,6),("SKU-08","Tomato sauce","Tomatensauce",39,12),
 ("SKU-09","Chocolate","Schokolade",54,12),("SKU-10","Sparkling water","Mineralwasser",95,24),
 ("SKU-11","Soap","Seife",29,6),("SKU-12","Paper towels","Küchenpapier",41,8)]

def calendar(day, sku_index):
    d=START+timedelta(days=day)
    # Promotions are pre-planned, including future dates; never inferred from sales.
    promo=int((day+sku_index*9)%53 in range(4))
    return d,promo

def features(days, sku_index):
    result=[]
    for day in days:
        d,promo=calendar(day,sku_index)
        phase=2*math.pi*(d.timetuple().tm_yday-1)/365.25
        result.append([day/365,math.sin(phase),math.cos(phase),promo]+
                      [int(d.weekday()==w) for w in range(6)])
    return np.array(result,dtype=float)

def generate(seed=2027):
    """Daily unconstrained demand (not observed sales during stockouts)."""
    rng=random.Random(seed)
    y=[]
    for i,(_,_,_,level,_) in enumerate(SKUS):
        values=[]
        for day in range(DAYS):
            d,promo=calendar(day,i)
            phase=2*math.pi*(d.timetuple().tm_yday-1)/365.25
            weekday=[-.06,-.04,0,.03,.13,.19,-.12][d.weekday()]
            trend=(i%3-0.5)*.045*day/365
            seasonal=.13*math.sin(phase)+(.10 if i%2 else -.10)*math.cos(phase)
            mean=level*(1+weekday+trend+seasonal+.36*promo)
            values.append(max(0,round(rng.gauss(mean,max(3,mean*.13)))))
        y.append(values)
    return np.array(y,dtype=int)

def predict(y,sku_index,origin,horizon=HORIZON):
    if origin<28 or origin>len(y) or horizon<1:
        raise ValueError("Invalid training cutoff or horizon")
    # Only observations strictly before the origin are available to both models.
    history=y[:origin]
    baseline=np.resize(history[-7:],horizon).astype(float)
    reg=Ridge(alpha=1.0)
    reg.fit(features(range(origin),sku_index),history)
    ml=np.maximum(0,reg.predict(features(range(origin,origin+horizon),sku_index)))
    return {"seasonal_naive":baseline,"ridge":ml}

def score(actual,pred):
    a=np.asarray(actual,dtype=float)
    p=np.asarray(pred,dtype=float)
    if a.shape!=p.shape or a.size==0: raise ValueError("Metrics require paired nonempty vectors")
    total=a.sum()
    return {"wape":float(100*np.abs(p-a).sum()/total) if total else None,
            "mae":float(np.abs(p-a).mean()),
            "bias":float(100*(p-a).sum()/total) if total else None}

def evaluate(data,origins):
    actual=[]
    preds={"seasonal_naive":[],"ridge":[]}
    sku_residuals=[{"seasonal_naive":[],"ridge":[]} for _ in SKUS]
    by_sku=[{"actual":[],"seasonal_naive":[],"ridge":[]} for _ in SKUS]
    for origin in origins:
        if origin+HORIZON>data.shape[1]: raise ValueError("Evaluation horizon exceeds observations")
        for i,y in enumerate(data):
            a=y[origin:origin+HORIZON]
            actual.extend(a)
            by_sku[i]["actual"].extend(a)
            for name,p in predict(y,i,origin).items():
                preds[name].extend(p)
                by_sku[i][name].extend(p)
                sku_residuals[i][name].extend(a-p)
    return {name:score(actual,p) for name,p in preds.items()},sku_residuals,[
        {name:score(s["actual"],s[name]) for name in preds} for s in by_sku]

def replenishment(forecast,sigma,lead,review,service,on_hand,on_order,backorders,pack):
    """Periodic review order-up-to policy; simplified independent normal errors."""
    if not (1<=lead<=14 and 1<=review<=14 and lead+review<=len(forecast)
            and .5<service<1 and sigma>=0 and pack>=1 and min(on_hand,on_order,backorders)>=0):
        raise ValueError("Invalid inventory policy inputs")
    z=NormalDist().inv_cdf(service)
    lead_demand=sum(forecast[:lead])
    safety=z*sigma*math.sqrt(lead+review)
    trigger=math.ceil(lead_demand+z*sigma*math.sqrt(lead))
    target=math.ceil(sum(forecast[:lead+review])+safety)
    position=on_hand+on_order-backorders
    order=max(0,math.ceil((target-position)/pack)*pack)
    return {"position":position,"reorder_point":trigger,"target":target,
            "order_qty":order,"safety_stock":math.ceil(safety),"lead_demand":round(lead_demand,1)}

def build():
    data=generate()
    # Selection: three historical 28-day folds. The last 28 days remain untouched.
    validation_origins=[DAYS-112,DAYS-84,DAYS-56]
    test_origin=DAYS-HORIZON
    val,errors,_=evaluate(data,validation_origins)
    champion=min(val,key=lambda m:val[m]["wape"])
    test,_,by_sku=evaluate(data,[test_origin])
    products=[]
    for i,(sku,en,de,level,pack) in enumerate(SKUS):
        forecast=predict(data[i],i,DAYS)[champion]
        forecast=[round(float(v),3) for v in forecast]
        residuals=errors[i][champion]
        sigma=round(float(np.std(residuals,ddof=1)),4)
        hand=int(level*(3+(i*5)%19))
        incoming=int(level*(i%3))
        backorders=level//2 if i%4==0 else 0
        lead=3+i%7
        policy=replenishment(forecast,sigma,lead,7,.95,hand,incoming,backorders,pack)
        products.append(dict(sku=sku,en=en,de=de,pack=pack,on_hand=hand,on_order=incoming,
          backorders=backorders,lead=lead,sigma=sigma,historical=data[i,-28:].tolist(),
          future=forecast,holdout=by_sku[i],policy=policy))
    return {"observations":int(data.size),"history_start":START.isoformat(),
       "history_end":(START+timedelta(days=DAYS-1)).isoformat(),
       "forecast_start":(START+timedelta(days=DAYS)).isoformat(),
       "forecast_end":(START+timedelta(days=DAYS+HORIZON-1)).isoformat(),
       "holdout_start":(START+timedelta(days=test_origin)).isoformat(),
       "champion":champion,"validation":val,"holdout":test,"products":products}

def write(output):
    output.mkdir(parents=True,exist_ok=True)
    data=build()
    # Round report metrics only after model selection, for portable reproducible exports.
    def rounded(x):
        if isinstance(x,float): return round(x,4)
        if isinstance(x,dict): return {k:rounded(v) for k,v in x.items()}
        if isinstance(x,list): return [rounded(v) for v in x]
        return x
    data=rounded(data)
    payload=json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    (output/"report.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (output/"index.html").write_text((ROOT/"report.template.html").read_text(encoding="utf-8").replace("__DATA__",payload),encoding="utf-8")
    with (output/"replenishment.csv").open("w",encoding="utf-8",newline="") as f:
        cols=["sku","product","lead","pack","on_hand","on_order","backorders","position","reorder_point","target","order_qty","safety_stock","lead_demand"]
        w=csv.DictWriter(f,fieldnames=cols,lineterminator="\n")
        w.writeheader()
        for p in data["products"]:
            w.writerow({**{k:p[k] for k in ["sku","lead","pack","on_hand","on_order","backorders"]},"product":p["en"],**p["policy"]})
    return data

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"demo")
    a=parser.parse_args()
    result=write(a.output)
    print(json.dumps({k:result[k] for k in ["observations","champion","validation","holdout"]},indent=2))
