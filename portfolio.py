"""Synthetic-only demonstration: camera grade prediction and grouped assay valuation."""
from __future__ import annotations
import argparse
import base64
import csv
import html
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GRADES = ("Demo-A", "Demo-B", "Demo-C")
# All values and visual patterns are invented for demonstration, not an industrial grading scheme.
FEATURES = ("gold-like pixels", "metal-like pixels", "dark pixels", "green pixels", "mean brightness", "texture")
SEED = 1234

def board_crop(rng: np.random.Generator, richness: float, light: float) -> Image.Image:
    """Draw a fictional, unbranded PCB-like image; no actual PCB or refinery data."""
    img = Image.new("RGB", (96, 72), (44, 84, 64))
    d = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(12, 27))):
        x, y = int(rng.integers(3, 90)), int(rng.integers(3, 66))
        d.line((x,y,min(95,x+int(rng.integers(4,25))),y),fill=(100,132,83),width=1)
    for _ in range(int(np.clip(rng.normal(7+16*richness,4),2,35))):
        x,y=int(rng.integers(0,86)),int(rng.integers(0,62))
        w,h=int(rng.integers(3,11)),int(rng.integers(2,8))
        d.rectangle((x,y,x+w,y+h),fill=(199,157,71))
    for _ in range(int(np.clip(rng.normal(16-5*richness,4),3,28))):
        x,y=int(rng.integers(0,84)),int(rng.integers(0,60))
        w,h=int(rng.integers(4,14)),int(rng.integers(3,10))
        d.rectangle((x,y,x+w,y+h),fill=(24,29,32))
        for j in range(0,w,3):
            d.line((x+j,y-1,x+j,y),fill=(165,173,172))
    for _ in range(int(rng.integers(3,11))):
        x,y=int(rng.integers(0,92)),int(rng.integers(0,68))
        d.ellipse((x,y,x+3,y+3), fill=(175,180,174))
    im=np.asarray(img,dtype=float)
    im=im*light+rng.normal(0,6,im.shape)
    return Image.fromarray(np.uint8(np.clip(im,0,255)))

def features(img:Image.Image)->np.ndarray:
    a=np.asarray(img.convert("RGB"),dtype=float)/255
    r,g,b=a.transpose(2,0,1)
    brightness=a.mean(axis=2)
    return np.array([
        np.mean((r>g*1.13)&(g>b*1.32)&(r>.37)),
        np.mean((abs(r-g)<.09)&(abs(g-b)<.09)&(brightness>.43)),
        np.mean(brightness<.20),np.mean((g>r*1.15)&(g>b*1.08)),
        brightness.mean(),np.mean(abs(np.diff(brightness,axis=0)))
    ])

def weighted_average(values, mass):
    v=np.asarray(values,float); m=np.asarray(mass,float)
    if v.ndim!=1 or m.ndim!=1 or len(v)!=len(m) or not len(v):
        raise ValueError("A nonempty concentration and mass for each bag is required")
    if not np.all(np.isfinite(v)) or not np.all(np.isfinite(m)) or np.any(m<=0) or np.any(v<0):
        raise ValueError("Mass must be positive; concentration must be nonnegative; inputs finite")
    return float(np.dot(v,m)/m.sum())

def contained_value(mass_kg:float, ppm:float, price_per_gram:float)->float:
    """1 ppm by mass = 1 mg/kg; contained metal value is not settlement/revenue."""
    a=np.asarray([mass_kg,ppm,price_per_gram],float)
    if not np.all(np.isfinite(a)) or np.any(a<0):
        raise ValueError("Finite nonnegative inputs required")
    return float(mass_kg*ppm/1000*price_per_gram)

def simulate(seed=SEED, n_lots=90, bags_per_lot=5, photos_per_bag=3):
    rng=np.random.default_rng(seed)
    lot_rows=[]; bag_rows=[]; photos=[]
    for lot_idx in range(n_lots):
        # Randomized grade sequence; separate earlier and later lots, never random photo splits.
        grade=int(rng.integers(0,3))
        richness=float(np.clip(rng.normal([.76,.49,.25][grade],.12),.03,.98))
        lot_bias=float(rng.normal(0,15))
        lot_id=f"L{lot_idx+1:03d}"; light=float(rng.uniform(.69,1.30))
        actual=[]; weights=[]; lot_features=[]
        for bag_idx in range(bags_per_lot):
            bag_id=f"{lot_id}-B{bag_idx+1:02d}"
            mass=float(np.round(rng.uniform(260,450),1))
            bag_richness=float(np.clip(rng.normal(richness,.10),0,1))
            # Hidden synthetic concentration only used to simulate one aggregated refinery assay.
            true_ppm=max(1,35+240*bag_richness+lot_bias+rng.normal(0,12))
            captures=[]
            for photo_idx in range(photos_per_bag):
                crop=board_crop(rng,float(np.clip(rng.normal(bag_richness,.10),0,1)),light*rng.uniform(.91,1.09))
                f=features(crop); captures.append(f)
                photos.append(dict(lot_id=lot_id,bag_id=bag_id,grade=grade,features=f,image=crop))
            f=np.mean(captures,axis=0)
            bag_rows.append(dict(lot_id=lot_id,bag_id=bag_id,mass_kg=mass,grade=grade,features=f))
            actual.append(true_ppm);weights.append(mass);lot_features.append(f)
        # Exactly one assay per lot. Bag-level true concentrations are not exported or trained on.
        assay=max(0,weighted_average(actual,weights)+rng.normal(0,7))
        lot_rows.append(dict(lot_id=lot_id,grade=grade,total_kg=sum(weights),assay_ppm=assay,
                             features=np.average(lot_features,axis=0,weights=weights)))
    return lot_rows,bag_rows,photos

def fit_and_evaluate(seed=SEED):
    lots,bags,photos=simulate(seed)
    train,cal,test=lots[:54],lots[54:72],lots[72:]
    tr={r["lot_id"] for r in train}; ca={r["lot_id"] for r in cal}; te={r["lot_id"] for r in test}
    assert not tr&ca and not tr&te and not ca&te
    ptrain=[p for p in photos if p["lot_id"] in tr]; ptest=[p for p in photos if p["lot_id"] in te]
    X=lambda rows:np.asarray([r["features"] for r in rows])
    classifier=RandomForestClassifier(n_estimators=180,min_samples_leaf=5,random_state=seed,n_jobs=1)
    classifier.fit(X(ptrain),[p["grade"] for p in ptrain])
    y=np.array([p["grade"] for p in ptest]); pred=classifier.predict(X(ptest)); proba=classifier.predict_proba(X(ptest))
    btrain=[b for b in bags if b["lot_id"] in tr]; btest=[b for b in bags if b["lot_id"] in te]
    bag_classifier=RandomForestClassifier(n_estimators=180,min_samples_leaf=5,random_state=seed,n_jobs=1)
    bag_classifier.fit(X(btrain),[b["grade"] for b in btrain])
    by=np.array([b["grade"] for b in btest]); bp=bag_classifier.predict(X(btest)); bs=bag_classifier.predict_proba(X(btest))
    ba=bs.max(axis=1)>=.65
    # Fixed confidence threshold: uncalibrated model scores, not validated probabilities.
    accept=proba.max(axis=1)>=.65
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=5))
    ridge.fit(X(train),[r["assay_ppm"] for r in train])
    baseline_by_grade={g:float(np.median([r["assay_ppm"] for r in train if r["grade"]==g])) for g in range(3)}
    forecast=lambda rows:np.maximum(0,ridge.predict(X(rows)))
    # Split-conformal absolute-error radius, calibrated on entirely separate synthetic lots.
    cal_errors=np.sort(np.abs(forecast(cal)-np.array([r["assay_ppm"] for r in cal])))
    k=min(len(cal_errors),int(np.ceil((len(cal_errors)+1)*.90)))
    radius=float(cal_errors[k-1])
    actual=np.array([r["assay_ppm"] for r in test]); estimates=forecast(test)
    baseline=np.array([baseline_by_grade[r["grade"]] for r in test])
    metrics={
      "seed":seed,"train_lots":len(train),"calibration_lots":len(cal),"test_lots":len(test),
      "test_photos":len(ptest),"photo_accuracy":float(accuracy_score(y,pred)),
      "majority_class_accuracy":float(np.mean(y==np.bincount([p["grade"] for p in ptrain]).argmax())),
      "confusion_matrix":confusion_matrix(y,pred,labels=[0,1,2]).tolist(),
      "auto_coverage":float(np.mean(accept)),
      "test_bags":len(btest),"bag_accuracy":float(accuracy_score(by,bp)),
      "bag_majority_baseline":float(np.mean(by==np.bincount([b["grade"] for b in btrain]).argmax())),
      "bag_above_threshold_fraction":float(np.mean(ba)),
      "bag_above_threshold_accuracy":float(np.mean(by[ba]==bp[ba])) if ba.any() else None,
      "accepted_accuracy":float(np.mean(y[accept]==pred[accept])) if accept.any() else None,
      "grade_median_mae_ppm":float(mean_absolute_error(actual,baseline)),
      "image_model_mae_ppm":float(mean_absolute_error(actual,estimates)),
      "interval_radius_ppm":radius,"test_interval_coverage":float(np.mean(abs(actual-estimates)<=radius)),
      "note":"All outcomes are from fictional data, not industrial validation."
    }
    results=[]
    for r, pred_ppm, base in zip(test,estimates,baseline):
        results.append(dict(lot_id=r["lot_id"],grade=GRADES[r["grade"]],mass_kg=round(r["total_kg"],1),
            simulated_assay_ppm=round(r["assay_ppm"],2),estimate_ppm=round(float(pred_ppm),2),
            historical_grade_baseline_ppm=round(float(base),2),lower_ppm=round(max(0,float(pred_ppm)-radius),2),
            upper_ppm=round(float(pred_ppm)+radius,2)))
    # One held-out lot's bag features and previews, not refinery labels.
    chosen=test[0]["lot_id"]
    demo=[]
    for b in [b for b in bags if b["lot_id"]==chosen]:
        score=bag_classifier.predict_proba(np.array([b["features"]]))[0]
        p=next(p for p in ptest if p["bag_id"]==b["bag_id"])
        fp=io.BytesIO();p["image"].save(fp,format="PNG")
        demo.append(dict(bag_id=b["bag_id"],mass_kg=b["mass_kg"],grade=GRADES[int(bag_classifier.classes_[score.argmax()])],
                         confidence=float(score.max()),ppm_proxy=float(forecast([b])[0]),
                         image="data:image/png;base64,"+base64.b64encode(fp.getvalue()).decode()))
    return metrics,results,demo

def dashboard(metrics,results,demo,path):
    m=metrics
    cards=[]
    for d in demo:
        cards.append(f'''<tr><td><img src="{d['image']}" alt="Synthetic PCB crop"><span>{d['bag_id']}</span></td><td>{d['grade']}<br><small>{d['confidence']:.0%} score · {"review" if d['confidence']<.65 else "suggestion"}</small></td><td><input type="number" min="0.01" step=".1" class="mass" value="{d['mass_kg']}"></td><td>{d['ppm_proxy']:.1f}<br><small>unvalidated proxy</small></td></tr>''')
    row_html="".join(f"<tr><td>{r['lot_id']}</td><td>{r['grade']}</td><td>{r['simulated_assay_ppm']:.1f}</td><td>{r['estimate_ppm']:.1f}</td><td>{r['lower_ppm']:.1f}–{r['upper_ppm']:.1f}</td></tr>" for r in results)
    cm="".join("<tr><th>"+GRADES[i]+"</th>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for i,row in enumerate(m["confusion_matrix"]))
    # scatter from actual held-out outputs, no external JS
    maxv=max(max(r["simulated_assay_ppm"],r["estimate_ppm"]) for r in results)*1.08
    pts="".join(f'<circle cx="{45+320*r["simulated_assay_ppm"]/maxv:.1f}" cy="{228-195*r["estimate_ppm"]/maxv:.1f}" r="5" fill="#0d9488" opacity=".8"><title>{r["lot_id"]}</title></circle>' for r in results)
    svg=f'<svg viewBox="0 0 410 270" role="img" aria-label="Synthetic lot assays versus predicted ppm"><line x1="45" y1="228" x2="365" y2="228" stroke="#526577"/><line x1="45" y1="228" x2="45" y2="33" stroke="#526577"/><line x1="45" y1="228" x2="365" y2="33" stroke="#94a3b8" stroke-dasharray="6 5"/>{pts}<text x="200" y="253" text-anchor="middle">Simulated assay (ppm)</text><text x="15" y="131" transform="rotate(-90 15 131)" text-anchor="middle">Predicted (ppm)</text><text x="45" y="242">0</text><text x="365" y="242" text-anchor="end">{maxv:.0f}</text><text x="37" y="37" text-anchor="end">{maxv:.0f}</text></svg>'
    page=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>PCB DX | Synthetic demonstration</title><style>
    *{{box-sizing:border-box}}body{{margin:0;font:16px/1.5 system-ui,sans-serif;background:#f1f5f9;color:#172b3b}}header{{background:#102b39;color:white;padding:42px max(5%,calc((100% - 1050px)/2))}}h1{{font-size:clamp(25px,4vw,42px);margin:0}}header p{{max-width:750px;color:#d5e7eb}}main{{max-width:1050px;margin:auto;padding:24px 18px 70px}}.warn{{background:#fff6dc;border:1px solid #e8b85f;padding:15px;border-radius:10px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px}}.card,section{{background:white;padding:20px;border:1px solid #dbe5eb;border-radius:13px;box-shadow:0 2px 5px #102b3908}}section{{margin-top:18px}}.big{{display:block;font-size:29px;font-weight:750;color:#0c766e}}small{{color:#596b78}}table{{width:100%;border-collapse:collapse}}th,td{{text-align:left;padding:10px 7px;border-bottom:1px solid #e3ebef}}img{{width:96px;vertical-align:middle;border-radius:5px;margin-right:8px}}input{{width:100px;padding:8px;border:1px solid #78909c;border-radius:5px;font:inherit}}.scroll{{overflow-x:auto}}.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:20px}}h2{{font-size:21px;margin:0 0 12px}}.tag{{letter-spacing:2px;text-transform:uppercase;font-size:12px;font-weight:bold;color:#94d9cd}}svg{{max-width:100%;font-size:12px;fill:#465c6a}}footer{{margin-top:20px;color:#526577}}a{{color:#087f78}}
    </style></head><body><header><div class="tag">Industrial DX concept / 産業DX 概念実証</div><h1>From camera to grade to value</h1><p>画像による品位分類・重量に基づくロット評価。A transparent, human-in-the-loop e-waste portfolio demonstration.</p></header><main><div class="warn"><strong>Synthetic data only / 模擬データのみ。</strong> Fictional images, grade labels, assay results and price. No employer data, real camera validation, commercial quote or metal recovery estimate.</div>
    <h2 style="margin-top:22px">Held-out evaluation / 未学習ロット評価</h2><div class="grid"><div class="card"><small>Photo grade accuracy</small><span class="big">{m["photo_accuracy"]:.1%}</span>Majority baseline {m["majority_class_accuracy"]:.1%}</div><div class="card"><small>Multi-image bag accuracy</small><span class="big">{m["bag_accuracy"]:.1%}</span>{m["bag_above_threshold_fraction"]:.1%} above score threshold</div><div class="card"><small>Lot image-model MAE</small><span class="big">{m["image_model_mae_ppm"]:.2f} ppm</span>Grade median MAE {m["grade_median_mae_ppm"]:.2f} ppm</div><div class="card"><small>Test groups</small><span class="big">{m["test_lots"]}</span>{m["train_lots"]} training + {m["calibration_lots"]} calibration</div></div>
    <section><h2>1. Camera-assisted grading / 画像による選別支援</h2><p>Each bag has multiple fictional board crops. Extract visual descriptors → train a random forest → suggest a fictional grade or route uncertain predictions to a human. A separate model classifies aggregated bag photos; on held-out bags, {m["bag_above_threshold_accuracy"]:.1%} of suggestions above 0.65 were correct. All grades require operator review; the score is not a calibrated probability. This does not detect objects in conveyor video.</p><div class="scroll"><table><thead><tr><th>Example crop</th><th>Suggested grade</th><th>Bag mass (kg)</th><th>Gold ppm proxy</th></tr></thead><tbody>{''.join(cards)}</tbody></table></div></section>
    <section><h2>2. Interactive lot calculator / ロット価値試算</h2><p>Change bag mass or illustrative gold unit price. The mass-weighted ppm proxy is a modeling assumption; the only observable assay is at the lot level. It is not evidence of individual bag content.</p><label>Illustrative price (JPY/g) <input id="price" type="number" value="10000" min="0" step="100"></label><div class="grid" style="margin-top:15px"><div><small>Total mass</small><span class="big" id="weight">—</span></div><div><small>Estimated lot ppm</small><span class="big" id="ppm">—</span></div><div><small>Illustrative contained value</small><span class="big" id="value">—</span></div></div><p><small>grams = kg × ppm ÷ 1000. Contained value excludes payability, recovery, treatment/refining charges, logistics and tax. No commercial decision should use this demonstration.</small></p></section>
    <section><h2>3. Test on unseen whole lots / ロット単位の検証</h2><div class="two"><div>{svg}</div><div><p>Image-feature ridge regression is trained only using mass-weighted lot features paired with one simulated assay per lot. Baseline: historical grade median with the known simulated grade. Validation is by time-ordered lot, not random photos.</p><p>Calibration radius ±{m["interval_radius_ppm"]:.1f} ppm; empirical interval coverage {m["test_interval_coverage"]:.1%} on {m["test_lots"]} held-out synthetic lots. Not a guarantee for real data.</p><table><thead><tr><th>Actual ↓ / predicted →</th><th>A</th><th>B</th><th>C</th></tr></thead><tbody>{cm}</tbody></table></div></div><details><summary>View all synthetic test lots</summary><div class="scroll"><table><tr><th>Lot</th><th>Grade</th><th>Assay ppm</th><th>Pred. ppm</th><th>Interval</th></tr>{row_html}</table></div></details></section>
    <section><h2>4. Real-world pilot / 実証計画</h2><ol><li>Obtain employer permission and define actual grade rules, reference labels and camera calibration.</li><li>Save approved image IDs, operator grade, weight and lot ID. Aggregate bag features by weight; obtain one refinery assay per lot.</li><li>Compare expert estimates, historical grade median and image-assisted model on later, independent lots.</li><li>Review disagreements, out-of-domain frames, drift and cost. Human acceptance comes before any automation.</li></ol></section><footer>Original concept: Iddrisu Hamza. AI-assisted prototype; synthetic data only. Source and reproducibility steps in README.</footer></main><script>
    const p={json.dumps([d["ppm_proxy"] for d in demo])};
    const masses=[...document.querySelectorAll(".mass")],price=document.getElementById("price");
    function update(){{const w=masses.map(e=>Number(e.value)),q=Number(price.value);if(w.some((x,i)=>!Number.isFinite(x)||x<=0||masses[i].value==="")||q<0||!Number.isFinite(q)||price.value===""){{for(const id of ["weight","ppm","value"])document.getElementById(id).textContent="Invalid input";return;}}const total=w.reduce((a,b)=>a+b,0),mean=w.reduce((s,a,i)=>s+a*p[i],0)/total;
    document.getElementById("weight").textContent=total.toLocaleString(undefined,{{maximumFractionDigits:1}})+" kg";
    document.getElementById("ppm").textContent=mean.toFixed(1)+" ppm";
    document.getElementById("value").textContent="¥"+Math.round(total*mean*q/1000).toLocaleString();}}for(const el of [...masses,price])el.addEventListener("input",update);update();
    </script></body></html>"""
    path.write_text(page,encoding="utf-8")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("docs"))
    parser.add_argument("--seed",type=int,default=SEED)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    m,results,demo=fit_and_evaluate(args.seed)
    (args.out/"metrics.json").write_text(json.dumps(m,indent=2)+"\n")
    with (args.out/"heldout_lots.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=results[0].keys());writer.writeheader();writer.writerows(results)
    dashboard(m,results,demo,args.out/"index.html")
    print(json.dumps(m,indent=2))

if __name__=="__main__":
    main()
