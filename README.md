# PCB DX Lab | 画像選別・ロット価値推定

**A reproducible industrial digital-transformation portfolio prototype.**  
Original problem framing: Iddrisu Hamza · AI-assisted implementation.

> **Synthetic data only.** The grades, images, concentrations, masses and price assumptions are invented. No employer records, internal grading rules, actual customer data, proprietary photos or assay results are included. These experiments establish reproducibility, not real-world accuracy or deployment readiness.

## The business problem

Manual visual classification of printed circuit boards can vary between operators. A camera may help standardize the workflow, and the images accumulated as a bag fills may support a more consistent estimate of a shipment lot's metal content. But if the refinery reports one assay for a group of bags, the true metal concentration of an individual bag is not identifiable from that assay alone.

This prototype explores two related questions:

1. Can visual descriptors support a transparent grade suggestion with a human review step?
2. Can mass-weighted image descriptors and **one assay per lot** estimate a new lot's concentration more accurately than a historical grade-based baseline?

## Quick start

Open [the self-contained dashboard](docs/index.html) after downloading the repository; no server or network is needed. It displays actual generated evaluation results, sample synthetic board images, a calculator (change bag weights or illustrative gold price), a confusion matrix and a held-out lot comparison.

Reproduce the experiment with Python 3.11–3.13:

```sh
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python portfolio.py
python -m unittest -v
```

Outputs: [metrics.json](docs/metrics.json), [heldout_lots.csv](docs/heldout_lots.csv), and the dashboard. To rerun with a different fixed seed, use `python portfolio.py --seed 5678 --out another_run`.

## Method

```mermaid
flowchart LR
  A[Synthetic board crops] --> B[Color and texture descriptors]
  B --> C[Photo grade classifier]
  C --> D[Operator review]
  B --> E[Aggregate photos per bag]
  E --> F[Bag grade classifier]
  F --> D
  E --> G[Mass-weighted features by lot]
  H[One simulated refinery assay per lot] --> I[Fit ridge regression on training lots]
  G --> I
  I --> J[Concentration estimate + uncertainty]
  J --> K[Contained metal value scenario]
```

- 90 fictional lots with five bags and three independent image captures per bag. Lighting, noise and visual richness vary. Grades overlap deliberately. The color and concentration generation rules are artificial, and their relationship creates an easier problem than real scrap.
- Random forest classifiers trained separately on individual crops and averaged bag descriptors, using six simple interpretable image features. The labels are fictional lot-grade categories. No actual detection or segmentation of boards in a conveyor scene is demonstrated.
- A ridge regression model is fitted using the mass-weighted descriptors and a single synthetic gold assay per lot. No bag-level concentration is supplied to the model. Compare with a grade-median baseline that uses the true fictional label, rather than giving the model an artificially weak baseline.
- Partition: first 54 lots for training, next 18 for calibration, last 18 for testing. No photo or bag from a test lot enters training. The ordered simulation is **not** evidence of validation on real future shipments.
- The 90% split-conformal-style interval radius is the finite-sample order statistic of absolute calibration residuals. Coverage is measured on 18 test lots; real distribution shift invalidates any guarantee.
- The confidence threshold (0.65) was fixed as a demonstration policy; random forest scores are not calibrated probabilities. Every decision requires operator review.

## Fixed-seed results (1234)

| Synthetic test result | Metric |
|---|---:|
| Single-crop grade accuracy (270 photos) | 50.7% |
| Training-majority grade baseline | 27.8% |
| Multi-image bag grade accuracy (90 bags) | 61.1% |
| Bags above illustrative confidence threshold | 33.3% |
| Grade accuracy among those bags | 76.7% |
| Historical grade median lot-assay MAE | 29.93 ppm |
| Image-feature regression lot-assay MAE | 23.55 ppm |
| Calibration radius | 55.44 ppm |
| Held-out lot interval coverage | 16 / 18 (88.9%) |

The synthetic lot model reduced mean absolute error by about 21.3% against the grade median, but the interval is broad and classification remains imperfect. A score-thresholded result is not sufficiently reliable for unsupervised routing. This is a useful negative finding: combine several captures and retain operator oversight, then gather real authorized validation data. Do not use these numbers to promise industrial savings.

### Mass and value calculation

For mass in kg and mass concentration in ppm (mg/kg):

- Lot concentration = sum(bag kg × bag proxy ppm) / sum(bag kg).
- Contained metal mass (g) = lot kg × lot ppm / 1000.
- Illustrative contained metal value = grams × scenario price (JPY/g). It is **not** a payable sale value: payability/recovery, treatment and refining costs, logistics and other charges are excluded.

For example, the synthetic 350 kg and 420 kg bags at 180 and 220 ppm contain 155.4 g together; the combined assay is about 201.82 ppm. The same combined assay would arise if each were 201.82 ppm. One lot result cannot identify the two individual concentrations.

The dashboard's individual bag ppm values are **unvalidated model proxies**, not known grades or assays. The lot validation uses the actual aggregate regression; the interactive calculator displays the weighted proxy scenario.

## Real deployment: next steps, not completed work

1. Obtain workplace authorization; define grade labels and capture protocol. Standardize lighting, camera calibration, operator review, lot IDs and mass scales. Protect and access-control records.
2. Prototype on stationary, cropped images first; for conveyor operation, label full frames and train/evaluate a separate board detector with occlusion, motion blur, background variation and safety controls. Do not automate physical sorting until validated.
3. Establish current manual grading consistency, historical grade medians and expert pre-assay estimates. Capture multiple images throughout filling, align images to lot IDs, and hold complete later lots out.
4. Benchmark classification precision/recall per grade, deferral rate, lot MAE, bias, uncertainty coverage, labor time and decision cost. Re-train safely only with approved new labelled data; monitor drift.
5. Introduce human confirmation and audit logs. Pilot quote-support only after independent validation; keep settlement separate from contained metal value.

## 日本語概要

廃電子基板の選別支援とロット単位の価値推定を題材とした、模擬データによるDX概念実証です。画像の色・テクスチャ特徴量とランダムフォレストで仮想品位を推定し、低信頼度の場合は作業者の確認を促します。複数袋の画像特徴量を重量で加重平均し、ロットごとの模擬製錬分析値を用いて回帰モデルを学習します。学習と評価はロット単位で分離し、過去品位の中央値を基準モデルに設定しました。模擬データではロット推定の平均絶対誤差が29.93 ppmから23.55 ppmに減少しました。実際の品位判定・設備導入・経済効果は未検証です。実データには所属先の許可が必要であり、本リポジトリには社内データ・品位基準は含まれません。

構想・課題設定：Iddrisu Hamza。実装はAI支援を利用したポートフォリオ用プロトタイプです。

## Files

- `portfolio.py`: simulation, image feature extraction, training, evaluation, static dashboard generation.
- `test_portfolio.py`: unit and end-to-end tests, including unit conversion and lot-level assay schema.
- `requirements.txt`: pinned direct dependencies.
- `docs/`: generated dashboard, metrics and held-out lot estimates.

## Related research

Shirai et al., *Sensors* (2026), DOI [10.3390/s26041224](https://doi.org/10.3390/s26041224), illustrates real-world scrap-image/recycling assay research. This independent synthetic prototype does not reproduce their data or claim their industrial performance.
