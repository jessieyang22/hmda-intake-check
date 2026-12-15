# hmda-intake-check

Where mortgage applications fall out before closing, and how much of it a check at intake could see. Built on 2024 public HMDA data (CFPB/FFIEC).

## Why this exists

[Copperlane](https://www.copperlane.ai) (YC W26, San Francisco) builds Penny, an AI agent for mortgage origination. Per its [YC launch post](https://www.ycombinator.com/companies/copperlane), Penny reads borrower documents, checks eligibility, flags missing or conflicting information, follows up with borrowers, and hands loan officers complete files. The post puts the cost to originate one mortgage at $11,800 and says most of it comes from intake.

That raises a question you can answer with public data. How many applications die for file reasons (withdrawn, closed for incompleteness, or denied because the file was incomplete or unverifiable), how much does that vary by lender, and how much of the eventual underwriting outcome is visible from fields a loan officer has on day one?

## What I built

- `src/fetch.py` pulls three public inputs with no login. National 2024 action-taken totals from the [HMDA Data Browser API](https://ffiec.cfpb.gov/documentation/api/data-browser/). The 2024 filer lists for Colorado, Oregon, and Delaware. Then the nationwide [Modified LAR](https://ffiec.cfpb.gov/documentation/api/file-serving/) (row-level public HMDA) for a fixed random sample of 60 lenders drawn from the filers that had 300 to 5,000 records in one of those states (seed 2024, which skips the largest national lenders).
- `src/analyze.py` builds the fallout tables, the denial-reason breakdown, a per-lender spread (anonymized), and an out-of-sample intake pre-screen. Everything it reports lands in `results/`.
- `src/check_readme.py` fails if any headline number below differs from `results/summary.json`.

Scope of "application": closed-end, forward (not reverse), consumer-purpose mortgages with action taken 1 to 5 (originated, approved not accepted, denied, withdrawn, closed for incompleteness). Purchased loans and preapproval-only records are excluded.

## Results

### 1. About one in five US applications never reaches a decision

Nationally in 2024, <!-- national.fallout_pct -->19.7% of the <!-- national.applications_actions_1_to_5 -->10,781,992 HMDA applications were withdrawn or closed for incompleteness (basis: FFIEC nationwide aggregation, action taken 4 or 5 divided by actions 1 to 5). Withdrawn was <!-- national.withdrawn_pct -->14.3% and closed for incompleteness was <!-- national.closed_incomplete_pct -->5.4%. For comparison, <!-- national.denied_pct -->19.5% were denied.

### 2. In the lender panel, "closed for incompleteness" is mostly a lender-process outcome

The panel has <!-- panel.applications -->1,557,688 applications across <!-- panel.lenders_with_apps -->57 lenders. Among the <!-- lender_spread.lenders_ge_500_apps -->45 lenders with at least 500 applications:

- Fallout (withdrawn plus incomplete) runs from <!-- lender_spread.fallout_p10 -->12.1% at the 10th percentile lender to <!-- lender_spread.fallout_p90 -->37.8% at the 90th, median <!-- lender_spread.fallout_median -->23.9%.
- Closed for incompleteness alone runs from <!-- lender_spread.incomplete_p10 -->0.1% to <!-- lender_spread.incomplete_p90 -->18.9%, median <!-- lender_spread.incomplete_median -->2.0%.
- On purchase loans only (so loan-purpose mix can't explain it), the incompleteness median is <!-- lender_spread.purchase_incomplete_median -->0.6% and the 90th percentile is <!-- lender_spread.purchase_incomplete_p90 -->12.5%.
- Five lenders account for <!-- lender_spread.top5_lenders_share_of_incomplete_pct -->85.2% of all incomplete closures in the panel.

Some lenders also code the same event differently. One lender in the panel reports 34.7% withdrawn and 0.0% incomplete, another 3.3% withdrawn and 34.8% incomplete (see `results/lender_fallout_anonymized.csv`). So withdrawn plus incomplete is the fairer cross-lender number, and a lender's own "incomplete" rate mostly reflects how it runs and codes intake.

By purpose (`results/fallout_by_purpose.csv`), cash-out refinances have the highest fallout in the panel, <!-- by_purpose.cash_out_refi.withdrawn_pct -->29.9% withdrawn plus <!-- by_purpose.cash_out_refi.incomplete_pct -->19.9% incomplete, versus <!-- by_purpose.purchase.withdrawn_pct -->17.2% and <!-- by_purpose.purchase.incomplete_pct -->6.6% for purchases.

### 3. About one in six denials is about the file, not the borrower

Of <!-- denials.denials_with_reason -->283,558 panel denials with a reason code, <!-- denials.pct_citing_file_reason -->18.6% cite "credit application incomplete" or "unverifiable information", and <!-- denials.pct_file_reason_only -->15.8% cite only those (no credit, DTI, or collateral reason). Credit history is the most common reason at <!-- denials.pct_citing_credit_history -->43.6%, then DTI at <!-- denials.pct_citing_dti -->22.4%.

Adding those file-only denials to incomplete closures gives <!-- paperwork_loss.applications -->224,624 panel applications, <!-- paperwork_loss.pct_of_applications -->14.4% of the total, that ended for paperwork reasons. Withdrawals are not counted here because HMDA doesn't record why a borrower walked.

### 4. Fields known at intake rank denials well

On decided applications (originated, approved not accepted, or denied) with DTI, CLTV, income, and loan amount reported, a plain logistic regression on intake-time fields (DTI bucket, CLTV bucket, loan-to-income bucket, loan type, purpose, lien, occupancy, construction method, channel) was trained on 28 lenders and tested on <!-- prescreen.test_lenders -->27 different lenders (<!-- prescreen.test_apps -->406,624 applications).

- AUC <!-- prescreen.auc -->0.786 on the held-out lenders.
- The top-scored 10% of applications were denied <!-- prescreen.top_decile_denial_rate_pct -->51.2% of the time and held <!-- prescreen.top_decile_share_of_denials_pct -->44.5% of all denials. The bottom half was denied <!-- prescreen.bottom_half_denial_rate_pct -->4.2% of the time. The test-set base rate is <!-- prescreen.test_denial_rate_pct -->11.5%.
- The simplest single rule, DTI at or above 50%, flags <!-- prescreen.dti50_flag_share_of_apps_pct -->16.6% of applications and catches <!-- prescreen.dti50_flag_share_of_denials_pct -->46.7% of denials.
- Denial rate by reported DTI (`results/denial_by_dti.csv`) is flat at 12.6% to 16.2% from 20% to 49% DTI, then jumps to <!-- denial_by_dti.50%-60%.denial_pct -->35.9% at 50% to 60% and <!-- denial_by_dti.>60%.denial_pct -->95.2% above 60%.

## How it could plug into an intake agent

1. Before a file goes to underwriting, score it with the intake fields and route the top decile for a second look (or a different product) before a loan officer spends hours on it.
2. Track withdrawn plus incomplete per loan officer and per loan purpose each month, since the lender-level spread above says most of it is process.
3. Treat "unverifiable information" and "credit application incomplete" denials as intake misses that a document check should have caught earlier.

## How to run

```
pip install -r requirements.txt
python3 src/fetch.py        # about 500 MB of public HMDA files into data/raw (not committed)
python3 src/analyze.py      # writes results/
python3 -m pytest -q        # tests, including the README-vs-results check
python3 src/check_readme.py
```

## Limits

- The lender panel is a seeded random draw from lenders active in three states, with the largest lenders excluded. It is not a weighted national sample, so panel rates (for example <!-- panel.closed_incomplete_pct -->11.5% closed incomplete) differ from the national <!-- national.closed_incomplete_pct -->5.4%. The national numbers in section 1 use every reporter.
- HMDA has no application dates or reasons for withdrawal, and DTI is the ratio the lender relied on, which may be updated after intake. The pre-screen is a ranking test, not an underwriting model.
- Public HMDA bins or rounds some fields (DTI ranges, loan amounts to the nearest $10,000) for privacy.
- Lender names are kept out of the published results. The lender list is rebuilt locally by `fetch.py` from the public FFIEC filer list.

## Data and license

HMDA data is published by the CFPB and FFIEC as a U.S. government work and is free to reuse. Code is MIT licensed.
