---
license: unknown
language:
- en
pretty_name: Hillstrom email experiment — Optimization Lab 2 teaching extract
size_categories:
- 10K<n<100K
tags:
- education
- policy-evaluation
---

# Hillstrom email experiment: Lab 2 teaching extract

This four-column extract accompanies the Optimization Lab 2 activity comparing a fixed purchase-history email
rule with a fixed campaign. Learners implement paired policy-value differences, interpret uncertainty and plan
new evidence. The course notebook supplies the instruction and analysis. This is a limited teaching extract,
not a mirror of the complete challenge release.

## Source and attribution

Kevin Hillstrom / MineThatData, *The MineThatData E-Mail Analytics And Data Mining Challenge*, March 20, 2008.
Original release: https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html
Original file URL and SHA-256 are recorded in `manifest.json`. We thank the publisher for making the experiment
available for public analysis. No endorsement or permission grant is implied by this attribution.

## Contents and transformations

`hillstrom_development.csv.gz` contains 15,933 of the original 64,000 customer records, in source order, and four
of the twelve source fields. The deterministic split was selected before development outcome summaries and is
specified in the manifest. No filtering on rewards, imputation or synthetic outcomes is applied.

| Field | Meaning |
|---|---|
| mens | Historical purchase of men's merchandise, 0 or 1 |
| womens | Historical purchase of women's merchandise, 0 or 1 |
| action | Assigned campaign, renamed from source `segment` |
| visit | Website visit in the following two weeks, 0 or 1 |

Purchase indicators describe merchandise history, not customer gender. Documented assignment probability is 1/3
for each of the two campaigns and no email. This is a design assumption from the source description, not an
observed propensity field. Only one assigned-action outcome is observed per customer.

Both history indicators define the supplied rule. Action and visit are necessary for evaluation. All designated
development rows are retained to preserve the comparison's information and reproducibility; this sample has
already been explored. It is not a fresh test set. Other attributes, spending, purchases, training rows and
reserved evaluation rows are omitted. No claim is made that this is the smallest statistically sufficient sample.

## Limits

The outcome is visits, not profit. The exercise concerns a historical retailer experiment, not general evidence
about current customers. Customer resampling is an approximation under incompletely documented assignment details.
The hypothetical five-extra-visits-per-1,000 decision target is a teaching assumption chosen after development
inspection. The extract supports analytical instruction; it does not validate a production rollout.

## Rights and use basis

No explicit open-data licence for the original release has been established. `license: unknown` describes that
status; it is not a licence grant. The course's proposed basis for including this extract is U.S. fair use for
this specific instructional activity, to the extent copyright protection applies. See `RIGHTS.md`. This assertion
does not grant blanket permission for downstream uses or claim ownership of source observations. Attribute the
source and assess the basis for your own intended use. This card does not report an institutional legal approval.
