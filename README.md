# Transaction Foundation Model for Credit Default (AMEX)

Project 4 for AI in Financial Services.

The question I tried to answer: if you pretrain a small Transformer on raw customer statement histories, without using any labels, and then fine-tune it to predict default, does it beat a properly tuned gradient-boosted model?

On my data it did not. It came very close, but LightGBM stayed slightly ahead, and the gap was too small to call either way. I'm reporting it as a negative result, and the rest of this README explains how I got there.


## Why this project

Fintechs like Stripe, Nubank (nuFormer) and Revolut (PRAGMA) have moved away from building one model per task with hand-made features. Instead they pretrain one large sequence model on raw customer events and reuse it for fraud, credit risk, churn and so on. The idea is that the model learns what normal behaviour looks like once, and every downstream task benefits.

This project is a small version of that idea, applied to risk and credit assessment. I used the AMEX Default Prediction data from Kaggle, where each customer has up to 13 monthly statements with about 190 anonymised features (delinquency, spend, payment, balance and risk groups).


## The challenges that mattered most

Of the challenges listed in the brief, three shaped my design:

- **C1, imbalance and a cost-sensitive metric.** About 26% of customers default, and the AMEX metric weights non-defaulters 20 times more. I kept the split stratified, didn't resample, and reported both AUC and the AMEX metric (normalised Gini plus default capture in the top 4%).
- **C6, scale.** The full training file is about 16 GB with 5.5M rows. I streamed it in chunks, kept a stratified sample of 50,000 customers, stored everything as float32 and kept the sequences on the GPU during training.
- **C5, explainability.** Credit decisions need reasons. I used SHAP for LightGBM and integrated gradients for the Transformer, and compared what each model relies on.

C2 (drift) and C3 (delayed labels) are discussed in the responsible-AI section below. I couldn't test drift properly with the split I had (see Limitations).


## What I did

**1. Data prep and split** (`01_preparation.ipynb`, first part)

- Sampled 50,000 customers, keeping the 26% default rate.
- Split by customer, never by row: 35,000 train, 7,499 validation, 7,501 test. A row-level split would leak the same person into both train and test.
- I wanted a time-based split, but every customer's last statement falls in March 2018, so there was nothing later to hold out. I used a stratified customer split instead, and I list that as a limitation.
- Clipping limits, scaling, missing-value handling and category lists were all fitted on train customers only.
- Sequences are padded to 13 statements with a mask, so the most recent statement is always in the last slot.

**2. Baseline** (`01_preparation.ipynb`, second part)

- I turned each customer's history into one row: last, mean, min, max, std, last minus first, and last minus previous for every feature. That gives 1,262 features.
- Logistic regression as a floor.
- LightGBM tuned with Optuna, with early stopping on the validation set. It ran 8 trials before hitting my 45-minute budget, and the score had already flattened out by then.
- This is meant to be a strong, honest bar. GBMs are known to do very well on this dataset.

**3. Pretraining** (`Step_03_04_05.ipynb`, part 03)

- Each monthly statement is one token: numeric features, missing-value flags and embedded categoricals, projected to 128 dimensions, plus a learned position embedding.
- A 3-layer Transformer encoder with 4 heads, about 415k parameters.
- The task works like BERT: I hide 25% of the statements and the model has to reconstruct them, using MSE for numeric features, cross-entropy for categoricals and BCE for the missing flags.
- It was pretrained on train customers only. I did not use the unlabelled test set.
- It took about 2 minutes on a T4. The final reconstruction error was 0.277, compared with 1.007 for just predicting the average, so it clearly learned structure from the other months.

**4. Fine-tuning and ablations** (part 04)

I compared three variants, as the brief asked:
- the same Transformer trained from scratch,
- the pretrained encoder fine-tuned end to end,
- the pretrained encoder frozen, with only a linear layer on top (a linear probe).

I trained each one, plus LightGBM, at 1%, 10% and 100% of the training labels, with 3 seeds each. I also tried feeding the frozen Transformer embeddings into LightGBM as extra features, and a simple 50/50 blend of the two models.

**5. Evaluation** (part 05)

Everything is scored once on the 7,501 test customers, with 1,000 bootstrap resamples for confidence intervals.


## Results

| Model | AUC | AMEX metric | Difference from LightGBM (95% CI) |
|---|---|---|---|
| Blend of LightGBM and fine-tuned Transformer | 0.9591 | 0.7758 | +0.0008 (0.0000 to +0.0016) |
| LightGBM with Transformer embeddings added | 0.9588 | 0.7776 | +0.0006 (−0.0001 to +0.0012) |
| LightGBM, tuned | 0.9582 | 0.7716 | reference |
| Transformer, pretrained and fine-tuned | 0.9572 | 0.7669 | −0.0011 (−0.0027 to +0.0004) |
| Transformer, from scratch | 0.9572 | 0.7679 | −0.0011 (−0.0028 to +0.0004) |
| Pretrained encoder, frozen, linear probe | 0.9551 | 0.7548 | −0.0032 (−0.0051 to −0.0017) |
| Logistic regression | 0.9536 | 0.7586 | −0.0047 (−0.0071 to −0.0025) |

What I take from this:

- The pretrained Transformer did not beat LightGBM. The difference is about a tenth of a point of AUC, and its confidence interval crosses zero.
- With all the labels, pretraining didn't help the Transformer either: pretrained and from-scratch both landed at 0.9572.
- The frozen encoder with only a linear layer still reached 0.955 without seeing a single label during pretraining. That beats logistic regression on 1,262 hand-built features, so the representation is genuinely useful even though it isn't better.
- The only thing that edged past LightGBM was combining the two. The gain is tiny (+0.0008) and the interval just touches zero, so I'd call it suggestive, not proven.

### Label efficiency

![Label efficiency](results/label_efficiency.png)

| Labels used | LightGBM | Pretrained + fine-tuned | From scratch | Linear probe |
|---|---|---|---|---|
| 1% (350 customers) | 0.9417 | 0.9403 | 0.9373 | 0.9311 |
| 10% (3,500) | 0.9525 | 0.9515 | 0.9510 | 0.9490 |
| 100% (35,000) | 0.9580 | 0.9567 | 0.9564 | 0.9551 |

This is where pretraining is supposed to shine. It did help compared with training the Transformer from scratch, most clearly at 1% of the labels (0.940 vs 0.937), but LightGBM was still ahead at every budget.

### Embedding quality on a second task

I froze the encoder and tested it on a different question: from the earlier months, will the balance features go up next month? The pretrained encoder scored 0.624 AUC, a randomly initialised encoder 0.734, and a plain model on the last visible statement 0.751.

That surprised me. My best explanation is that training the model to fill in a typical month teaches it to smooth over month-to-month changes, which is exactly the signal this task needs. Either way, the pretrained embeddings didn't transfer to it.

### Where the models fail

| Segment | Customers | LightGBM AUC | Transformer AUC |
|---|---|---|---|
| 1–6 months of history | 501 | 0.904 | 0.903 |
| 7–12 months | 670 | 0.939 | 0.939 |
| Full 13 months | 6,330 | 0.963 | 0.962 |

Both models struggle most with short histories, and they mostly fail on the same customers: of 1,942 defaulters, LightGBM badly missed 5, the Transformer 6, and 4 of those were the same people.

The failure example I use in the demo is a customer who defaulted but looked perfectly healthy for 13 months. They paid in full every month (P_2 around 1.0) and carried almost no balance. Both models gave them less than a 0.3% chance of default. Whatever caused the default isn't visible in the statement data.


## Responsible AI

![Explainability](results/explainability.png)

**Explainability.** Both models lean on delinquency features most (about 42% of LightGBM's SHAP attribution, 48% of the Transformer's), and P_2 is the single strongest feature for both. Their top-20 features overlap 10 out of 20. The Transformer puts about half its attribution on the most recent month. For real reason codes on an adverse-action notice, LightGBM is the safer choice: TreeSHAP is exact and easy to audit, while integrated gradients for a Transformer are approximate and harder to defend to a regulator.

**Robustness.** I perturbed the test customers in three ways. When I add small noise (0.1 standard deviations), the Transformer's scores move 0.003 on average, compared with 0.069 for LightGBM, so it's much more stable. Dropping a random older statement barely affects either model. Dropping the most recent statement costs both about 0.006 AUC, which shows how much they depend on the latest month.

**Fairness.** The features are anonymised, so I can't test protected groups directly. That doesn't make the model fair: spend and balance levels can act as proxies for income, age or location. A real deployment would need access to protected attributes for testing, and approval rates checked by segment.

**How could it fail, who would notice, and what happens then?** The biggest risk is quiet drift. I simulated a drop in customers' payment ratios. The input monitor flagged it strongly (PSI 2.44 on P_2), but the score distribution barely moved (PSI 0.019) and AUC didn't change at all. The average score still rose, though, so predicted default rates would drift without anyone noticing if only the scores were watched. Because defaults only show up after a long performance window (C3), nobody would see the accuracy problem for months.

My answer is to monitor the input features as well as the scores, with PSI above 0.25 triggering a review and retraining. The risk team would own that alert, and the model would stay advisory with a human reviewing declines.


## Model card (short version)

- **Intended use:** ranking credit-card customers by default risk, as support for a human analyst. Not for automated decisions, and not validated for production.
- **Data:** 50,000 customers from the AMEX Default Prediction training set, up to 13 monthly statements each, 177 numeric and 11 categorical anonymised features.
- **Metrics:** test AUC 0.957 for the Transformer and 0.958 for LightGBM; AMEX metric 0.767 and 0.772.
- **Limitations:** the split isn't out-of-time, the study uses a 50k sample, the features are anonymised, and the Transformer is harder to explain.
- **Ethics:** credit decisions affect people's lives. Use this as one input among several, give reasons from the explainable model, and monitor for drift and uneven outcomes.

The full model card is generated by the notebook at `outputs/05_eval/model_card.md`.


## Files

```
01_preparation.ipynb   data download, customer-level split, preprocessing, GBM and logistic regression baseline
Step_03_04_05.ipynb    pretraining, fine-tuning and ablations, full evaluation
results/               charts and the headline results table
requirements.txt       packages
```


## How to run it

1. Join the AMEX Default Prediction competition on Kaggle and accept the rules. Create an API token and add it in Colab as a secret called `KAGGLE_API_TOKEN`.
2. Open `01_preparation.ipynb` in Google Colab and run everything. A CPU runtime is fine; it takes about an hour, mostly LightGBM tuning. All outputs are saved to `MyDrive/amex_project/` on Google Drive.
3. Open `Step_03_04_05.ipynb`, switch the runtime to a T4 GPU, and run everything. It takes about 15–20 minutes.
4. Results appear in `MyDrive/amex_project/outputs/05_eval/`.

Seeds are fixed at 42 throughout (Python, NumPy, PyTorch, LightGBM and Optuna), and I used seeds 0, 1 and 2 to measure variance between runs.


## Limitations

- Every customer's last statement falls in March 2018, so I couldn't do a forward-in-time split, and drift is only tested through simulation.
- I used 50,000 of the 458,913 customers to fit within Colab's limits. Results on the full data could differ.
- Optuna only got through 8 trials in the time budget.
- The Transformer is small (about 415k parameters) and pretrained on 35,000 customers. Industry foundation models are pretrained on millions of customers, which is probably where the real benefit comes from.


## Use of AI tools

I used Claude (Anthropic) to help write and debug the code. I ran every notebook myself in Colab, checked the outputs, and made the decisions about the design and how to interpret the results. <!-- edit this to describe your own use accurately -->
