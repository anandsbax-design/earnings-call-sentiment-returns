# earnings-call-sentiment-returns
Tests whether S&amp;P 500 earnings-call sentiment relates to stock moves. 279 calls (2019-2024) scored with FinBERT and VADER, stored in SQLite, and matched to market-adjusted 1- and 5-day returns. Python, pandas, SQL, Hugging Face. Result: no statistically significant relationship (FinBERT Spearman 0.07-0.08, p = 0.20-0.27).
# Earnings Call Sentiment vs. Post-Call Stock Reaction

**Chart 1:** FinBERT sentiment vs. 5-day abnormal return (Spearman = 0.067, p = 0.27, n = 279)
![FinBERT sentiment vs 5-day abnormal return](chart1_scatter.png)

**Chart 2:** Average 1-day abnormal return by FinBERT sentiment quintile (95% CI)
![1-day abnormal return by sentiment quintile](chart2_quintiles.png)

**Chart 3:** Average size of the 1-day abnormal move by FinBERT sentiment quintile (95% CI)
![Size of 1-day abnormal return by sentiment quintile](chart3_abs.png)

## Question
Does the tone of an S&P 500 earnings call relate to the company's abnormal stock move right after the call?

## Key finding
Across 279 earnings calls (2019-2024), I found **no statistically significant relationship** between call sentiment and market-adjusted stock returns. For FinBERT, the Spearman correlation was 0.077 with the 1-day return (p = 0.20) and 0.067 with the 5-day return (p = 0.27). None of the 12 correlations I computed (two sentiment models, three return measures, Pearson and Spearman) reached p < 0.05. With this sample size, only correlations of roughly 0.12 or larger in size would be significant at the 5% level, so a small real effect cannot be ruled out.

## Data
- **Transcripts:** Hugging Face dataset `kurry/sp500_earnings_transcripts` (33,362 calls). I kept calls dated 2019-2024 with transcripts over 500 characters and no duplicate (ticker, date), leaving 12,597.
- **Timing filter:** kept only calls timestamped 6:00-9:30am or 4:00-8:00pm (7,993 calls; 4,604 were excluded, including intraday calls). Timestamps appear to be US Eastern (Apple's calls show 17:00).
- **Sample:** 300 calls drawn at random (seed 42), covering 218 tickers. Sample size was limited by free-tier compute.
- **Prices:** daily adjusted closes from Yahoo Finance (yfinance), plus SPY as the market benchmark. 16 of the 218 tickers returned no price data, so 279 of the 300 calls were usable (2 fell on non-trading days, 19 lacked prices).

## Method
1. Stored the calls and prices in a SQLite database (two tables); wrote JOIN, GROUP BY and window-function (LAG) queries against it.
2. Scored every sentence (5+ words) of each transcript with **FinBERT** (`ProsusAI/finbert`; sentence score = P(positive) - P(negative)) and averaged to one score per call. Also scored with **VADER** (default lexicon, compound score) as a baseline.
3. Assigned each call to "before open" or "after close" to find the last close before the market could react (t0). After-close calls use the call date's close; before-open calls use the previous trading day's close.
4. Computed log returns from t0 to 1 and 5 trading days later, minus SPY's return over the same dates (market-adjusted "abnormal" return; not beta-adjusted).
5. Tested with Pearson and Spearman correlations, and compared average returns across five sentiment groups (quintiles) with 95% confidence intervals.

## Results (n = 279)

| Sentiment model | Return measure | Pearson | Spearman | Spearman p-value |
|---|---|---|---|---|
| VADER | 1-day abnormal | 0.0527 | 0.0502 | 0.4032 |
| VADER | 5-day abnormal | 0.0512 | 0.0539 | 0.3695 |
| VADER | size of 1-day move | -0.0974 | -0.0806 | 0.1794 |
| FinBERT | 1-day abnormal | 0.0705 | 0.0774 | 0.1973 |
| FinBERT | 5-day abnormal | 0.0589 | 0.0668 | 0.2662 |
| FinBERT | size of 1-day move | -0.0786 | -0.0462 | 0.4423 |

Average returns by FinBERT sentiment quintile (Q1 most negative, Q5 most positive):

| Group | Calls | Avg 1-day | Avg 5-day | Avg size of 1-day move |
|---|---|---|---|---|
| Q1 | 56 | -0.16% | -0.11% | 4.99% |
| Q2 | 56 | -0.83% | -0.97% | 4.72% |
| Q3 | 55 | -2.23% | -1.33% | 5.41% |
| Q4 | 56 | +0.09% | -0.11% | 3.96% |
| Q5 | 56 | +0.82% | +0.74% | 3.84% |

**Reading the results:** No test is significant. Signed-return correlations are small and positive; correlations with the size of the move are small and negative. The quintile pattern is not monotonic (the lowest average return is in the middle group, Q3), so I treat it as noise rather than a finding. Q4-Q5 had smaller average moves than Q1-Q3, but the confidence intervals overlap and the correlation is not significant.

## Limitations
- Small sample (279 calls); low statistical power.
- 16 sampled tickers returned no price data (e.g., acquired, merged or renamed companies), so the analysis is missing companies that may differ systematically (survivorship bias of unknown direction).
- S&P 500 companies only. No control for earnings surprise, guidance, sector or company size.
- Abnormal return is market-adjusted only; the 5-day window includes other news.
- Six correlation tests (each with Pearson and Spearman) and five quintile groups were examined with no multiple-comparison correction.
- Results come from one random sample (seed 42).
- Only a monotonic relationship was tested, not whether extreme sentiment in either direction predicts larger moves.
- Call timestamps are taken from the dataset and assumed to be US Eastern.

## Possible extensions
Score a larger sample (1,000+ calls); add earnings surprise as a control; test extreme sentiment in either direction; compare prepared remarks vs. Q&A.

## How to run
1. Open the notebook in Google Colab and mount Google Drive.
2. Use a T4 GPU runtime for the FinBERT scoring cell (the other cells run on CPU).
3. Run the cells in order. Scores are cached in `sentiment_cache.csv` so scoring can resume after a disconnect.
4. Install dependencies with `pip install -r requirements.txt`. The transcripts download from Hugging Face automatically. Yahoo Finance data can change over time, so numbers may differ slightly on a re-run.

**Tools:** Python, pandas, NumPy, SciPy, SQLite, yfinance, Hugging Face Transformers (FinBERT), NLTK (VADER), seaborn/matplotlib.
