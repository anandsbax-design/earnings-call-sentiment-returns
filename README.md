# earnings-call-sentiment-returns
Tests whether S&amp;P 500 earnings-call sentiment relates to stock moves. 279 calls (2019-2024) scored with FinBERT and VADER, stored in SQLite, and matched to market-adjusted 1- and 5-day returns. Python, pandas, SQL, Hugging Face. Result: no statistically significant relationship (FinBERT Spearman 0.07-0.08, p = 0.20-0.27).
