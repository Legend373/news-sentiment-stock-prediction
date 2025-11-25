import os
import pandas as pd
from textblob import TextBlob
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import seaborn as sns


class NewsStockCorrelation:
    """
    Computes correlation between news sentiment and stock movement.
    Includes:
    - Date normalization
    - Sentiment scoring
    - Daily sentiment aggregation
    - Daily stock returns
    - Pearson correlation between sentiment & stock returns
    - Correlation heatmap visualization
    """

    def __init__(self, data_dir: str, news_data_path: str):
        self.data_dir = data_dir
        self.news_data_path = news_data_path

    # ---------------------------------------------
    # 1. Load Data
    # ---------------------------------------------
    def load_stock_files(self):
        """Reads exactly six stock CSV files from data directory (ignores news.csv)."""
        stock_files = [
            f for f in os.listdir(self.data_dir)
            if f.endswith(".csv") and f != os.path.basename(self.news_data_path)
        ]

        if len(stock_files) != 6:
            raise ValueError(
                f"Expected 6 stock CSV files, but found {len(stock_files)} in {self.data_dir}"
            )

        return stock_files

    def load_stock_data(self, filepath):
        stock_df = pd.read_csv(filepath)
        stock_df.columns = stock_df.columns.str.strip().str.lower()
        return stock_df

    def load_news_data(self):
        news_df = pd.read_csv(self.news_data_path)
        news_df.columns = news_df.columns.str.strip().str.lower()
        return news_df

    # ---------------------------------------------
    # 2. Sentiment Analysis + Normalize Dates
    # ---------------------------------------------
    @staticmethod
    def analyze_sentiment(text):
        return TextBlob(str(text)).sentiment.polarity

    def compute_news_sentiment(self, news_df):
        news_df["date"] = pd.to_datetime(news_df["date"], errors="coerce").dt.date
        news_df = news_df.dropna(subset=["date"])
        news_df["sentiment"] = news_df["headline"].apply(self.analyze_sentiment)
        daily_sentiment = news_df.groupby("date")["sentiment"].mean().reset_index()
        return daily_sentiment

    # ---------------------------------------------
    # 3. Stock Returns
    # ---------------------------------------------
    @staticmethod
    def compute_daily_returns(stock_df):
        stock_df["date"] = pd.to_datetime(stock_df["date"], errors="coerce").dt.date
        stock_df = stock_df.dropna(subset=["date"])
        stock_df = stock_df.sort_values("date")
        stock_df["daily_return"] = stock_df["close"].pct_change()
        return stock_df

    # ---------------------------------------------
    # 4. Merge + Pearson Correlation
    # ---------------------------------------------
    def calculate_correlation(self, stock_df, daily_sent_df):
        merged = pd.merge(daily_sent_df, stock_df, on="date", how="inner")
        merged = merged[["date", "sentiment", "daily_return"]].dropna()
        if len(merged) > 1:
            corr, _ = pearsonr(merged["sentiment"], merged["daily_return"])
        else:
            corr = None
        return corr, merged

    # ---------------------------------------------
    # 5. Pipeline + Heatmap
    # ---------------------------------------------
    def run(self):
        print("\n🔍 Running sentiment vs. stock correlation...\n")
        news_df = self.load_news_data()
        daily_sent_df = self.compute_news_sentiment(news_df)
        stock_files = self.load_stock_files()
        results = {}

        corr_dict = {}

        for file in stock_files:
            stock_path = os.path.join(self.data_dir, file)
            stock_df = self.load_stock_data(stock_path)
            stock_df = self.compute_daily_returns(stock_df)
            corr, merged_df = self.calculate_correlation(stock_df, daily_sent_df)
            results[file] = {"correlation": corr, "merged_data": merged_df}
            print(results[file])
            corr_dict[file.replace(".csv", "")] = corr
            print(f"[✓] {file}: Pearson Correlation = {corr}")

        # ---------------------------
        # Correlation Heatmap
        # ---------------------------
        plt.figure(figsize=(8, 6))
        corr_df = pd.DataFrame.from_dict(corr_dict, orient="index", columns=["correlation"])
        sns.heatmap(corr_df, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
        plt.title("Sentiment vs. Stock Return Correlation Heatmap")
        plt.show()

        return results
