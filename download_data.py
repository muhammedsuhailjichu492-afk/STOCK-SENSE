import yfinance as yf

ticker = "AAPL"

df = yf.download(
    ticker,
    start="2018-01-01",
    end="2025-01-01"
)

df.to_csv("data/stock_data.csv")

print(df.head())

print("\nDataset Downloaded Successfully")