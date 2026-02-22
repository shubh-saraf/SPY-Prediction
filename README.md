# SPY Prediction Model using Global Market Sentiment

This project implements a Multiple Linear Regression model to predict the next-day price changes of the SPY (S&P 500 ETF) based on intraday performance and lagged returns of major global indices.

## Overview
The strategy leverages timezone offsets to identify lead-lag relationships. It uses data from 10 global indices across the Americas, Europe, and Asia to gauge global market sentiment before the US market opens.

### Key Features:
- **Global Data Integration**: Includes historical data from Nikkei, HSI, CAC40, DAXI, DJI, and more.
- **Sentiment Alpha**: Uses Asian/European intraday performance as a predictor for the US open.
- **Statistical Framework**: Ordinary Least Squares (OLS) regression for return forecasting.

## Project Structure
- `Multiple linear regression model.py`: The main execution script containing the model logic, data cleaning, and evaluation.
- `data/`: Directory containing historical index data (not included in the repository).
- `data/indicepanel.csv`: Generated combined dataset for analysis.

## Performance
- **Train Set Adjusted $R^2$**: ~1.01%
- **Test Set Adjusted $R^2$**: ~1.36%

Small but consistent statistical edges are common in high-frequency/daily forecasting strategies.

## Requirements
- `pandas`
- `statsmodels`
- `numpy`
- `matplotlib`

## License
MIT
