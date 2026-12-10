import yfinance as yf
import pandas as pd
import numpy as np


class DataInput:
    """
    Class to initialise and store data retrieved from yfinance for neural network input.
    """

    def __init__(
        self,
        data: yf.Ticker,
        prediction_period: int,
        lookback_multiplier: int = 6,
        extra_features: pd.DataFrame | None = None,
    ):
        """
        Initializes the DataInput class with data from a yf.Ticker object.
        Args:
            data (yf.Ticker): The yf.Ticker object containing stock data.
            prediction_period (int): The number of days to predict.
            lookback_multiplier (int): Lookback period as a multiple of the prediction period.
            extra_features (pd.DataFrame | None): Date-indexed columns from other data, such as market_features,
                added to the inputs. Each trading day takes their last value on or before it.
        """
        # Gathers the necessary data from the yf.Ticker object
        self.data = data
        self.prediction_period = prediction_period
        self.lookback_period = get_lookback_period(prediction_period, lookback_multiplier)
        self.info = data.history(period='5y')
        self.extra_features = extra_features

        # basic data attributes
        self.open = self.info['Open']
        self.close = self.info['Close']
        self.high = self.info['High']
        self.low = self.info['Low']
        self.volume = self.info['Volume']

        # derived features
        self.daily_returns = self.info['Close'].pct_change()
        self.volume_change = self.info['Volume'].pct_change()

        # technical indicators
        self.sma_5 = self.info['Close'].rolling(window=5).mean()
        self.sma_10 = self.info['Close'].rolling(window=10).mean()
        self.ema_10 = self.info['Close'].ewm(span=10).mean()
        self.rolling_std_10 = self.info['Close'].rolling(window=10).std()

    def get_data(self) -> pd.DataFrame:
        """
        Returns a DataFrame containing the processed data for neural network input.
        Price-level features are divided by Close, so they mean the same at any share price.
        Close itself is kept for building the return targets, not as an input.
        """
        close = self.close
        # inf comes from pct_change on zero volume, and dropna alone would keep it
        data = pd.DataFrame({
            'Close': close,
            'Open/Close': self.open / close,
            'High/Close': self.high / close,
            'Low/Close': self.low / close,
            'Volume': self.volume,
            'Daily Returns': self.daily_returns,
            'Volume Change': self.volume_change,
            'SMA 5/Close': self.sma_5 / close,
            'SMA 10/Close': self.sma_10 / close,
            'EMA 10/Close': self.ema_10 / close,
            'Rolling Std 10/Close': self.rolling_std_10 / close,
        })
        if self.extra_features is not None:
            data = data.join(_align(self.extra_features, close.index))
        return data.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


def earnings_reaction_days(reports: pd.DatetimeIndex, dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """
    The trading day on which the market first trades on each earnings report: the report day itself if it
    came out before 4pm New York time, otherwise the next trading day. Reports after the last date are left out.
    Args:
        reports (pd.DatetimeIndex): Timezone-aware report times, as yfinance's get_earnings_dates index gives them.
        dates (pd.DatetimeIndex): The stock's timezone-aware trading days.
    """
    positions = _reaction_positions(reports, dates)
    return pd.DatetimeIndex(sorted(set(dates[positions[positions < len(dates)]])))


def _reaction_positions(reports: pd.DatetimeIndex, dates: pd.DatetimeIndex) -> np.ndarray:
    """Position in dates of each report's reaction day, one per report; len(dates) for reports past the end."""
    reports = reports.tz_convert(dates.tz)
    days = reports.normalize()
    return np.where(reports.hour >= 16, dates.searchsorted(days, "right"), dates.searchsorted(days, "left"))


def _align(series: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Each date takes the series' last value on or before it, so nothing is ever filled from the future."""
    return series.reindex(dates, method="ffill")


def market_features(close: pd.Series, market_close: pd.Series, beta_days: int = 60) -> pd.DataFrame:
    """
    The market's daily return, and the stock's return left after removing beta times it,
    with beta estimated over the last beta_days days. Short-term reversal is strongest in this residual.
    """
    stock, market = close.pct_change(), _align(market_close, close.index).pct_change()
    beta = stock.rolling(beta_days).cov(market) / market.rolling(beta_days).var()
    return pd.DataFrame({"Market Return": market, "Residual Return": stock - beta * market})


def volatility_features(vix: pd.Series, vix3m: pd.Series, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Log VIX for the level of market fear, and VIX/VIX3M, which goes above 1 in market stress."""
    vix, vix3m = _align(vix, dates), _align(vix3m, dates)
    return pd.DataFrame({"Log VIX": np.log(vix), "VIX/VIX3M": vix / vix3m})


def earnings_features(earnings: pd.DataFrame, dates: pd.DatetimeIndex, cap: int = 30) -> pd.DataFrame:
    """
    Trading days to the next earnings reaction day and since the last one, both capped at cap
    (dates further out are often not announced yet), and the last report's EPS surprise in %.
    Args:
        earnings (pd.DataFrame): yfinance's get_earnings_dates frame, including scheduled future reports.
        dates (pd.DatetimeIndex): The stock's timezone-aware trading days.
    """
    # Business days past the data, so a scheduled report after the last close still counts down
    calendar = dates.append(pd.bdate_range(dates[-1] + pd.Timedelta(days=1), periods=2 * cap, tz=dates.tz))
    reactions = calendar.get_indexer(earnings_reaction_days(earnings.index, calendar))
    position = np.arange(len(dates))
    next_reaction = reactions[np.minimum(np.searchsorted(reactions, position), len(reactions) - 1)]
    last_reaction = reactions[np.maximum(np.searchsorted(reactions, position, "right") - 1, 0)]
    days_to = np.where(next_reaction >= position, next_reaction - position, cap)
    days_since = np.where(last_reaction <= position, position - last_reaction, cap)
    # The surprise is only known from the reaction day on
    surprise = earnings["Surprise(%)"].dropna()
    surprise_positions = _reaction_positions(surprise.index, dates)
    surprise = pd.Series(surprise.to_numpy(), index=surprise_positions).sort_index()
    surprise = surprise[~surprise.index.duplicated(keep="last")].reindex(position, method="ffill")
    return pd.DataFrame({
        "Days To Earnings": np.minimum(days_to, cap),
        "Days Since Earnings": np.minimum(days_since, cap),
        "Earnings Surprise": surprise.to_numpy(),
    }, index=dates)


def rates_features(tnx: pd.Series, irx: pd.Series, hyg: pd.Series, ief: pd.Series, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """
    The 10-year yield's 20-day change, the 10-year minus 3-month slope (both in % points), and high-yield bonds'
    20-day return minus Treasuries', a tradable stand-in for the credit spread. Changes, not levels, so the
    scaler fitted on training years still covers later ones.
    """
    tnx, irx, hyg, ief = (_align(s, dates) for s in (tnx, irx, hyg, ief))
    return pd.DataFrame({
        "10Y Change 20d": tnx.diff(20),
        "Curve Slope": tnx - irx,
        "Credit 20d": hyg.pct_change(20) - ief.pct_change(20),
    })


def analyst_features(grades: pd.DataFrame, dates: pd.DatetimeIndex, days: int = 20) -> pd.DataFrame:
    """
    Upgrades minus downgrades over the last days trading days, and the share of price target changes that
    were raises minus the share that were lowers (0 with none). A share, because Yahoo's coverage roughly doubled
    in 2022, so raw counts would drift. Events count from the next trading day: their timestamps have no timezone.
    Args:
        grades (pd.DataFrame): yfinance's upgrades_downgrades frame.
        dates (pd.DatetimeIndex): The stock's timezone-aware trading days.
    """
    event_days = pd.DatetimeIndex(grades.index).normalize().tz_localize(dates.tz)
    positions = dates.searchsorted(event_days, "right")
    events = pd.DataFrame({
        "position": positions,
        "net_grade": grades["Action"].map({"up": 1, "down": -1}).fillna(0).to_numpy(),
        "raise": (grades["priceTargetAction"] == "Raises").to_numpy(),
        "lower": (grades["priceTargetAction"] == "Lowers").to_numpy(),
    })
    daily = events[events["position"] < len(dates)].groupby("position").sum().reindex(range(len(dates)), fill_value=0)
    window = daily.rolling(days, min_periods=1).sum()
    targets = window["raise"] + window["lower"]
    return pd.DataFrame({
        "Net Upgrades 20d": window["net_grade"].to_numpy(),
        "Net Target Revisions 20d": ((window["raise"] - window["lower"]) / targets.where(targets > 0)).fillna(0).to_numpy(),
    }, index=dates)


def get_lookback_period(prediction_period: int, multiplier: int = 6) -> int:
    """
    Calculates the lookback period based on the prediction period.
    Args:
        prediction_period (int): The number of days to predict.
    Returns:
        lookback_period (int): The lookback period, which is 6 times the prediction period.
    """
    return prediction_period * multiplier
