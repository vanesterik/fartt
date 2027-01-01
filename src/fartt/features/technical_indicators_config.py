from pydantic import BaseModel


class MACDConfig(BaseModel):
    """
    Moving Average Convergence Divergence configuration

    Attributes
    ----------
    - fast_period (int): Time period for the fast moving average
    - slow_period (int): Time period for the slow moving average
    - signal_period (int): Time period for the signal line

    """

    fast_period: int = 12
    slow_period: int = 26
    signal_period: int = 9


class RSIConfig(BaseModel):
    """
    Relative Strength Index configuration

    Attributes
    ----------
    - period (int): Time period for the RSI
    - overbought (int): Overbought level for the RSI
    - oversold (int): Oversold level for the RSI

    """

    period: int = 14
    overbought: int = 70
    oversold: int = 30


class TechnicalIndicatorsConfig(BaseModel):
    """
    Configuration for technical indicators

    Attributes
    ----------
    - macd (MACDConfig): Moving Average Convergence Divergence configuration
    - rsi (RSIConfig): Relative Strength Index configuration

    """

    macd: MACDConfig = MACDConfig()
    rsi: RSIConfig = RSIConfig()
