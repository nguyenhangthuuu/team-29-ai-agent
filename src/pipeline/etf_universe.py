# src/pipeline/etf_universe.py
"""
Official 50 UCITS ETF Universe for QDC Fall 2026 (Belfius ReBel x QuantumBlack).
Mapped and verified against Official Belfius Slides 9 & 10 and OpenFIGI / Yahoo Finance:
  - 46 ETFs: Xetra (Deutsche Boerse, .DE) in EUR
  - 1 ETF : Euronext Brussels (.BR) in EUR — BEL 20
  - 2 ETFs: Euronext Milan (.MI) in EUR — COPPER LVG, PALLADIUM LVG
  - 1 ETF : NASDAQ 3X (IE00BLRPRL42) official execution exchange is Xetra (3QQQ),
            mapped to QQQ3.MI (same ISIN, EUR) on Yahoo Finance because 3QQQ.DE is
            not indexed by Yahoo Finance.
All 50 listings trade natively in EUR; no FX conversion is required (QDC FAQ Q2 & Q10).
"""
from dataclasses import dataclass
from typing import List


@dataclass
class ETFMeta:
    id: int
    theme: str
    ticker: str
    isin: str
    yf_symbol: str
    full_name: str
    currency: str
    leverage: float
    is_leveraged_or_short: bool
    exchange: str = "Xetra (Deutsche Börse)"
    distribution_policy: str = "ACC"  # "ACC" (Accumulating) or "DIST" (Distributing — Ex-Dividend alert)

    @property
    def is_amplified_leveraged(self) -> bool:
        """True strictly for 2x/3x leveraged long or -2x leveraged short ETFs (|leverage| >= 2.0)."""
        return abs(float(self.leverage)) >= 2.0

    @property
    def is_unleveraged_inverse(self) -> bool:
        """True strictly for -1x unleveraged inverse defensive hedge ETFs (e.g., S&P 500 SHORT)."""
        return float(self.leverage) < 0.0 and abs(float(self.leverage)) < 2.0


# Mapped and verified from the official QDC slides (Slides 9 & 10)
ETF_UNIVERSE: List[ETFMeta] = [
    # Global & Regional Equities
    ETFMeta(1, "Global equity (benchmark)", "WORLD", "IE00B4L5Y983", "EUNL.DE", "iShares Core MSCI World UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(2, "US equity", "S&P 500", "IE00B5BMR087", "SXR8.DE", "iShares Core S&P 500 UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(3, "European equity", "EUROPE 600", "LU0908500753", "LYP6.DE", "Amundi Core Stoxx Europe 600 UCITS ETF Acc", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(4, "European equity", "EURO STOXX 50", "IE00B53L3W79", "SXRT.DE", "iShares Core EURO STOXX 50 UCITS ETF EUR (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(5, "European equity", "IBEX 35", "FR0010655746", "AMES.DE", "Amundi IBEX 35 UCITS ETF Acc", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(6, "Home market", "BEL 20", "FR0000021842", "BEL.BR", "Amundi BEL 20 UCITS ETF Dist", "EUR", 1.0, False, "Euronext Brussels", "DIST"),

    # Factors & Thematic Tech
    ETFMeta(7, "Size & style factors", "WORLD SMALL CAP", "IE00BF4RFH31", "IUSN.DE", "iShares MSCI World Small Cap UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(8, "Size & style factors", "WORLD MIN VOL", "IE00B8FHGS14", "IQQ0.DE", "iShares Edge MSCI World Minimum Volatility UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(9, "Size & style factors", "DIVIDEND LEADERS", "NL0011683594", "VDIV.DE", "VanEck Morningstar Developed Markets Dividend Leaders UCITS ETF", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "DIST"),
    ETFMeta(10, "Income strategies", "NASDAQ INCOME", "IE000U9J8HX9", "JEQP.DE", "NASDAQ Equity Premium Income Active UCITS ETF USD (Dist)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "DIST"),
    ETFMeta(11, "Equity / Tech", "NASDAQ", "IE00B53SZB19", "SXRV.DE", "iShares NASDAQ 100 UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(12, "Equity / Tech", "SEMIS", "IE000I8KRLL9", "SEC0.DE", "iShares MSCI Global Semiconductors UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(13, "Equity / Tech", "CYBERSEC", "IE00BYPLS672", "USPY.DE", "L&G Cyber Security UCITS ETF USD Acc", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(14, "Equity / Tech", "BIOTECH", "IE00BQ70R696", "NBTK.DE", "Invesco NASDAQ Biotech UCITS ETF", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(15, "Equity / Tech", "ROBOTICS", "IE00BYZK4552", "2B76.DE", "iShares Automation & Robotics UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(16, "Frontier tech", "SPACE", "IE000YU9K6K2", "JEDI.DE", "VanEck Space Innovators UCITS ETF A USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(17, "Frontier tech", "QUANTUM", "IE0007Y8Y157", "QUTM.DE", "VanEck Quantum Computing UCITS ETF A USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(18, "Financials", "EURO BANKS", "LU1829219390", "LYBK.DE", "Amundi Euro Stoxx Banks UCITS ETF Acc", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(19, "Health care", "HEALTH CARE", "IE00BM67HK77", "XDWH.DE", "Xtrackers MSCI World Health Care UCITS ETF 1C", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),

    # Emerging Markets
    ETFMeta(20, "Emerging markets", "EMMKT", "IE00BKM4GZ66", "IS3N.DE", "iShares Core MSCI Emerging Markets IMI UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(21, "Emerging markets", "CHINA LC", "IE00B02KXK85", "IQQC.DE", "iShares China Large Cap UCITS ETF (Dist)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "DIST"),
    ETFMeta(22, "Emerging markets", "INDIA", "IE00BZCQB185", "QDV5.DE", "iShares MSCI India UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(23, "Emerging markets", "KOREA", "LU1900066975", "LKOR.DE", "Amundi MSCI Korea UCITS ETF Acc", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(24, "Emerging markets", "BRAZIL", "IE00B0M63516", "IQQB.DE", "iShares MSCI Brazil UCITS ETF USD (Dist)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "DIST"),
    ETFMeta(25, "Emerging markets", "CHINA A", "IE00BQT3WG13", "36BZ.DE", "iShares MSCI China A UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),

    # Energy, Metals & Commodities
    ETFMeta(26, "Energy & commodities", "WORLD ENERGY", "IE00BM67HM91", "XDW0.DE", "Xtrackers MSCI World Energy UCITS ETF 1C", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(27, "Energy & commodities", "OIL & GAS E&P", "IE00B6R51Z18", "IS0D.DE", "iShares Oil & Gas Exploration & Production UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(28, "Energy transition", "URANIUM", "IE000M7V94E1", "NUKL.DE", "VanEck Uranium and Nuclear Technologies UCITS ETF A", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(29, "Energy transition", "CLEAN ENERGY", "IE00BK5BCH80", "RENW.DE", "L&G Clean Energy UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(30, "Energy transition", "HYDROGEN", "FR0010930644", "AMEE.DE", "Amundi Global Hydrogen UCITS ETF EUR (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(31, "Industrial metals", "COPPER MINERS", "IE0003Z9E2Y3", "4COP.DE", "Global X Copper Miners UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(32, "Industrial metals", "RARE EARTHS", "IE0002PG6CA6", "VVMX.DE", "VanEck Rare Earth and Strategic Metals UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(33, "Precious metals", "GOLD", "IE00B4ND3602", "PPFB.DE", "iShares Physical Gold ETC", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(34, "Precious metals", "GOLD MINERS", "IE00BQQP9F84", "G2X.DE", "VanEck Gold Miners UCITS ETF", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(35, "Precious metals", "SILVER MINERS", "IE000UL6CLP7", "SLVR.DE", "Global X Silver Miners UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),

    # Bonds & Cash
    ETFMeta(36, "Fixed income / Bonds", "HIGHY BOND", "LU1109942653", "XHYG.DE", "Xtrackers II EUR High Yield Corporate Bond UCITS ETF 1D", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "DIST"),
    ETFMeta(37, "Fixed income / Bonds", "US TREASURY 20Y", "LU1407890620", "DJAD.DE", "Amundi US Treasury Bond Long Dated UCITS ETF (Dist)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "DIST"),
    ETFMeta(38, "Fixed income / Bonds", "GLOBAL AGG BOND", "IE00BG47KH54", "VAGF.DE", "Vanguard Global Aggregate Bond UCITS ETF EUR Hedged (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(39, "Fixed income / Bonds", "EUR GOVT BOND", "IE00B4WXJJ64", "EUNH.DE", "iShares Core EUR Govt Bond UCITS ETF EUR (Dist)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "DIST"),
    ETFMeta(40, "Money market (cash)", "OVERNIGHT CASH", "LU1190417599", "LYOR.DE", "Amundi Smart Overnight Return UCITS ETF EUR (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),

    # Defensive & Digital Assets
    ETFMeta(41, "Defensive sector", "DEFENSE", "IE000YYE6WK5", "DFEN.DE", "VanEck Defense UCITS ETF A", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(42, "Defensive sector", "STAPLES", "IE00BM67HN09", "XDWS.DE", "Xtrackers MSCI World Consumer Staples UCITS ETF 1C", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(43, "Digital assets", "BITCOIN", "XS2940466316", "IB1T.DE", "iShares Bitcoin ETP", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(44, "Digital assets", "CRYPTO EQUITY", "IE00BMDKNW35", "DAVV.DE", "VanEck Crypto and Blockchain Innovators UCITS ETF USD (Acc)", "EUR", 1.0, False, "Xetra (Deutsche Börse)", "ACC"),

    # Leveraged & Inverse ETFs
    ETFMeta(45, "Leveraged & inverse", "STOXX SHORT", "FR0010424143", "LSK8.DE", "Amundi EURO STOXX 50 Daily (-2x) Inverse UCITS ETF Acc", "EUR", -2.0, True, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(46, "Leveraged & inverse", "COPPER LVG", "IE00B8JVMZ80", "3HCL.MI", "WisdomTree Copper 3x Daily Leveraged", "EUR", 3.0, True, "Euronext Milan", "ACC"),
    ETFMeta(47, "Leveraged & inverse", "PALLADIUM LVG", "IE00B94QLN63", "2PAL.MI", "WisdomTree Palladium 2x Daily Leveraged", "EUR", 2.0, True, "Euronext Milan", "ACC"),
    # Official Xetra ticker for IE00BLRPRL42 is 3QQQ (not indexed on Yahoo Finance); QQQ3.MI is the exact same ISIN in EUR on Euronext Milan.
    ETFMeta(48, "Leveraged & inverse", "NASDAQ 3X", "IE00BLRPRL42", "QQQ3.MI", "WisdomTree NASDAQ 100 3x Daily Leveraged", "EUR", 3.0, True, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(49, "Leveraged & inverse", "S&P 500 SHORT", "LU0322251520", "DXS3.DE", "Xtrackers S&P 500 Inverse Daily Swap UCITS ETF 1C", "EUR", -1.0, True, "Xetra (Deutsche Börse)", "ACC"),
    ETFMeta(50, "Leveraged & inverse", "EURO STOXX 2X", "FR0010468983", "LYMZ.DE", "Amundi EURO STOXX 50 Daily (2x) Leveraged UCITS ETF Acc", "EUR", 2.0, True, "Xetra (Deutsche Börse)", "ACC"),
]
