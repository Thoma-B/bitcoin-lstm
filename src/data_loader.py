"""
data_loader.py
--------------
Module responsable du téléchargement et de la préparation des données
historiques du Bitcoin pour l'entraînement du modèle LSTM.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler


# Longueur de la fenêtre temporelle utilisée pour construire les séquences LSTM
SEQUENCE_LENGTH = 60


def telecharger_donnees(ticker: str = "BTC-USD", periode: str = "5y") -> pd.DataFrame:
    """
    Télécharge les données historiques depuis Yahoo Finance.

    Args:
        ticker  : Symbole boursier (par défaut 'BTC-USD').
        periode : Période historique à récupérer (par défaut '5y' = 5 ans).

    Returns:
        DataFrame contenant les colonnes OHLCV brutes.
    """
    print(f"[INFO] Téléchargement des données pour {ticker} sur {periode}...")
    df = yf.download(ticker, period=periode, auto_adjust=True)

    if df.empty:
        raise ValueError(f"Aucune donnée reçue pour le ticker '{ticker}'. Vérifiez la connexion réseau.")

    # Aplatir les colonnes multi-niveaux produites par yfinance
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    print(f"[INFO] {len(df)} lignes téléchargées (de {df.index[0].date()} à {df.index[-1].date()}).")
    return df


def calculer_rsi(serie: pd.Series, periode: int = 14) -> pd.Series:
    """
    Calcule le Relative Strength Index (RSI) sur une fenêtre glissante.

    Le RSI mesure la vitesse et l'amplitude des variations de prix.
    Une valeur > 70 signale une zone de surachat, < 30 une zone de survente.

    Args:
        serie   : Série de prix de clôture.
        periode : Nombre de périodes pour le calcul (par défaut 14).

    Returns:
        Série RSI normalisée entre 0 et 100.
    """
    delta = serie.diff()

    # Gains et pertes séparés
    gains = delta.clip(lower=0)
    pertes = -delta.clip(upper=0)

    # Moyenne mobile exponentielle des gains et pertes
    moyenne_gains = gains.ewm(com=periode - 1, min_periods=periode).mean()
    moyenne_pertes = pertes.ewm(com=periode - 1, min_periods=periode).mean()

    rs = moyenne_gains / moyenne_pertes
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculer_macd(serie: pd.Series, rapide: int = 12, lent: int = 26, signal: int = 9) -> tuple:
    """
    Calcule le MACD (Moving Average Convergence Divergence) et sa ligne de signal.

    Le MACD est la différence entre deux EMA (Exponential Moving Average).
    La ligne de signal est une EMA du MACD lui-même.

    Args:
        serie  : Série de prix de clôture.
        rapide : Période de l'EMA rapide (par défaut 12).
        lent   : Période de l'EMA lente (par défaut 26).
        signal : Période de la ligne de signal (par défaut 9).

    Returns:
        Tuple (macd, ligne_signal).
    """
    ema_rapide = serie.ewm(span=rapide, adjust=False).mean()
    ema_lente = serie.ewm(span=lent, adjust=False).mean()

    macd = ema_rapide - ema_lente
    ligne_signal = macd.ewm(span=signal, adjust=False).mean()
    return macd, ligne_signal


def calculer_bandes_bollinger(serie: pd.Series, periode: int = 20, nb_ecarts: float = 2.0) -> tuple:
    """
    Calcule les Bandes de Bollinger.

    Les bandes encadrent le prix avec ± nb_ecarts écarts-types autour
    d'une moyenne mobile. Elles mesurent la volatilité du marché.

    Args:
        serie     : Série de prix de clôture.
        periode   : Fenêtre de la moyenne mobile (par défaut 20).
        nb_ecarts : Nombre d'écarts-types (par défaut 2).

    Returns:
        Tuple (bande_haute, bande_basse, moyenne_mobile).
    """
    moyenne = serie.rolling(window=periode).mean()
    ecart_type = serie.rolling(window=periode).std()

    bande_haute = moyenne + nb_ecarts * ecart_type
    bande_basse = moyenne - nb_ecarts * ecart_type
    return bande_haute, bande_basse, moyenne


def construire_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule et ajoute les indicateurs techniques au DataFrame.

    Indicateurs ajoutés :
        - SMA20  : Moyenne mobile simple sur 20 jours
        - SMA50  : Moyenne mobile simple sur 50 jours
        - RSI    : Relative Strength Index (14 jours)
        - MACD   : Moving Average Convergence Divergence
        - Signal : Ligne de signal du MACD
        - BB_H   : Bande de Bollinger haute
        - BB_B   : Bande de Bollinger basse

    Args:
        df : DataFrame avec au moins la colonne 'Close'.

    Returns:
        DataFrame enrichi des indicateurs techniques.
    """
    close = df["Close"]

    # Moyennes mobiles simples
    df["SMA20"] = close.rolling(window=20).mean()
    df["SMA50"] = close.rolling(window=50).mean()

    # RSI
    df["RSI"] = calculer_rsi(close)

    # MACD et ligne de signal
    df["MACD"], df["Signal"] = calculer_macd(close)

    # Bandes de Bollinger
    df["BB_H"], df["BB_B"], _ = calculer_bandes_bollinger(close)

    # Suppression des lignes avec des valeurs manquantes (liées aux périodes de warm-up)
    df.dropna(inplace=True)

    return df


def preparer_donnees(ticker: str = "BTC-USD", periode: str = "5y"):
    """
    Pipeline complet de préparation des données :
    téléchargement → calcul des features → normalisation → création des séquences.

    Args:
        ticker  : Symbole boursier.
        periode : Période historique.

    Returns:
        Tuple (X, y, scaler, df_clean) où :
            X      : Tableau 3D (samples, timesteps, features) pour le LSTM.
            y      : Tableau 1D des prix de clôture cibles (non normalisés).
            scaler : Instance de MinMaxScaler ajustée sur les données.
            df_clean : DataFrame complet avec les features calculées.
    """
    # 1. Téléchargement
    df = telecharger_donnees(ticker, periode)

    # 2. Calcul des indicateurs techniques
    df = construire_features(df)

    # 3. Sélection des colonnes utilisées comme entrées du modèle
    colonnes_features = ["Close", "Volume", "SMA20", "SMA50", "RSI", "MACD", "Signal", "BB_H", "BB_B"]
    donnees = df[colonnes_features].values  # tableau NumPy (n_jours, n_features)

    # 4. Normalisation entre 0 et 1 (requis par les réseaux LSTM)
    scaler = MinMaxScaler(feature_range=(0, 1))
    donnees_normalisees = scaler.fit_transform(donnees)

    # 5. Construction des séquences glissantes
    X, y = [], []
    for i in range(SEQUENCE_LENGTH, len(donnees_normalisees)):
        # Fenêtre d'entrée : 60 jours consécutifs de toutes les features
        X.append(donnees_normalisees[i - SEQUENCE_LENGTH:i])
        # Cible : prix de clôture du jour suivant (indice 0 = colonne 'Close')
        y.append(donnees_normalisees[i, 0])

    X = np.array(X)  # (n_samples, 60, n_features)
    y = np.array(y)  # (n_samples,)

    print(f"[INFO] Données préparées — X: {X.shape}, y: {y.shape}")
    return X, y, scaler, df
