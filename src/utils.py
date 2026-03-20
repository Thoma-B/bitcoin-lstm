"""
utils.py
--------
Fonctions utilitaires partagées : calcul des métriques d'évaluation
et visualisation des prédictions.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def calculer_metriques(y_reel: np.ndarray, y_predit: np.ndarray) -> dict:
    """
    Calcule les métriques d'évaluation pour un problème de régression.

    Métriques calculées :
        - MAE  (Mean Absolute Error) : erreur absolue moyenne en USD.
          Facile à interpréter : c'est l'écart moyen entre prédiction et réalité.
        - RMSE (Root Mean Squared Error) : racine de l'erreur quadratique moyenne.
          Pénalise davantage les grandes erreurs que le MAE.

    Args:
        y_reel   : Valeurs réelles (en USD).
        y_predit : Valeurs prédites par le modèle (en USD).

    Returns:
        Dictionnaire {'mae': float, 'rmse': float}.
    """
    erreurs = y_reel - y_predit

    mae = np.mean(np.abs(erreurs))
    rmse = np.sqrt(np.mean(erreurs ** 2))

    return {"mae": mae, "rmse": rmse}


def afficher_predictions(
    dates: "pd.DatetimeIndex",
    y_reel: np.ndarray,
    y_predit: np.ndarray,
    mae: float,
    rmse: float,
) -> None:
    """
    Trace un graphique comparant les prix réels aux prédictions du modèle.

    Le graphique affiche :
        - La courbe des prix réels (bleu)
        - La courbe des prix prédits (orange en pointillés)
        - Les métriques MAE et RMSE dans le titre

    Args:
        dates    : Index temporel (DatetimeIndex) correspondant aux données.
        y_reel   : Prix réels en USD.
        y_predit : Prix prédits en USD.
        mae      : MAE calculé (en USD), pour affichage dans le titre.
        rmse     : RMSE calculé (en USD), pour affichage dans le titre.
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    # --- Courbes ---
    ax.plot(dates, y_reel, label="Prix réel (USD)", color="#1f77b4", linewidth=1.5)
    ax.plot(
        dates,
        y_predit,
        label="Prix prédit (LSTM)",
        color="#ff7f0e",
        linewidth=1.5,
        linestyle="--",
    )

    # --- Zone d'écart entre réel et prédit ---
    ax.fill_between(dates, y_reel, y_predit, alpha=0.1, color="gray")

    # --- Mise en forme ---
    ax.set_title(
        f"Prédiction du prix du Bitcoin (BTC-USD)\nMAE = {mae:.2f} $ | RMSE = {rmse:.2f} $",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Prix (USD)", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)

    # Formatage de l'axe des dates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    fig.autofmt_xdate()

    plt.tight_layout()
    plt.show()
