"""
predict.py
----------
Chargement du modèle LSTM sauvegardé, génération des prédictions sur
le jeu de test, affichage des métriques et visualisation graphique.

Utilisation :
    python src/predict.py
"""

import os
import numpy as np
from tensorflow.keras.models import load_model

from data_loader import preparer_donnees
from utils import calculer_metriques, afficher_predictions

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TICKER = "BTC-USD"
PERIODE = "5y"
RATIO_TRAIN = 0.80
CHEMIN_MODELE = os.path.join(os.path.dirname(__file__), "..", "models", "lstm_btc.h5")


def main():
    # -----------------------------------------------------------------------
    # 1. Vérification de l'existence du modèle
    # -----------------------------------------------------------------------
    if not os.path.exists(CHEMIN_MODELE):
        raise FileNotFoundError(
            f"Modèle introuvable : '{CHEMIN_MODELE}'.\n"
            "Veuillez d'abord exécuter 'python src/train.py'."
        )

    # -----------------------------------------------------------------------
    # 2. Chargement des données (identique au pipeline d'entraînement)
    # -----------------------------------------------------------------------
    print("[INFO] Chargement et préparation des données...")
    X, y, scaler, df = preparer_donnees(ticker=TICKER, periode=PERIODE)

    # Découpage temporel cohérent avec l'entraînement
    coupe = int(len(X) * RATIO_TRAIN)
    X_test = X[coupe:]
    y_test = y[coupe:]

    # Récupération des dates correspondant au jeu de test
    # Les 60 premiers indices sont la fenêtre LSTM, d'où le décalage
    dates_test = df.index[coupe + 60:]  # alignement sur les séquences

    print(f"[INFO] Jeu de test : {len(X_test)} séquences")

    # -----------------------------------------------------------------------
    # 3. Chargement du modèle
    # -----------------------------------------------------------------------
    print(f"[INFO] Chargement du modèle depuis '{CHEMIN_MODELE}'...")
    modele = load_model(CHEMIN_MODELE)

    # -----------------------------------------------------------------------
    # 4. Prédictions
    # -----------------------------------------------------------------------
    print("[INFO] Génération des prédictions...")
    y_pred_normalise = modele.predict(X_test, verbose=0)

    # -----------------------------------------------------------------------
    # 5. Dénormalisation des résultats
    # -----------------------------------------------------------------------
    n_features = scaler.n_features_in_

    y_test_reconstruit = np.zeros((len(y_test), n_features))
    y_pred_reconstruit = np.zeros((len(y_pred_normalise), n_features))

    # Seule la colonne 'Close' (indice 0) nous intéresse pour la dénormalisation
    y_test_reconstruit[:, 0] = y_test
    y_pred_reconstruit[:, 0] = y_pred_normalise.flatten()

    y_test_usd = scaler.inverse_transform(y_test_reconstruit)[:, 0]
    y_pred_usd = scaler.inverse_transform(y_pred_reconstruit)[:, 0]

    # -----------------------------------------------------------------------
    # 6. Métriques
    # -----------------------------------------------------------------------
    metriques = calculer_metriques(y_test_usd, y_pred_usd)

    print("\n========================================")
    print("         RÉSULTATS SUR LE TEST          ")
    print("========================================")
    print(f"  MAE  : {metriques['mae']:.2f} USD")
    print(f"  RMSE : {metriques['rmse']:.2f} USD")
    print("========================================\n")

    # -----------------------------------------------------------------------
    # 7. Visualisation
    # -----------------------------------------------------------------------
    afficher_predictions(
        dates=dates_test,
        y_reel=y_test_usd,
        y_predit=y_pred_usd,
        mae=metriques["mae"],
        rmse=metriques["rmse"],
    )


if __name__ == "__main__":
    main()
