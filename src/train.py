"""
train.py
--------
Pipeline complet d'entraînement du modèle LSTM pour la prédiction
du prix du Bitcoin.

Utilisation :
    python src/train.py
"""

import os
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from data_loader import preparer_donnees
from model import construire_modele
from utils import calculer_metriques

# ---------------------------------------------------------------------------
# Hyperparamètres
# ---------------------------------------------------------------------------
TICKER = "BTC-USD"
PERIODE = "5y"
EPOCHS = 50
BATCH_SIZE = 32
RATIO_TRAIN = 0.80          # 80 % des données pour l'entraînement
CHEMIN_MODELE = os.path.join(os.path.dirname(__file__), "..", "models", "lstm_btc.h5")


def split_temporel(X: np.ndarray, y: np.ndarray, ratio: float = 0.80):
    """
    Divise les données en ensembles d'entraînement et de test
    en respectant l'ordre chronologique (pas de mélange aléatoire).

    Args:
        X     : Tableau d'entrées (n_samples, timesteps, features).
        y     : Tableau de cibles (n_samples,).
        ratio : Part des données allouée à l'entraînement.

    Returns:
        Tuple (X_train, X_test, y_train, y_test).
    """
    coupe = int(len(X) * ratio)
    return X[:coupe], X[coupe:], y[:coupe], y[coupe:]


def main():
    # -----------------------------------------------------------------------
    # 1. Chargement et préparation des données
    # -----------------------------------------------------------------------
    X, y, scaler, _ = preparer_donnees(ticker=TICKER, periode=PERIODE)

    # -----------------------------------------------------------------------
    # 2. Découpage temporel train / test
    # -----------------------------------------------------------------------
    X_train, X_test, y_train, y_test = split_temporel(X, y, ratio=RATIO_TRAIN)
    print(f"[INFO] Entraînement : {X_train.shape[0]} séquences | Test : {X_test.shape[0]} séquences")

    # -----------------------------------------------------------------------
    # 3. Construction du modèle
    # -----------------------------------------------------------------------
    input_shape = (X_train.shape[1], X_train.shape[2])  # (60, n_features)
    modele = construire_modele(input_shape=input_shape)
    modele.summary()

    # -----------------------------------------------------------------------
    # 4. Callbacks d'entraînement
    # -----------------------------------------------------------------------
    # EarlyStopping : arrête l'entraînement si la val_loss ne s'améliore plus
    # pendant 10 epochs consécutives, et restaure les meilleurs poids.
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1,
    )

    # ModelCheckpoint : sauvegarde automatiquement le meilleur modèle sur disque
    os.makedirs(os.path.dirname(CHEMIN_MODELE), exist_ok=True)
    checkpoint = ModelCheckpoint(
        filepath=CHEMIN_MODELE,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    # -----------------------------------------------------------------------
    # 5. Entraînement
    # -----------------------------------------------------------------------
    print("\n[INFO] Démarrage de l'entraînement...")
    historique = modele.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.10,   # 10 % du train utilisé pour la validation
        callbacks=[early_stopping, checkpoint],
        verbose=1,
    )

    # -----------------------------------------------------------------------
    # 6. Évaluation sur le jeu de test
    # -----------------------------------------------------------------------
    print("\n[INFO] Évaluation sur le jeu de test...")
    y_pred_normalise = modele.predict(X_test)

    # Dénormalisation : reconstruction du prix en USD
    # Le scaler a été ajusté sur toutes les features ; on reconstruit uniquement
    # la colonne 'Close' (indice 0) en créant un tableau factice de même dimension.
    n_features = scaler.n_features_in_
    y_test_reconstruit = np.zeros((len(y_test), n_features))
    y_pred_reconstruit = np.zeros((len(y_pred_normalise), n_features))

    y_test_reconstruit[:, 0] = y_test
    y_pred_reconstruit[:, 0] = y_pred_normalise.flatten()

    y_test_usd = scaler.inverse_transform(y_test_reconstruit)[:, 0]
    y_pred_usd = scaler.inverse_transform(y_pred_reconstruit)[:, 0]

    # Calcul et affichage des métriques finales
    metriques = calculer_metriques(y_test_usd, y_pred_usd)
    print("\n========================================")
    print("         RÉSULTATS SUR LE TEST          ")
    print("========================================")
    print(f"  MAE  : {metriques['mae']:.2f} USD")
    print(f"  RMSE : {metriques['rmse']:.2f} USD")
    print("========================================")
    print(f"\n[INFO] Modèle sauvegardé dans : {os.path.abspath(CHEMIN_MODELE)}")


if __name__ == "__main__":
    main()
