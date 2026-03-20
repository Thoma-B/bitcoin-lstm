"""
model.py
--------
Définition de l'architecture du réseau de neurones LSTM utilisé pour
la prédiction du prix du Bitcoin.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam


def construire_modele(input_shape: tuple) -> Sequential:
    """
    Construit et compile un modèle LSTM à deux couches empilées.

    Architecture :
        - Couche LSTM 1 : 50 unités, retourne les séquences complètes
        - Dropout 1     : 20% de neurones désactivés aléatoirement (régularisation)
        - Couche LSTM 2 : 50 unités, retourne uniquement le dernier état
        - Dropout 2     : 20% de neurones désactivés aléatoirement
        - Dense         : 1 neurone de sortie (prix de clôture prédit)

    La fonction de perte utilisée est l'erreur quadratique moyenne (MSE),
    adaptée aux problèmes de régression sur séries temporelles.

    Args:
        input_shape : Tuple (sequence_length, n_features) décrivant la forme
                      des séquences d'entrée.

    Returns:
        Modèle Keras compilé, prêt à l'entraînement.
    """
    modele = Sequential(name="LSTM_Bitcoin")

    # --- Première couche LSTM ---
    # return_sequences=True permet de transmettre la séquence complète
    # à la deuxième couche LSTM (nécessaire pour empiler les couches)
    modele.add(
        LSTM(
            units=50,
            return_sequences=True,
            input_shape=input_shape,
            name="lstm_1",
        )
    )
    modele.add(Dropout(rate=0.2, name="dropout_1"))

    # --- Deuxième couche LSTM ---
    # return_sequences=False (par défaut) : seul le dernier état est transmis
    modele.add(
        LSTM(
            units=50,
            return_sequences=False,
            name="lstm_2",
        )
    )
    modele.add(Dropout(rate=0.2, name="dropout_2"))

    # --- Couche de sortie ---
    # Une seule unité pour prédire le prix de clôture normalisé
    modele.add(Dense(units=1, name="sortie"))

    # --- Compilation ---
    # Optimiseur Adam avec taux d'apprentissage par défaut (0.001)
    # Métrique d'évaluation : MAE (Mean Absolute Error) plus interprétable que MSE
    modele.compile(
        optimizer=Adam(),
        loss="mean_squared_error",
        metrics=["mae"],
    )

    return modele


if __name__ == "__main__":
    # Affichage du résumé du modèle pour vérification de l'architecture
    exemple_shape = (60, 9)  # 60 jours, 9 features
    modele = construire_modele(input_shape=exemple_shape)
    modele.summary()
