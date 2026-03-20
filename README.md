# Bitcoin Price Prediction avec LSTM

Projet de prédiction du prix du Bitcoin en utilisant un réseau de neurones récurrents (LSTM - Long Short-Term Memory). Ce projet a été développé dans le cadre d'un apprentissage du machine learning appliqué aux séries temporelles financières.

---

## Description

Ce projet utilise des données historiques du Bitcoin (BTC-USD) téléchargées via Yahoo Finance pour entraîner un modèle LSTM capable de prédire les prix futurs. Le modèle exploite plusieurs indicateurs techniques (RSI, MACD, Bandes de Bollinger, moyennes mobiles) comme variables d'entrée afin d'améliorer la qualité des prédictions.

---

## Fonctionnalités

- Téléchargement automatique des données historiques BTC-USD via `yfinance`
- Calcul d'indicateurs techniques : RSI, MACD, Bandes de Bollinger, SMA20, SMA50
- Normalisation des données avec `MinMaxScaler`
- Construction de séquences temporelles (fenêtre glissante de 60 jours)
- Architecture LSTM à 2 couches empilées avec régularisation Dropout
- Pipeline d'entraînement complet avec `EarlyStopping` et `ModelCheckpoint`
- Évaluation du modèle (MAE, RMSE)
- Visualisation des prédictions vs valeurs réelles

---

## Stack technique

| Outil | Rôle |
|---|---|
| **Python 3.10+** | Langage principal |
| **TensorFlow / Keras** | Construction et entraînement du modèle LSTM |
| **Pandas** | Manipulation des données tabulaires |
| **NumPy** | Calculs numériques |
| **Scikit-learn** | Normalisation (MinMaxScaler) et métriques |
| **Matplotlib** | Visualisation des résultats |
| **yfinance** | Téléchargement des données boursières |

---

## Installation

### Prérequis

- Python 3.10 ou supérieur
- `pip` à jour

### Étapes

```bash
# Cloner le dépôt
git clone https://github.com/votre-utilisateur/bitcoin-lstm.git
cd bitcoin-lstm

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# Installer les dépendances
pip install -r requirements.txt
```

---

## Utilisation

### 1. Entraîner le modèle

```bash
python src/train.py
```

Le modèle entraîné est sauvegardé dans `models/lstm_btc.h5`.

### 2. Générer des prédictions

```bash
python src/predict.py
```

Un graphique comparant les prédictions aux valeurs réelles sera affiché, et les métriques (MAE, RMSE) seront imprimées dans le terminal.

---

## Structure du projet

```
bitcoin-lstm/
├── models/
│   └── lstm_btc.h5          # Modèle sauvegardé après entraînement
├── src/
│   ├── data_loader.py        # Téléchargement et préparation des données
│   ├── model.py              # Définition de l'architecture LSTM
│   ├── train.py              # Pipeline d'entraînement complet
│   ├── predict.py            # Chargement du modèle et prédictions
│   └── utils.py              # Fonctions utilitaires (métriques, visualisation)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Paramètres clés

| Paramètre | Valeur |
|---|---|
| Fenêtre temporelle | 60 jours |
| Epochs max | 50 |
| Taille de batch | 32 |
| Split train/test | 80% / 20% |
| Unités LSTM par couche | 50 |
| Dropout | 0.2 |

---

## Résultats attendus

Le modèle produit des prédictions sur la courbe de prix de clôture du Bitcoin. Les métriques MAE et RMSE sont affichées en dollars USD à l'issue de l'entraînement et de l'inférence.

> **Avertissement** : Ce projet est à but éducatif uniquement. Il ne constitue en aucun cas un conseil financier ou un outil de trading.

---

## Licence

MIT
