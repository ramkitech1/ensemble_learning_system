from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

def train_models(X_train, y_train):
    models = {}

    models['logistic'] = LogisticRegression()
    models['rf'] = RandomForestClassifier()
    models['gb'] = GradientBoostingClassifier()

    for name, model in models.items():
        model.fit(X_train, y_train)

    return models