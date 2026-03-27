from src.preprocess import preprocess_data
from src.train_models import train_models
from src.ensemble import build_voting, build_stacking
from src.evaluate import evaluate
import joblib


X_train, X_test, y_train, y_test = preprocess_data("data/dataset.csv")


models = train_models(X_train, y_train)


print("Individual Models:")
for name, model in models.items():
    scores = evaluate(model, X_test, y_test)
    print(name, scores)


voting_model = build_voting(models)
voting_model.fit(X_train, y_train)
voting_scores = evaluate(voting_model, X_test, y_test)

print("\nVoting Ensemble:", voting_scores)


stacking_model = build_stacking(models)
stacking_model.fit(X_train, y_train)
stacking_scores = evaluate(stacking_model, X_test, y_test)

print("\nStacking Ensemble:", stacking_scores)


best_model = voting_model 
joblib.dump(best_model, "models/best_model.pkl")