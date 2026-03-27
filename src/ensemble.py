from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression

def build_voting(models):
    voting = VotingClassifier(
        estimators=[
            ('lr', models['logistic']),
            ('rf', models['rf']),
            ('gb', models['gb'])
        ],
        voting='soft'
    )
    return voting


def build_stacking(models):
    stacking = StackingClassifier(
        estimators=[
            ('rf', models['rf']),
            ('gb', models['gb'])
        ],
        final_estimator=LogisticRegression()
    )
    return stacking