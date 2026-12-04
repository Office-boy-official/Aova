import pickle
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv('train.csv')
df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], inplace=True)

X_train, X_test, y_train, y_test = train_test_split(
    df.drop(columns=['Survived']), df['Survived'], test_size=0.2, random_state=42)

trf1 = ColumnTransformer([
    ('impute_age', SimpleImputer(), ['Age']),
    ('impute_embarked', SimpleImputer(strategy='most_frequent'), ['Embarked'])
], remainder='passthrough', verbose_feature_names_out=False).set_output(transform='pandas')

trf2 = ColumnTransformer([
    ('ohe_sex_embarked', OneHotEncoder(sparse_output=False, handle_unknown='ignore'),
     ['Sex', 'Embarked'])
], remainder='passthrough', verbose_feature_names_out=False).set_output(transform='pandas')

trf3 = MinMaxScaler()

trf4 = SelectKBest(score_func=chi2, k=8)

trf5 = DecisionTreeClassifier(random_state=42)

pipe = Pipeline([('trf1', trf1), ('trf2', trf2), ('trf3', trf3),
                 ('trf4', trf4), ('trf5', trf5)])

pipe.fit(X_train, y_train)
print("Pipeline steps:", list(pipe.named_steps))

y_pred = pipe.predict(X_test)
print("Test accuracy:", round(accuracy_score(y_test, y_pred), 4))

print("CV accuracy  :", round(cross_val_score(pipe, X_train, y_train, cv=5).mean(), 4))

params = {'trf5__max_depth': [1, 2, 3, 4, 5, None]}
grid = GridSearchCV(pipe, params, cv=5, scoring='accuracy')
grid.fit(X_train, y_train)
print("Best score  :", round(grid.best_score_, 4))
print("Best params :", grid.best_params_)

pickle.dump(grid.best_estimator_, open('pipe.pkl', 'wb'))
print("Saved pipe.pkl")
