import pickle
import pandas as pd

pipe = pickle.load(open('pipe.pkl', 'rb'))

columns = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
new_passenger = pd.DataFrame([[2, 'male', 31.0, 0, 0, 10.5, 'S']], columns=columns)

result = pipe.predict(new_passenger)[0]
print("Prediction:", result)
print("This person will survive" if result == 1 else "This person will not survive")
