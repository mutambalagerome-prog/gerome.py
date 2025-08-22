import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import labelEncoder

#load data (assume train.csv is download)
df = pd.read_csv('train.csv')

#basic processing:Handle missing values, encode categories
df['age'].fillna(df['age'].median(), inplace=True)
df['embarked'].fillna('S', inplace=True)
df['fare'].fillna(df['fare'].median(), inplace=True)
df.drop(['cabin', 'ticket', 'name','passengerID'], axis=1, inplace=True)

#encode gender and embarked
le = labelEncoder()
df['sex'] = le.fit_transform(df['sex'])
df['embarked'] = le.fit_transform(df['embarked'])

#split into features and target
X = df.drop('survived', axis=1)
y = df['survived']

#train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print('data ready! x_train shape:', X_train.shape)