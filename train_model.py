import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.svm import SVC

# Create dataset manually
data = pd.DataFrame({

    'age':[19,25,32,45,52,23,36,41,29,50],

    'sex':['female','male','male','female',
            'male','female','male',
            'female','male','female'],

    'bmi':[27.9,30.1,25.4,33.2,
           29.0,22.5,28.1,
           31.4,26.3,35.2],

    'children':[0,1,2,3,2,
                0,1,2,1,4],

    'smoker':['yes','no','no','yes',
              'yes','no','no',
              'yes','no','yes'],

    'region':['southwest','southeast',
              'northwest','northeast',
              'southwest','northwest',
              'southeast','northeast',
              'southwest','northwest'],

    'category':['Low','Low','Medium',
                'High','High',
                'Low','Medium',
                'High','Medium',
                'High']
})

# Encode
le = LabelEncoder()

for col in data.select_dtypes(include='object').columns:
    data[col]=le.fit_transform(data[col])

X=data.drop('category',axis=1)
y=data['category']

# Scale
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)

# Train
model=SVC()

model.fit(X_scaled,y)

# Save
joblib.dump(model,'svm_model.pkl')
joblib.dump(scaler,'scaler.pkl')

print("Model Saved")