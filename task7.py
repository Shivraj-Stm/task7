# import libraries
import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.preprocessing import StandardScaler

#load the data
data=load_diabetes()
x=pd.DataFrame(data.data,columns=data.feature_names)
y=data.target
print(data)
X=x.fillna(x.mean())

# Standard  scaler
scales= StandardScaler()
x_scaled=scales.fit_transform(X)

# split the data
x_train,x_test,y_train,y_test=train_test_split(x_scaled,y,test_size=0.2,random_state=42)

#linear regression
lr=LinearRegression()
lr.fit(x_train,y_train)
y_pred_lr=lr.predict(x_test)
mse=mean_squared_error(y_test,y_pred_lr)
r2=r2_score(y_test,y_pred_lr)
print("linear regression mse:",mse)
print("linear regression r2 score:",r2)

#Ridge regression
ridge=Ridge()
ridge.fit(x_train,y_train)
y_pred_ridge=ridge.predict(x_test)
mse_ridge=mean_squared_error(y_test,y_pred_ridge)
r2_ridge=r2_score(y_test,y_pred_ridge)
print("Ridge regression mse:",mse_ridge)
print("Ridge regression r2 score:",r2_ridge)

#Lasso regression
lasso=Lasso()
lasso.fit(x_train,y_train)
y_pred_lasso=lasso.predict(x_test)
mse_lasso=mean_squared_error(y_test,y_pred_lasso)
r2_lasso=r2_score(y_test,y_pred_lasso)
print("Lasso regression mse:",mse_lasso)
print("Lasso regression r2 score:",r2_lasso)

# Applying the clustering ( mean shift, agglomerative)
from sklearn.cluster import MeanShift,AgglomerativeClustering
# mean shift
ms=MeanShift()
ms.fit(x_scaled)
labels_ms=ms.labels_
print("Mean shift labels:",labels_ms)

# agglomerative clustering
agg=AgglomerativeClustering(n_clusters=3)
agg.fit(x_scaled)
labels=agg.labels_
print("Agglomerative clustering labels:",labels)

#model evaluation(Compare Regression models using:

print("model evaluation:")
print("Linear Regression - MSE:", mse, "R2 Score:", r2)
print("Ridge Regression - MSE:", mse_ridge, "R2 Score:", r2_ridge)
print("Lasso Regression - MSE:", mse_lasso, "R2 Score:", r2_lasso)

