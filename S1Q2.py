import pandas as pd
from pandas import ExcelFile
from pandas import ExcelWriter
import numpy as np
import matplotlib.pyplot as plt
data=pd.read_csv("Iris.csv")
PetalLengthCm = data["PetalLengthCm"]
PetalWidthCm = data["PetalWidthCm"]
x=[]
y=[]
x=list(PetalLengthCm)
y=list(PetalWidthCm)
plt.scatter(x,y)
plt.xlabel('PetalLengthCm->')
plt.ylabel('PetalWidthCm->')
plt.title('Data')
plt.show()
#categorical vales in numerical format
dummy=pd.get_dummies(df['Species'])
dummy.head()
df2=pd.concat((df,dummy),axis=1)
df2.head()
df2=df2.drop(('Species'),axis=1)
df2.head()
df2.tail()