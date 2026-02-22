#!/usr/bin/env python
# coding: utf-8

# # Multiple linear regression model
# ### Let's mimic the process of building our trading model of SPY, base on the historical data of different stock markets

# In[1]:


import pandas as pd
import statsmodels.formula.api as smf
import numpy as np
import matplotlib.pyplot as plt

# In[2]:


import warnings
warnings.filterwarnings("ignore")

# In[4]:


# import all stock market data into DataFrame
aord = pd.read_csv('data/ALLOrdinary.xls')
nikkei = pd.read_csv('data/Nikkei225.xls')
hsi = pd.read_csv('data/HSI.xls')
daxi = pd.read_csv('data/DAXI.xls')
cac40 = pd.read_csv('data/CAC40.xls')
sp500 = pd.read_csv('data/SP500.xls')
dji = pd.read_csv('data/DJI.xls')
nasdaq = pd.read_csv('data/nasdaq_composite.xls')
spy = pd.read_csv('data/SPY.xls')

# In[5]:


nasdaq.head()

# ## Step 1: Data Munging

# In[6]:


# Due to the timezone issues, we extract and calculate appropriate stock market data for analysis
# Indicepanel is the DataFrame of our trading model
indicepanel=pd.DataFrame(index=spy.index)

indicepanel['spy']=spy['Open'].shift(-1)-spy['Open']
indicepanel['spy_lag1']=indicepanel['spy'].shift(1)
indicepanel['sp500']=sp500["Open"]-sp500['Open'].shift(1)
indicepanel['nasdaq']=nasdaq['Open']-nasdaq['Open'].shift(1)
indicepanel['dji']=dji['Open']-dji['Open'].shift(1)

indicepanel['cac40']=cac40['Open']-cac40['Open'].shift(1)
indicepanel['daxi']=daxi['Open']-daxi['Open'].shift(1)

indicepanel['aord']=aord['Close']-aord['Open']
indicepanel['hsi']=hsi['Close']-hsi['Open']
indicepanel['nikkei']=nikkei['Close']-nikkei['Open']
indicepanel['Price']=spy['Open']

# In[7]:


spy.head()

# In[8]:


indicepanel.head()

# In[9]:


# Lets check whether do we have NaN values in indicepanel
indicepanel.isnull().sum()

# In[10]:


# We can use method 'ffill()' from dataframe to forward filling the Nan values
# Then we can drop the reminding Nan values
indicepanel = indicepanel.ffill()
indicepanel = indicepanel.dropna()

# In[11]:


# Lets check whether do we have Nan values in indicepanel now
indicepanel.isnull().sum()

# In[14]:


# save this indicepanel for part 4.5
path_save = 'data/indicepanel.csv'
indicepanel.to_csv(path_save)

# In[15]:


print(indicepanel.shape)

# ## Step 2: Data Spliting

# In[16]:


#split the data into (1)train set and (2)test set

Train = indicepanel.iloc[-2000:-1000, :]
Test = indicepanel.iloc[-1000:, :]
print(Train.shape, Test.shape)

# ## Step 3: Explore the train data set

# In[18]:


# Generate scatter matrix among all stock markets (and the price of SPY) to observe the association

from pandas.plotting import scatter_matrix
sm = scatter_matrix(Train, figsize=(10, 10))

# ## Step 4: Check the correlation of each index between spy

# In[19]:


# Find the indice with largest correlation
corr_array = Train.iloc[:, :-1].corr()['spy']
print(corr_array)

# In[20]:


formula = 'spy~spy_lag1+sp500+nasdaq+dji+cac40+aord+daxi+nikkei+hsi'
lm = smf.ols(formula=formula, data=Train).fit()
lm.summary()

# ## Step 5: Make prediction

# In[21]:


Train['PredictedY'] = lm.predict(Train)
Test['PredictedY'] = lm.predict(Test)

# In[22]:


plt.scatter(Train['spy'], Train['PredictedY'])

# ## Step 6: Model evaluation - Statistical standard

# We can measure the performance of our model using some statistical metrics - **RMSE**, **Adjusted $R^2$ **

# In[23]:


# RMSE - Root Mean Squared Error, Adjusted R^2
def adjustedMetric(data, model, model_k, yname):
    data['yhat'] = model.predict(data)
    SST = ((data[yname] - data[yname].mean())**2).sum()
    SSR = ((data['yhat'] - data[yname].mean())**2).sum()
    SSE = ((data[yname] - data['yhat'])**2).sum()
    r2 = SSR/SST
    adjustR2 = 1 - (1-r2)*(data.shape[0] - 1)/(data.shape[0] -model_k -1)
    RMSE = (SSE/(data.shape[0] -model_k -1))**0.5
    return adjustR2, RMSE

# In[24]:


def assessTable(test, train, model, model_k, yname):
    r2test, RMSEtest = adjustedMetric(test, model, model_k, yname)
    r2train, RMSEtrain = adjustedMetric(train, model, model_k, yname)
    assessment = pd.DataFrame(index=['R2', 'RMSE'], columns=['Train', 'Test'])
    assessment['Train'] = [r2train, RMSEtrain]
    assessment['Test'] = [r2test, RMSEtest]
    return assessment

# In[25]:


# Get the assement table fo our model
print(assessTable(Test, Train, lm, 9, 'spy'))
