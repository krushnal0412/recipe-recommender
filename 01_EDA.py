#!/usr/bin/env python
# coding: utf-8

# In[23]:


import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# In[3]:


df=pd.read_csv(r"C:\Users\Krushnal\Downloads\Cleaned_Indian_Food_Dataset.csv.zip")


# In[4]:


df.columns


# In[5]:


df


# In[6]:


df[['TranslatedRecipeName','Cleaned-Ingredients','TranslatedInstructions']].head()


# In[7]:


df.isnull().sum()


# In[8]:


df.shape


# In[9]:


df.duplicated().sum()


# In[10]:


df_core = df[['TranslatedRecipeName', 'Cleaned-Ingredients', 'TranslatedInstructions']].copy()


# In[11]:


df_core


# In[12]:


#.iloc is used to get rows and coloumns data
df_core['Cleaned-Ingredients'].iloc[0]


# In[13]:


df_core['Cleaned-Ingredients'] = (
    df_core['Cleaned-Ingredients']
    .str.lower()
    .str.replace('[^a-z, ]', '', regex=True)
    .str.replace('\s+', ' ', regex=True)
    .str.strip()
)


# In[14]:


df_core['Cleaned-Ingredients'] = df_core['Cleaned-Ingredients'].apply(
    lambda x: ','.join([i.strip() for i in x.split(',')])
)


# In[15]:


df_core['Cleaned-Ingredients'].head(5)


# In[16]:


df_core['Cleaned-Ingredients'].sample(5)


# In[17]:


vectorizer = TfidfVectorizer()


# In[21]:


tfidf_matrix = vectorizer.fit_transform(df_core['Cleaned-Ingredients'])


# In[22]:


vectorizer.get_feature_names_out()


# In[24]:


similarity = cosine_similarity(tfidf_matrix)


# In[27]:


def recommend(TranslatedRecipeName):

    scores = list(enumerate(similarity[TranslatedRecipeName]))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    scores = scores[1:3]

    for i in scores:
        print(df.iloc[i[0]]["TranslatedRecipeName"])


# In[28]:


recommend(0)


# In[33]:


query = ["cheese bread paneer"]

query_vec = vectorizer.transform(query)

scores = cosine_similarity(query_vec, tfidf_matrix)

print(scores)


# In[39]:


best = scores.argmax()

x = df.iloc[best]

print("Recipe:", x["TranslatedRecipeName"])
print("\nIngredients:", x["Cleaned-Ingredients"])
print("\nInstructions:", x["TranslatedInstructions"])


# In[ ]:





# In[ ]:




