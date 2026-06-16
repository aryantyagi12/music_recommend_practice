import pandas as pd
import re
import nltk
import joblib
import logging
from nltk.corpus import stopwords

from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
df=pd.read_csv("spotify_millsongdata.csv")


df=df.drop("link",axis=1).reset_index(drop=True)
print(df.shape)

df["content"]=df["artist"]+" "+df["text"]
tfidfv=TfidfVectorizer(stop_words='english',max_features=10000)
tfmatric=tfidfv.fit_transform(df['content'])

joblib.dump(tfidfv,'vectorizer.pk1')
joblib.dump(df,'data.pkl')
joblib.dump(tfmatric,'matrix.pkl')


def recommend(song_name,top_n=10):
    song_name=song_name.lower()
    match=df[df['song'].str.lower()==song_name]
    if len(match)==0:
        return "not found"
    idx=match.index[0]
    similarity=cosine_similarity(
        tfmatric[idx],
        tfmatric

    ).flatten()
    similar_indices=similarity.argsort()[-top_n-1:][::-1]

    result=[]
    for i in similar_indices:
        if i==idx:
            continue
        result.append((
            df.iloc[i]['song'],
            df.iloc[i]['artist'],
            float(similarity[i])
        ))
    return result


# if __name__ == "__main__":

#     song = input("Enter song name: ")

#     result = recommend(song)

#     if result is None:
#         print("song not found")
#     else:
#         for count,(song,artist,score) in enumerate(result,start=1):
#             print(
#                 f"{count}.{song}-{artist}"
#                 f"(similarity{score})"
#             )


from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

app=FastAPI()

class songinput(BaseModel):
    song:str
    top_n:int=10
@app.get("/")
def read_root():
    return {"message": "Music Recommendation API"}

@app.post("/recommend")
def get_recommendations(request: songinput):
    recommendation=recommend(request.song,request.top_n)
    if recommendation == "not found":
        raise HTTPException(
        status_code=404,
        detail="Song not found"
    )
    return {"recommendations":recommendation}
    







