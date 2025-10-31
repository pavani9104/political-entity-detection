# Political Entity Detection using Fine-Tuned BERT

This project fine-tunes the **BERT_BASE_CASED** model to detect **political entities** such as **Political Leaders**, **Political Parties**, and **Government Schemes** from news articles.  
Each detected entity is enriched with a short **description obtained through the Wikipedia API**.

---

## Overview

- The model was trained on both **political and non-political news articles**.  
- **Political articles** were obtained by **web scraping** the [Indian Express Political Pulse](https://indianexpress.com/section/political-pulse/) website.  
- **Non-political articles** were taken from the [Kaggle News Articles Data](https://www.kaggle.com/datasets/banuprakashv/news-articles-classification-dataset-for-nlp-and-ml?select=technology_data.csv) dataset.  
- **Entity labels** were created using **LLMs (ChatGPT and Gemini)** for semi-automated annotation.  
- **Wikipedia API** was used to fetch descriptions for each detected political entity.

---

## Model Details

- **Base Model:** `bert-base-cased`  
- **Task:** Named Entity Recognition (NER)  
- **Entity Types:** POLITICAL_LEADER, POLITICAL_PARTY, SCHEME  
- **Description Source:** Wikipedia API  

---

## Data Sources

- [Indian Express – Political Pulse](https://indianexpress.com/section/political-pulse/)  
- [Kaggle – News Articles Data](https://www.kaggle.com/datasets/banuprakashv/news-articles-classification-dataset-for-nlp-and-ml?select=technology_data.csv)  
- Wikipedia API  
- ChatGPT & Gemini (for labeling)