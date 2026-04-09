# Fake News Detection

> **Fork Context:** This project was forked from [nishitpatel01/Fake_News_Detection](https://github.com/nishitpatel01/Fake_News_Detection) as part of a computer systems security course project. The original project implements ML-based fake news detection using Logistic Regression on the LIAR dataset. My contributions focused on identifying and hardening the security vulnerabilities introduced by new feature additions.

## My Contributions

The following were added as part of the security course project:

- **Input validation and sanitization** — XSS prevention, injection attack prevention, and DoS protection via input size limits (`security.py`)
- **Secure API key management** — API keys loaded from `.env` via environment variables with validation against placeholder values (`security.py`)
- **Google Fact Check API integration** — Cross-references claims with professional fact-checkers (PolitiFact, Snopes, FactCheck.org) with secure credential handling (`factcheck_api.py`)
- **Speaker credibility scoring** — Uses historical LIAR dataset data to assess speaker trustworthiness and adjust prediction confidence
- **Model retraining script** — Fixed compatibility issue with outdated scikit-learn model (`retrain_model.py`)
- **Security testing documentation** — See [Security Testing](#security-testing) section below

---

## Overview

This project uses natural language processing techniques and machine learning algorithms to classify fake news articles using scikit-learn.

### Research Context

**Foundational Paper:** [Kim (2014) — Convolutional Neural Networks for Sentence Classification](https://aclanthology.org/D14-1181.pdf)
Kim’s CNN model is one of the core foundations of modern text classification. The LIAR paper directly compares its results against CNN-based approaches.

**Contemporary Paper:** [Augenstein et al. (2019) — MultiFC: A Real-World Multi-Domain Dataset for Evidence-Based Fact Checking](https://aclanthology.org/D19-1475.pdf)
This paper builds on the LIAR dataset as one of the earliest structured resources for political fact-checking, highlighting the need for richer contextual information including source, claim, and speaker properties — which directly supports this project’s addition of speaker credibility scores.

## Getting Started

These instructions will get you a copy of the project up and running on your local machine for development and testing purposes. See deployment for notes on how to deploy the project on a live system.

### Prerequisites

What things you need to install the software and how to install them:

1. Python 3.6+
   - This setup requires that your machine has Python 3.6 or higher installed. You can refer to https://www.python.org/downloads/ to download Python.
   - Setting up PATH variable is optional as you can also run program without it (more instructions below).
2. Second and easier option is to download Anaconda and use its Anaconda prompt to run the commands. To install Anaconda check https://www.anaconda.com/download/
3. Install required packages:
   ```
   pip install -r requirements.txt
   ```
   Or install individually:
   ```
   pip install scikit-learn numpy scipy pandas requests python-dotenv
   ```

### Optional: Google Fact Check API Setup

To enable fact-checking against professional fact-checkers (PolitiFact, Snopes, etc.):

1. Go to https://console.cloud.google.com/
2. Create or select a project
3. Enable "Fact Check Tools API"
4. Create an API key under "APIs & Services" > "Credentials"
5. Create a `.env` file in the project root:
   ```
   GOOGLE_FACTCHECK_API_KEY=your_api_key_here
   ```

**Note:** The system works without the API - it will use ML-only predictions if the API is not configured.   

#### Dataset used
The data source used for this project is LIAR dataset which contains 3 files with .tsv format for test, train and validation. Below is some description about the data files used for this project.
	
LIAR: A BENCHMARK DATASET FOR FAKE NEWS DETECTION

William Yang Wang, "Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection, to appear in Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (ACL 2017), short paper, Vancouver, BC, Canada, July 30-August 4, ACL.

the original dataset contained 13 variables/columns for train, test and validation sets as follows:

* Column 1: the ID of the statement ([ID].json).
* Column 2: the label. (Label class contains: True, Mostly-true, Half-true, Barely-true, FALSE, Pants-fire)
* Column 3: the statement.
* Column 4: the subject(s).
* Column 5: the speaker.
* Column 6: the speaker's job title.
* Column 7: the state info.
* Column 8: the party affiliation.
* Column 9-13: the total credit history count, including the current statement.
* 9: barely true counts.
* 10: false counts.
* 11: half true counts.
* 12: mostly true counts.
* 13: pants on fire counts.
* Column 14: the context (venue / location of the speech or statement).

To make things simple we have chosen only 2 variables from this original dataset for this classification. The other variables can be added later to add some more complexity and enhance the features.

Below are the columns used to create 3 datasets that have been in used in this project
* Column 1: Statement (News headline or text).
* Column 2: Label (Label class contains: True, False)
 
You will see that newly created dataset has only 2 classes as compared to 6 from original classes. Below is method used for reducing the number of classes.

* Original 	--	New
* True	   	--	True
* Mostly-true	-- 	True
* Half-true	-- 	True
* Barely-true	-- 	False
* False		-- 	False
* Pants-fire	-- 	False

The dataset used for this project were in csv format named train.csv, test.csv and valid.csv and can be found in repo. The original datasets are in "liar" folder in tsv format.


### File descriptions

#### DataPrep.py
This file contains all the pre processing functions needed to process all input documents and texts. First we read the train, test and validation data files then performed some pre processing like tokenizing, stemming etc. There are some exploratory data analysis is performed like response variable distribution and data quality checks like null or missing values etc.

#### FeatureSelection.py
In this file we have performed feature extraction and selection methods from sci-kit learn python libraries. For feature selection, we have used methods like simple bag-of-words and n-grams and then term frequency like tf-tdf weighting. we have also used word2vec and POS tagging to extract the features, though POS tagging and word2vec has not been used at this point in the project.

#### classifier.py
Here we have build all the classifiers for predicting the fake news detection. The extracted features are fed into different classifiers. We have used Naive-bayes, Logistic Regression, Linear SVM, Stochastic gradient descent and Random forest classifiers from sklearn. Each of the extracted features were used in all of the classifiers. Once fitting the model, we compared the f1 score and checked the confusion matrix. After fitting all the classifiers, 2 best performing models were selected as candidate models for fake news classification. We have performed parameter tuning by implementing GridSearchCV methods on these candidate models and chosen best performing parameters for these classifier. Finally selected model was used for fake news detection with the probability of truth. In Addition to this, We have also extracted the top 50 features from our term-frequency tfidf vectorizer to see what words are most and important in each of the classes. We have also used Precision-Recall and learning curves to see how training and test set performs when we increase the amount of data in our classifiers.

#### prediction.py
Our finally selected and best performing classifier was ```Logistic Regression``` which was then saved on disk with name ```final_model.sav```. Once you clone this repository, this model will be copied to user's machine and will be used by prediction.py file to classify the fake news. It takes a news article as input from user then model is used for final classification output that is shown to user along with probability of truth.

**Enhanced Features (2025 Update):**
- **Keyword Highlighting**: Shows which words influenced the prediction
- **Speaker Credibility**: Uses historical data to assess speaker trustworthiness
- **Google Fact Check API**: Cross-references claims with professional fact-checkers
- **Model Comparison**: Compare baseline vs enhanced model predictions
- **Security Module**: Input validation and secure API key handling

#### factcheck_api.py
This module integrates with the Google Fact Check Tools API to cross-reference claims with professional fact-checking organizations (PolitiFact, Snopes, FactCheck.org, etc.). When a claim has been previously fact-checked, the API verdict can override or reinforce the ML model's prediction.

#### security.py
Security module providing:
- **SecureConfig**: Secure API key loading from .env file with validation
- **InputValidator**: Input validation and sanitization to prevent XSS, injection attacks, and DoS via oversized inputs

Below is the Process Flow of the project:

<p align="center">
  <img width="600" height="750" src="https://github.com/nishitpatel01/Fake_News_Detection/blob/master/images/ProcessFlow.PNG">
</p>

### Performance
Below is the learning curves for our candidate models. 

**Logistic Regression Classifier**

<p align="center">
  <img width="550" height="450" src="https://github.com/nishitpatel01/Fake_News_Detection/blob/master/images/LR_LCurve.PNG">
</p>

**Random Forest Classifier**

<p align="center">
  <img width="550" height="450" src="https://github.com/nishitpatel01/Fake_News_Detection/blob/master/images/RF_LCurve.png">
</p>

### Installing and Running

1. Clone this repo:
   ```
   git clone https://github.com/mastercell85/Fake_News_Detection.git
   cd Fake_News_Detection
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Run the prediction tool:
   ```
   python prediction.py
   ```

4. Enter a news headline when prompted. The model will classify it as "True" or "False" with a probability score.

### Operating Modes

When running `prediction.py`, you can choose between three modes:

1. **Comparison Mode** (default): Shows both baseline and enhanced model results side-by-side
2. **Enhanced Mode**: New model with keywords, speaker credibility, and fact-check API
3. **Baseline Mode**: Original simple prediction output

Type `mode` during runtime to switch between modes.

### Commands

- `quit` — Exit the program
- `mode` — Change operating mode
- `speakers` — List sample speakers in the database with their credibility scores

### Security Testing

To verify the security module is working, try these inputs:
- `<script>alert('xss')</script>` — Should be rejected (XSS attempt)
- `ab` — Should be rejected (too short)
- `The president announced new policies` — Should work normally

