# CS506-Kaggle-Midterm

# Kaggle Username: sanyamgupta2

The aim of this project was to build a model that could predict ratings, labeled as "Score"", for songs based on user reviews and additional data provided.

### Data Exploration
I started by reading through the description of the data on the Kaggle page, this had column names and details about them. This mentioned that 447 583 rows were present, each being a unique review and 80 000 of them missing values in the Score column. These missing values is what needs to be predicted. Next I opened the train.csv file to see the data not just column names and information. I then printed the distribution of each class to see how which values in "Score" were being over and under represented.

### Feature Extraction/Engineering
During my data exploration I found that reviewers, albums or even artists would sometimes have consistent scores. Some positive reviews and some negative ones had lots of " ! ", some reviews were long, some short, maybe these details would be useful so they were included. One extra thing that needed to be done was Laplace smoothing. Sometimes reviewers gave only one score, smoothing would prevent that one score from defining the users future reviews as being that one score. Tf-idf was additionally performed on the review text, using sklearn HashingVectorizer and TfidfTransformer (choice of hasingvectorizer explained in struggles). 

### Model Creation and Assumptions
Some constraints that I had to consider was that neural networks, deep learning and boosting methods could not be used. I started off with a simple implementation of surprise Singular Value Decomposition++ with no feature engineering. This immediately produced terrible results and was quickly abandoned. While reviewing my notes I realized surprise and collabrative filtering wasn't the right thing to do. My next attempt saw me using Logisitic regression as this is a common method used with Tf-idf. This produced better results so it was kept and added onto. In the end I added ridge regression too, these two would feed into a random forest classifier.

### Model Tuning
For the ridge regressor and logistic regressor n_jobs = 2 had to be specified as more than that would cause memory issues. 

The random forest gets 39 features, 
    5 probabilities from Logisitc Regression , 
    1 ridge score, 
    18 history features (reviewer, album and artist history), 
    9 numeric (helpfulness ratio, etc...), 
    6 VADER (1 feature is overall from -1 to +1, 1 is positive, 1 is negative)
The outputs from VADER were feed into the random forest classifier.

### Model Evalulation / Performance
The evalulation metric for these models was macro F1 score. I would first print out the score from only the logistic regressor, which on it's own was not enough to cross the 100% threshold. I then printed a f1 score after doing random forest classification. Finally, getting the last f1 score as a combination of random forest classification scores with the bost from weight tuning.

### Struggles/ Issues / Open Questions
A large and serious problem that occured was constant crashing, found to be caused by TfidfVectorizer, which is a combination of CountVectorizer and TfidfTransformer. The countVectorizer step would consume too much memory when run on review text so HashingVectorizer was used to great success. Then TfidfTransformer would be run from the HashingVectorizer that was used for the review text and CountVectorizer that was used for genres, which have a much smaller vocabulary that review text. The runtime was also a major pain point and could have been improved with the use of a GPU. Some open questions I have are how well can this model perform on multilingual data? What kind of hashing algorithmn does HashingVectorizer use and can hash collisions cause real noticable problems for my model? Could I keep expanding my ensemble and beat professor Galleti's score again?

### Citations
VADER :

Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, June 2014.

TfidfVectorizer

https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

GC

https://docs.python.org/3/library/gc.html

Joblib

**The joblib developers.** *joblib* (version: latest).
DOI: [10.5281/zenodo.14915601](https://doi.org/10.5281/zenodo.14915601)
URL: <https://github.com/joblib/joblib>

## Metadata

| Field | Value |
|---|---|
| Title | joblib |
| Authors | The joblib developers |
| Version | latest |
| DOI | [10.5281/zenodo.14915601](https://doi.org/10.5281/zenodo.14915601) |
| URL | <https://github.com/joblib/joblib> |
| CFF version | 1.2.0 |

