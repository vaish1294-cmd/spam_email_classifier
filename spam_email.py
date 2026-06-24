from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

emails = [
    "Win a free iPhone now",
    "Claim your prize",
    "Meeting at 10 AM",
    "Project submission tomorrow"
]

labels = ["spam", "spam", "ham", "ham"]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

model = MultinomialNB()
model.fit(X, labels)

test = ["Free prize waiting for you"]
test_X = vectorizer.transform(test)

print("Prediction:", model.predict(test_X)[0])