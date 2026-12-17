import json
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
def rows(p):
    r = [json.loads(line) for line in open(p)]
    return [x["text"] for x in r], [x["label"] for x in r]
xt, yt = rows(sys.argv[1])
xv, yv = rows(sys.argv[2])
vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=300000)
clf = RidgeClassifier(alpha=1.0).fit(vec.fit_transform(xt), yt)
p = clf.predict(vec.transform(xv))
print(json.dumps(dict(model="char 2-5 TF-IDF + RidgeClassifier", train=len(yt), validation=len(yv),
                      accuracy=accuracy_score(yv, p), macro_f1=f1_score(yv, p, average="macro"))))
