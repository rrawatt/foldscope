from _data import sample

from foldscope.preprocessing.anomaly import Detector

X, _, _ = sample()
detector = Detector("isolation", contamination=0.02).fit(X[:400])
print(detector.detect(X[400:]).nlargest(5, "score"))
