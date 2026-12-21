from foldscope import MLPipeline, default_registry
from foldscope.uncertainty import Calibration
from foldscope.validation import validate


def test_receipt(data):
    X, _, z = data
    r = default_registry()
    pipeline = MLPipeline(
        [
            ("fill", r.create("median")),
            ("outliers", r.create("isolation")),
            ("select", r.create("elastic_net", task="classification", k=3)),
            ("model", r.create("logistic")),
        ]
    )
    pipeline.fit(X[:80], z[:80])
    calibrated = Calibration().calibrate(pipeline, X[80:120], z[80:120])
    report = validate(calibrated, X[:80], X[120:], z[120:])
    assert report.to_frame().query("metric=='roc_auc'").value.iloc[0] > 0.9
