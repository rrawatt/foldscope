"""Requires the foundation extra, network or cached weights, and applicable model rights."""

import argparse

from _data import sample

from foldscope import Model

parser = argparse.ArgumentParser()
parser.add_argument("--backend", choices=["tabicl", "tabpfn"], default="tabicl")
parser.add_argument("--task", choices=["classification", "regression"], default="classification")
parser.add_argument("--checkpoint", help="Path to local compatible checkpoint")
parser.add_argument("--run", action="store_true", help="Allow model loading, including downloads")
args = parser.parse_args()
if not args.run:
    parser.exit(message="Review docs/backends.md and pass --run to enable prediction.\n")
X, y, z = sample()
options = {"model_path": args.checkpoint} if args.checkpoint else {}
model = Model(args.backend, args.task, options=options, device="cpu")
model.fit(X[:400], (z if args.task == "classification" else y)[:400])
print(model.predict(X[400:405]))
