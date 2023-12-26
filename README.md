# Cardinality Estimation using a Quantum Neural Network


## Some Development tips
Make sure first, that you are in the poetry environment
```
poetry shell
```

Install once in the beginng the stubs for the two packages.
```
stubgen -p qnn_cardest_data -o stubs
stubgen -p qnn_cardest_models -o stubs
stubgen -p qnn_cardest_utils -o stubs
```

Static code analysis using mypi:
```
mypy ./ --config-file=mypy.ini --install-types --explicit-package-base
```
