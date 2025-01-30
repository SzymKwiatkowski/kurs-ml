# Python project template

## Config

Create environment with command:

```bash
python -m venv .venv
```

## Using config file

Copy config file to main directory:

```bash
cp templates/config.yaml.template config.yaml
```

Then insert your required credentials

## Pylint

For linux bash pylint is supported via command:

```bash
bash pylint.sh
```

Either way add pylint to IDE or editor to work with project without failing on push.

## Using mlflow

To use ml flow install dependencies and then run:

```
mlflow server --backend-store-uri ./mlflow/mlflow_db \
              --default-artifact-root ./mlflow/mlflowruns \
              --host 0.0.0.0 \
              --port 5000
```