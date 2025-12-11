#!/usr/bin/env bash

set -x
GPUS=$1

PY_ARGS=${@:1}

CUDA_VISIBLE_DEVICES="0" python main_BERT.py ${PY_ARGS}
