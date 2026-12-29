.PHONY: install test verify lint train eval bench

install:
	pip install -e ".[dev]"

test:
	pytest -v

verify:
	python scripts/verify_physics.py
	python scripts/verify_tbhpo.py

lint:
	ruff check bastion_gat scripts tests

train:
	python scripts/train.py --scenario b --num-uavs 3 --num-devices 60 --horizon 3000 --episodes 50

eval:
	python scripts/evaluate.py --scenario b --num-uavs 6 --num-devices 60 --horizon 2400 --episodes 10

bench:
	python scripts/benchmark_latency.py
