IN_PROJECT?=true
VERSION=`uv version --short`
CUDA_TAG = cu124
GRAPHLOW_TAG = --group graphlow
PYTHON_VERSION = 3.12

.PHONY: reset
reset:
	rm -r ./.venv || true
	rm uv.lock || true

.PHONY: show_system
show_system:
	@uv run python3 -c "import platform; print(platform.system(), platform.release(), platform.version())"
	@uv --version
	@uv run python3 --version
	@uv run python3 -m pip --version || true


.PHONY: install
install:
	uv sync --refresh --reinstall --python ${PYTHON_VERSION} --extra ${CUDA_TAG} --group dev --group docs ${GRAPHLOW_TAG}

.PHONY: install_benchmark
install_benchmark:
	uv sync --refresh --reinstall --python ${PYTHON_VERSION} --group benchmark

.PHONY: sync
sync:
	uv sync --extra ${CUDA_TAG} --group dev --group docs ${GRAPHLOW_TAG}


.PHONY: mypy
mypy:
	uv run mypy src

.PHONY: format
format:
	uv run ruff format
	uv run ruff check --fix


.PHONY: test
test:
	uv run pytest tests -m "not e2e_test" --device=cpu --cov=src --cov-report term-missing --durations 5

.PHONY: dev_test_lf
test_lf:
	uv run pytest tests -m "not e2e_test" --lf


.PHONY: e2e_test
e2e_test:
	uv run pytest tests -m "e2e_test"


.PHONY: gpu_test
gpu_test:
	uv run pytest tests -m "gpu_test and not e2e_test" --device="cuda:0"


.PHONY: backward_compat_test
backward_compat_test:
	uv run asv machine --yes
	@for commits in benchmarks/correctness/*/commits.txt; do \
		dir=$${commits%/*}; \
		uv run --group benchmark asv run "HASHFILE:$$commits" \
			--bench "^correctness[.]$${dir##*/}[.]" || exit $$?; \
		uv run python3 "$$dir/compare.py" || exit $$?; \
	done


.PHONY: lint
lint:
	uv run ruff check --output-format=full
	uv run ruff format --diff
	# $(MAKE) mypy


.PHONY: examples
examples:
	$(foreach file, \
		$(wildcard examples/**/main.py), \
		cd $(shell dirname $(file)); \
		uv run python3 main.py || exit 1; \
		cd -; \
		)


.PHONY: document
document:
	rm -rf docs/build || true
	rm -rf docs/source/reference/generated || true
	rm -rf docs/source/tutorials/basic_usages || true
	uv run python3 docs/source/render.py
	uv run sphinx-build -M html docs/source docs/build


.PHONY: push_docker_images
push_docker_images: 
	make -f Makefile.docker push
