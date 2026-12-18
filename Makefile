PYTHON ?= python3

.PHONY: install test integration

install:
	$(PYTHON) -m pip install -e .

test:
	$(PYTHON) -m fastdlms.memory --memory-gib 2 --report /tmp/fastdlms-tests-memory.json -- $(PYTHON) -m unittest discover -s tests -v

integration:
	FASTDLMS_INTEGRATION=1 $(PYTHON) -m unittest discover -s tests -p test_saved_answers.py -v
