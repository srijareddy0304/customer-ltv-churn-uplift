.PHONY: install run test clean
install:
	pip install -r requirements.txt
run:
	python -m clv_uplift.pipeline --config config/config.yaml
test:
	python -m pytest -q
clean:
	rm -rf artifacts reports/*.json reports/*.png reports/bi
