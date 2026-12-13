.PHONY: data train eval test demo serve all

data:   ## download sources and build splits
	python -m training.build_dataset

train:  ## train baselines + PromptShield, write the model
	python -m training.train
	cp promptshield/model/promptshield-v1.json docs/model.json

eval:   ## evaluate the shipped model, write reports/
	python -m training.evaluate

test:
	python -m pytest -q

serve:
	uvicorn api.app:app --reload

demo:   ## open http://localhost:8000
	cd docs && python -m http.server 8000

all: data train eval test
