# SpeechLab WSL2 / Ubuntu CLI shortcuts
PY ?= python3

.PHONY: menu doctor check rnn board probes daily dl04 dl04-all

menu:
	@bash ./start.sh

doctor:
	$(PY) lab.py doctor

check:
	$(PY) lab.py check

rnn:
	$(PY) lab.py train rnn --profile fast
	$(PY) lab.py board

board:
	$(PY) lab.py board

probes:
	$(PY) probes.py

daily:
	$(PY) daily.py

dl04:
	@cd ../DL04 && bash ./start.sh

dl04-all:
	@cd ../DL04 && $(PY) check.py all
