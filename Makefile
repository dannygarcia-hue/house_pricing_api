ENTORNO ?= env_house_pricing
PUERTO ?= 8000
EJECUTAR = conda run -n $(ENTORNO) --no-capture-output

.PHONY: ayuda instalar servir probar lint format verificar

ayuda:
	@echo "Objetivos disponibles:"
	@echo "  make instalar   Instala requirements.txt y el paquete house_pricing del repo hermano"
	@echo "  make servir     Levanta el API en http://localhost:$(PUERTO) con recarga automatica"
	@echo "  make probar     Corre la suite de pruebas"
	@echo "  make lint       Verifica formato y estilo sin modificar archivos"
	@echo "  make format     Aplica formato y correcciones automaticas"
	@echo "  make verificar  lint + probar, lo que debe pasar antes de un commit"
	@echo ""
	@echo "Variables: ENTORNO=$(ENTORNO)  PUERTO=$(PUERTO)"

instalar:
	$(EJECUTAR) pip install -r requirements.txt
	$(EJECUTAR) pip install -e ../house_pricing

servir:
	$(EJECUTAR) uvicorn app.main:app --reload --host 0.0.0.0 --port $(PUERTO)

probar:
	$(EJECUTAR) pytest

lint:
	$(EJECUTAR) ruff format --check .
	$(EJECUTAR) ruff check .

format:
	$(EJECUTAR) ruff format .
	$(EJECUTAR) ruff check --fix .

verificar: lint probar
