.PHONY: help install install-dev dev test run docker clean format ui finetune eval eval-llm stop

help:
	@echo "MemoryAgent - 常用命令"
	@echo ""
	@echo "🛠️  开发:"
	@echo "  make install     安装核心依赖(core+embeddings)"
	@echo "  make install-dev 安装开发依赖(轻量,跑测试/离线评测)"
	@echo "  make dev         启动 FastAPI 开发服务器"
	@echo "  make ui          启动 Web UI (Streamlit)"
	@echo "  make run         一键启动 API + UI + 依赖"
	@echo "  make stop        停止所有服务"
	@echo ""
	@echo "🧪 测试 & 评估:"
	@echo "  make test        跑单元测试(离线,无需外部服务)"
	@echo "  make eval        跑记忆评测黄金集(离线 fake 模式)"
	@echo "  make eval-llm    跑记忆评测黄金集(真实 LLM+存储)"
	@echo ""
	@echo "🚀 部署:"
	@echo "  make docker      启动所有 Docker 服务"
	@echo "  make docker-down 停止 Docker 服务"
	@echo ""
	@echo "🎯 微调:"
	@echo "  make finetune    启动 LoRA 微调(需 GPU,实验性)"
	@echo ""
	@echo "🔧 工具:"
	@echo "  make format      代码格式化"
	@echo "  make clean       清理临时文件"

install:
	pip install -e ".[core,embeddings]"

install-dev:
	pip install -e ".[dev]"

dev:
	uvicorn ragagent.main:app --reload --host 0.0.0.0 --port 8000

ui:
	streamlit run src/ragagent/web_ui/streamlit_app.py --server.port 8501

run:
	bash scripts/run_with_ui.sh

stop:
	bash scripts/stop_ui.sh

test:
	pytest tests/ -v --tb=short

eval:
	python eval/run_eval.py --mode offline

eval-llm:
	python eval/run_eval.py --mode llm

finetune:
	python scripts/finetune_lora.py --base-model qwen2.5-7b --epochs 3

docker:
	docker compose up -d

docker-logs:
	docker compose logs -f

docker-down:
	docker compose down

docker-clean:
	docker compose down -v

format:
	black src/ tests/ examples/ scripts/ eval/
	ruff check --fix src/ tests/ examples/ scripts/ eval/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.log" -delete
	rm -rf .pytest_cache .ruff_cache

init-db:
	python scripts/init_db.py
