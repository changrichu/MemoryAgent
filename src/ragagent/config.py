"""
MemoryAgent 配置管理
"""
from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """全局配置,从 .env 文件加载"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ----- LLM -----
    openai_api_key: str = ""
    openai_api_base: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    # ----- Embedding -----
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    embedding_device: str = "cpu"

    # ----- Reranker -----
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "cpu"
    # 关闭后检索按向量分数排序,不加载 CrossEncoder 模型
    reranker_enabled: bool = True

    # ----- Redis -----
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: Optional[str] = None

    # ----- PostgreSQL -----
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "memoryagent"
    postgres_user: str = "postgres"
    # 不设默认口令:请通过 .env / 环境变量注入
    postgres_password: str = ""

    # ----- Milvus -----
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_user: str = "root"
    milvus_password: str = ""

    # ----- Neo4j -----
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""

    # ----- 业务参数 -----
    l1_max_messages: int = 10
    l2_summary_trigger: int = 10
    l3_top_k: int = 20
    final_top_k: int = 5
    retrieval_score_threshold: float = 0.6

    # ----- 记忆生命周期 -----
    # 召回分数时间衰减半衰期(天);0 表示不衰减
    memory_decay_half_life_days: float = 30.0
    # L3 写入去重:与已有事实余弦相似度 >= 该值视为重复,跳过写入
    memory_dedupe_threshold: float = 0.95

    # ----- API 安全 -----
    # 设置后 /chat 与 /memory/* 需带 X-API-Key 请求头;未设置则不启用鉴权
    # (仅适合本地开发,公网部署务必设置)
    api_key: Optional[str] = None
    # CORS 白名单,逗号分隔;默认只允许本地前端
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    # ----- Langfuse(路线图,尚未接线) -----
    langfuse_public_key: Optional[str] = None
    langfuse_secret_key: Optional[str] = None
    langfuse_host: str = "http://localhost:3000"

    # ----- API -----
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def redis_url(self) -> str:
        auth = f":{self.redis_password}@" if self.redis_password else ""
        return f"redis://{auth}{self.redis_host}:{self.redis_port}/{self.redis_db}"

    @property
    def postgres_url(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()
