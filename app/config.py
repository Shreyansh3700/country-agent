"""Application settings, read from environment variables (or a local .env file)."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 20.0
    llm_max_retries: int = 2
    llm_max_concurrency: int = 20           # in-flight OpenAI calls per process

    # Country data provider
    countries_api_base: str = "https://countries.dev"
    http_timeout_seconds: float = 8.0
    http_max_retries: int = 3
    cache_ttl_seconds: int = 3600
    negative_cache_ttl_seconds: int = 300   # remember "not found" for a short time
    breaker_failure_threshold: int = 5      # consecutive failures before the circuit opens
    breaker_reset_seconds: float = 30.0     # how long the circuit stays open

    # Request handling
    data_as_of: str = "2020-2021"           # snapshot age of the provider data
    request_timeout_seconds: float = 25.0   # end-to-end deadline per question
    max_question_length: int = 300
    rate_limit: str = "20/minute"           # per client IP
    global_rate_limit: str = "300/minute"   # all clients together: caps OpenAI spend
    # Number of reverse proxies in front of the app that append to X-Forwarded-For.
    # 0 = no proxy: use the socket IP and ignore the header (a client could forge it).
    # 1 = one proxy (Render): use the LAST entry, which that proxy wrote.
    trusted_proxy_hops: int = 0
    # A header that the edge proxy OVERWRITES with the client IP (Render/Cloudflare:
    # "cf-connecting-ip"). When set, it wins and X-Forwarded-For is never read.
    # Safe only if the app port is reachable through that proxy alone.
    client_ip_header: str = ""
    enable_docs: bool = True                # /docs and /openapi.json
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
