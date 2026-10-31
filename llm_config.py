from config import SETTINGS


def build_config_list(model: str | None = None, host: str | None = None) -> list[dict]:
    """AG2 config list for a local Ollama model."""
    return [
        {
            "model": model or SETTINGS.default_model,  # must be pulled in Ollama
            "api_type": "ollama",
            "client_host": host or SETTINGS.ollama_host,
        }
    ]


# Backwards compatible name used by older code
config_list = build_config_list()
