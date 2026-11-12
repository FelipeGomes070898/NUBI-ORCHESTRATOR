"""Peças mínimas que a Nubi pegava emprestadas do Archive Studio AI, para ela rodar SOZINHA (só com CPU)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path


def data_root() -> Path:
    """Pasta dos dados (o cérebro fica em ``NUBI_HOME`` ou em ``~/.nubi``)."""
    root = Path(os.environ.get("NUBI_ROOT") or (Path.home() / ".nubi_dados"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def default_home() -> Path:
    """Pasta do cérebro: ``NUBI_HOME`` se existir; senão a pasta ``cerebro/`` ao lado do código (o cérebro viaja junto com o projeto);
    se o projeto estiver num lugar sem permissão de escrita, ``~/.nubi_dados/nubi``."""
    env = os.environ.get("NUBI_HOME")
    if env:
        return Path(env)
    proj = Path(__file__).resolve().parent.parent
    local = proj / "cerebro"
    if local.exists() or os.access(proj, os.W_OK):
        return local
    return data_root() / "nubi"


@dataclass
class _Settings:
    """Configuração por variáveis de ambiente (provedor de IA opcional, compatível com OpenAI: OmniRoute, LM Studio, Ollama, OpenRouter…)."""
    nubi_provider_url: str = ""
    nubi_provider_model: str = ""
    nubi_provider_key: str = ""
    nubi_provider_mode: str = "off"            # off | auto | sempre


def load_settings() -> _Settings:
    return _Settings(os.environ.get("NUBI_PROVIDER_URL", ""), os.environ.get("NUBI_PROVIDER_MODEL", ""), os.environ.get("NUBI_PROVIDER_KEY", ""),
                     os.environ.get("NUBI_PROVIDER_MODE", "off"))


class YouTubeError(Exception):
    """Erro da pesquisa no YouTube (a pesquisa em si era do Archive Studio; aqui só existe para o código antigo importar)."""


@dataclass
class Criteria:
    days: int = 14
    min_views: int = 1_000_000
    region: str = ""
    language: str = ""
    min_seconds: int = 0
    max_seconds: int = 0
    exclude_shorts: bool = False

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"\w+", (s or "").lower()) if len(w) > 3}


def similarity(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0
