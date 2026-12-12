"""File-backed prompt repository implementing IPromptRepositoryPort."""

from pathlib import Path

from pdf_parser.ports.outbound.prompt_repository_port import IPromptRepositoryPort

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


class FilePromptRepository(IPromptRepositoryPort):
    """Load versioned prompt templates from the local filesystem."""

    def __init__(self, prompts_dir: Path = DEFAULT_PROMPTS_DIR) -> None:
        self._prompts_dir = prompts_dir

    def load_instructions(self, version: str = "v3") -> str:
        path = self._prompts_dir / f"resume_extraction_{version}.txt"
        if not path.exists():
            raise FileNotFoundError(f"Prompt template not found: {path}")
        return path.read_text(encoding="utf-8").strip()
