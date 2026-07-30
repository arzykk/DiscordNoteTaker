from abc import ABC, abstractmethod
import requests


class LlmService(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        """
        Wysyła prompt do modelu i zwraca wygenerowany tekst.
        """
        raise NotImplementedError

class OllamaLlmService(LlmService):
    def __init__(
        self,
        model_name: str,
        base_url: str = "http://127.0.0.1:11434",
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")

    def generate(self, prompt: str) -> str:
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
            },
            timeout=600,
        )

        response.raise_for_status()

        data = response.json()
        result = data.get("response", "").strip()

        if not result:
            raise RuntimeError(
                "Model zwrócił pustą odpowiedź."
            )

        return result