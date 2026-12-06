from abc import ABC, abstractmethod


class LLMClient(ABC):
    """
    Interface commune pour tous les fournisseurs LLM.

    Le reste du système ne dépend pas de Gemini, OpenAI,
    Ollama ou d'un autre fournisseur.
    """

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:
        """
        Génère une réponse à partir d'un prompt système
        et d'un prompt utilisateur.
        """
        pass