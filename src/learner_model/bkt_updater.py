
import numpy as np

from core import exception_policy


class BKTUpdater:
    """
    BKT updater with an optional graded-response extension.

    Response scores:
        0.0 = incorrect
        0.5 = partially correct
        1.0 = correct

    
    """

    def __init__(
        self,
        learning_probability=exception_policy.T,
        guess_probability=exception_policy.G,
        slip_probability=exception_policy.S,
    ):
        self.T = self._validate_probability(
            learning_probability, "learning_probability"
        )
        self.G = self._validate_probability(
            guess_probability, "guess_probability"
        )
        self.S = self._validate_probability(
            slip_probability, "slip_probability"
        )

        if self.G + self.S >= 1.0:
            raise ValueError("Invalid BKT parameters: G + S must be < 1.")

    @staticmethod
    def _validate_probability(value, name):
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"{name} must be between 0 and 1. Received: {value}"
            )
        return value

    @staticmethod
    def _validate_mastery(mastery):
        mastery = float(mastery)
        if not 0.0 <= mastery <= 1.0:
            raise ValueError(
                f"mastery must be between 0 and 1. Received: {mastery}"
            )
        return mastery

    @staticmethod
    def _validate_response(response):
        try:
            response = float(response)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "response must be a number in [0, 1]."
            ) from exc

        if not 0.0 <= response <= 1.0:
            raise ValueError("response must be in [0, 1].")

        return response

    def posterior_mastery(self, mastery, response, slip: float | None = None):
        """
        Estimate mastery after observing the response,
        before applying the learning transition.

        0.0 = incorrect
        0.5 = partially correct
        1.0 = correct
        """
        L = self._validate_mastery(mastery)
        q = self._validate_response(response)

        # Determine slip to use: supplied or default self.S.
        slip_to_use = self.S if slip is None else float(slip)
        # Validate slip bounds (0 <= slip < 0.5 and G + slip < 1)
        if not (0.0 <= slip_to_use < 0.5):
            raise ValueError("slip must be in [0.0, 0.5)")
        if self.G + slip_to_use >= 1.0:
            raise ValueError("Invalid slip: G + slip must be < 1.")
        # Log slip usage for diagnostics.
        if slip is not None:
            import logging
            logging.getLogger(__name__).info("Using contextual slip: %s", slip_to_use)

        # Likelihood of the observed score under each knowledge state.
        likelihood_mastered = (
            q * (1.0 - slip_to_use) + (1.0 - q) * slip_to_use
        )
        likelihood_unmastered = (
            q * self.G + (1.0 - q) * (1.0 - self.G)
        )

        numerator = L * likelihood_mastered
        denominator = (
            numerator + (1.0 - L) * likelihood_unmastered
        )

        posterior = numerator / max(denominator, 1e-12)

        return float(np.clip(posterior, 1e-8, 1.0 - 1e-8))

    def update(self, mastery, response, slip: float | None = None):
        posterior = self.posterior_mastery(mastery, response, slip)
        # BKT learning transition
        mastery_after = posterior + (1.0 - posterior) * self.T

        return float(np.clip(mastery_after, 1e-8, 1.0 - 1e-8))

    def update_with_details(self, mastery, response, slip: float | None = None):
        mastery = self._validate_mastery(mastery)
        response = self._validate_response(response)

        posterior = self.posterior_mastery(mastery, response, slip)
        mastery_after = posterior + (1.0 - posterior) * self.T
        mastery_after = float(
            np.clip(mastery_after, 1e-8, 1.0 - 1e-8)
        )

        result = {
            "mastery_before": mastery,
            "response": response,
            "posterior_mastery": posterior,
            "mastery_after": mastery_after,
            "level_before": self.update_level(mastery),
            "level_after": self.update_level(mastery_after),
        }
        # Include slip used for diagnostics (None means default slip)
        result["slip_used"] = slip if slip is not None else self.S
        return result

    @staticmethod
    def update_level(mastery):
        mastery = float(mastery)

        if mastery >= 0.80:
            return "mastered"
        if mastery >= 0.50:
            return "developing"
        return "low"
