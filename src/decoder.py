from llm_sdk import Small_LLM_Model
import numpy as np
from pydantic import BaseModel, ConfigDict
from .vocabulary import Vocabulary


class ConstrainedDecoder(BaseModel):
    """Generates text from the model, token by token.

    Attributes:
        model: The language model used for generation.
        vocab: The vocabulary with the text of each token.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: Small_LLM_Model
    vocab: Vocabulary

    def generate_text(self, prompt: str, max_range: int = 100) -> str:
        """Generate an answer from the model using greedy decoding.

        At each step the token with the highest logit is chosen and added
        to the input. Generation stops when the model produces the
        end-of-message token or when the maximum number of tokens is reached.

        Args:
            prompt: The chat-formatted prompt to start generating from.
            max_range: The maximum number of tokens to generate. Prevents
                an endless loop if the end token is never produced.

        Returns:
            The generated text, without the end-of-message token.
        """
        token_list = self.model.encode(prompt).tolist()[0]
        id_list: list[int] = []
        end_id = self.vocab.end_id
        for _ in range(max_range):
            logits = self.model.get_logits_from_input_ids(token_list)
            chosen_id = int(np.argmax(logits))
            if chosen_id == end_id:
                break
            token_list.append(chosen_id)
            id_list.append(chosen_id)
        result: str = self.model.decode(id_list)
        return result

    def filter_name_logits(
            self,
            logits: list[float],
            prefix: str,
            function_names: list[str]
    ) -> np.ndarray:
        """Mask all tokens that cannot continue a valid function name.

        Args:
            logits: The scores for every token from the model.
            prefix: The part of the function name genereated so far.
            function_names: The names of all available functions.

        Returns:
            The logits with every invalid token set to negative infinity.
        """
        masked_logits = np.full(len(logits), -np.inf)
        for token_id, text in self.vocab.id_to_text.items():
            if not text:
                continue
            candidate = prefix + text
            if any(name.startswith(candidate) for name in function_names):
                masked_logits[token_id] = logits[token_id]
        return masked_logits

    def generate_function_name(
            self,
            tokens: list[int],
            function_names: list[str]
    ) -> str:
        """Generate a function name using constrained decoding.

        At each step only tokens that keep the name a valid prefix of one
        of the function names are allowed. The chosen tokens are appended
        to 'tokens', so the caller can continue generating from there.

        Args:
            tokens: The token IDs of the imput so far. Modified in place.
            function_names: The names the model can choose from.

        Returns:
            The generated function name.

        Raises:
            RumtimeError: If no complete name is generated within the
                maximum number of tokens.
        """
        max_tokens = len(max(function_names, key=len))
        prefix = ""
        for _ in range(max_tokens):
            logits = self.model.get_logits_from_input_ids(tokens)
            filtered_logits = self.filter_name_logits(
                logits, prefix, function_names
            )
            chosen_id = int(np.argmax(filtered_logits))
            tokens.append(chosen_id)
            chosen_text = self.vocab.id_to_text[chosen_id]
            prefix = prefix + chosen_text
            if prefix in function_names:
                break
        else:
            raise RuntimeError("Could not generate a complete function"
                               f" name within {max_tokens} tokens (got"
                               f" '{prefix}')")
        return prefix


def create_prompt(question: str) -> str:
    return ("<|im_start|>user\n"
            f"{question}<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n"
            "\n"
            "</think>\n\n")
