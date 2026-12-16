from llm_sdk import Small_LLM_Model
import numpy as np
from pydantic import BaseModel, ConfigDict
from .vocabulary import Vocabulary
from .parsing import FunctionDefinition
from . import number_rules as nr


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

    def filter_choice_logits(
            self,
            logits: list[float],
            prefix: str,
            choices: list[str]
    ) -> np.ndarray:
        """Mask all tokens that cannot continue a valid function name.

        Args:
            logits: The scores for every token from the model.
            prefix: The part of the function name genereated so far.
            choices: The strings the model can choose from.
        Returns:
            The logits with every invalid token set to negative infinity.
        """
        masked_logits = np.full(len(logits), -np.inf)
        for token_id, text in self.vocab.id_to_text.items():
            if not text:
                continue
            candidate = prefix + text
            if any(name.startswith(candidate) for name in choices):
                masked_logits[token_id] = logits[token_id]
        return masked_logits

    def generate_choice(
            self,
            tokens: list[int],
            choices: list[str]
    ) -> str:
        """Generate a function name using constrained decoding.

        At each step only tokens that keep the name a valid prefix of one
        of the function names are allowed. The chosen tokens are appended
        to 'tokens', so the caller can continue generating from there.

        Args:
            tokens: The token IDs of the imput so far. Modified in place.
            choices: The strings the model can choose from, such as
                function names or "true" and "false".

        Returns:
            The generated function name.

        Raises:
            RumtimeError: If no complete name is generated within the
                maximum number of tokens.
        """
        max_tokens = len(max(choices, key=len))
        prefix = ""
        for _ in range(max_tokens):
            logits = self.model.get_logits_from_input_ids(tokens)
            filtered_logits = self.filter_choice_logits(
                logits, prefix, choices
            )
            chosen_id = int(np.argmax(filtered_logits))
            tokens.append(chosen_id)
            chosen_text = self.vocab.id_to_text[chosen_id]
            prefix = prefix + chosen_text
            if prefix in choices:
                break
        else:
            raise RuntimeError("Could not generate a complete function"
                               f" name within {max_tokens} tokens (got"
                               f" '{prefix}')")
        return prefix

    def filter_number_logits(
            self,
            logits: list[float],
            prefix: str,
            allow_decimal: bool = True
    ) -> np.ndarray:
        """Mask all tokens that cannot continue a valid JSON number.

        A token is allowed if it extends the number, of if the number is
        already complete and the token starts with ',' or '}' to end it.

        Args:
            logits: The scores for every token from the model.
            prefix: The part of the number generated so far.
            allow_decimal: Wheter a decimal point is allowed.

        Returns:
            The logis with every invalid token set to negative infinity.
        """
        masked_logits = np.full(len(logits), -np.inf)
        prefix_complete = nr.is_complete_number(prefix, allow_decimal)
        for token_id, text in self.vocab.id_to_text.items():
            if not text:
                continue
            if nr.is_number_part(prefix + text, allow_decimal):
                masked_logits[token_id] = logits[token_id]
            elif prefix_complete and text.startswith((",", "}")):
                masked_logits[token_id] = logits[token_id]
        return masked_logits

    def generate_number(
            self,
            tokens: list[int],
            allow_decimal: bool = True
    ) -> str:
        """Generate a JSON number using constrained decoding.

        Generation stops when the model chooses a token starting with ','
        or '}'. That token is not added to 'tokens', so the caller can
        write the closing text itself.

        Args:
            tokens: The token IDs of the input so far. Modified in place.
            allow_decimal: Wheter a decimal point is allowed. Use False
                for integers.

        Returns:
            The generated number as text, such as '2' or '-3.5'.

        Raises:
            RuntimeError: If no complete number is generated within the
            maximum number of tokens.
        """
        prefix = ""
        for _ in range(25):
            logits = self.model.get_logits_from_input_ids(tokens)
            filtered_logits = self.filter_number_logits(
                logits, prefix, allow_decimal
            )
            chosen_id = int(np.argmax(filtered_logits))
            chosen_text = self.vocab.id_to_text[chosen_id]
            if chosen_text.startswith((",", "}")):
                break
            tokens.append(chosen_id)
            prefix = prefix + chosen_text
        else:
            raise RuntimeError("Could not generate a complete number"
                               f" name within 25 tokens (got '{prefix}')")
        return prefix


def create_prompt(question: str, function_text: str) -> str:
    return ("<|im_start|>system\n"
            f"{function_text}<im_end|>\n"
            "<|im_start|>user\n"
            f"{question}<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n"
            "\n"
            "</think>\n\n")


def create_function_text(definitions: list[FunctionDefinition]) -> str:
    lines: list[str] = []
    for definition in definitions:
        line = f"- {definition.name}: {definition.description}."
        lines.append(line)
    return "Available functions:\n" + "\n".join(lines)
