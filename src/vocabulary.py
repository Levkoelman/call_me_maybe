from pydantic import BaseModel
from llm_sdk import Small_LLM_Model
from typing import Self
import json


class Vocabulary(BaseModel):
    """Mapping between token IDs and their real text.

    Attributes:
        id_to_text: Maps each regular token ID to its real text.
        end_id: The token ID that marks the end of a message.
    """
    id_to_text: dict[int, str]
    end_id: int

    @classmethod
    def build_vocab(cls, model: Small_LLM_Model) -> Self:
        """Build a vocabulary from the model's tokenizer.

        Args:
            model: The language model whose tokenizer is used.

        Returns:
            A new Vocabulary with all regular tokens and the end token ID.
        """
        id_to_text: dict[int, str] = {}
        vocab_path = model.get_path_to_vocab_file()
        with open(vocab_path, "r", encoding="utf-8") as f:
            text_to_id = json.load(f)
        for token_id in text_to_id.values():
            real_text = model.decode([token_id])
            id_to_text[token_id] = real_text
        end_id = model.encode("<|im_end|>").tolist()[0][0]
        return cls(id_to_text=id_to_text, end_id=end_id)
