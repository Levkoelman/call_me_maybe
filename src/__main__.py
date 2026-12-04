from llm_sdk import Small_LLM_Model
from numpy import argmax
from typing import Any

def generate_text(
        model: Small_LLM_Model,
        prompt: str,
        max_range: int = 100
) -> Any:
    """Generate an answer from the model using greedy decoding.

    At each step the token with the highest logis is chosen and added
    to the input. Generation stops when the model produces the
    end-of-message token or when the maximum number of tokens is reached.

    Args:
        model: The languade model used to encode the promot, compute
            logits and decode the generated tokens.
        prompt: The chat-formatted prompt to start generating from.
        max_range: The maximum number of tokens to generate. Prevents
            an endless loop if the end token is never produced.

    Returns:
        The generated text, without the end-of-message token.
    """
    token_list = model.encode(prompt).tolist()[0]
    id_list = []
    end_id = model.encode("<|im_end|>").tolist()[0][0]
    for _ in range(max_range):
        logits = model.get_logits_from_input_ids(token_list)
        chosen_id = int(argmax(logits))
        if chosen_id == end_id:
            break
        token_list.append(chosen_id)
        id_list.append(chosen_id)
    return model.decode(id_list)


def main() -> None:
    prompt = ("<|im_start|>user\n"
              "What is the sum of 2 and 3?<|im_end|>\n"
              "<|im_start|>assistant\n"
              "<think>\n"
              "\n"
              "</think>\n\n")
    model = Small_LLM_Model()
    text = generate_text(model, prompt)
    print(text)


if __name__ == "__main__":
    main()
