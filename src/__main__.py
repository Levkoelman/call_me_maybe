from llm_sdk import Small_LLM_Model
from .vocabulary import Vocabulary
from .decoder import create_prompt, ConstrainedDecoder
from .parsing import read_definitions
from numpy import argmax
import time


def main() -> None:
    # prompt = create_prompt("Reverse the string 'hello'")
    # function_names = ["fn_add_numbers", "fn_greet", "fn_reverse_string"]
    # model = Small_LLM_Model()
    # vocab = Vocabulary.build_vocab(model)
    # decoder = ConstrainedDecoder(model=model, vocab=vocab)
    # id_list = []
    # # text = decoder.generate_text(prompt)
    # token_list = model.encode(prompt + '{"name": "').tolist()[0]
    # result = decoder.generate_function_name(token_list, function_names)
    # print(result)
    definitions = read_definitions("data/input/functions_definition.json")
    print(definitions)


if __name__ == "__main__":
    main()
