from llm_sdk import Small_LLM_Model
from .vocabulary import Vocabulary
from .decoder import create_prompt, ConstrainedDecoder, create_function_text
from .parsing import read_definitions, read_prompts
from numpy import argmax
import time


def main() -> None:
    prompt_entries = read_prompts("data/input/function_calling_tests.json")
    definitions = read_definitions("data/input/functions_definition.json")
    definitions_by_name = {
        definition.name: definition for definition in definitions
    }
    prompts: list[str] = []
    function_text = create_function_text(definitions)
    for prompt in prompt_entries:
        new_prompt = create_prompt(prompt.prompt, function_text)
        prompts.append(new_prompt)
    function_names = [definition.name for definition in definitions]
    model = Small_LLM_Model()
    vocab = Vocabulary.build_vocab(model)
    decoder = ConstrainedDecoder(model=model, vocab=vocab)
    for prompt in prompts:
        token_list = model.encode(prompt + '{"name": "').tolist()[0]
        result = decoder.generate_choice(token_list, function_names)
        definition = definitions_by_name[result]
        token_list.extend(model.encode('", "parameters": {').tolist()[0])
        values: dict[str, str] = {}
        for index, (param_name, spec) in enumerate(definition.parameters.items()):
            if index == 0:
                text = f'"{param_name}": '
            else:
                text = f', "{param_name}": '
            token_list.extend(model.encode(text).tolist()[0])
            if spec.type == "number":
                values[param_name] = decoder.generate_number(token_list)
            elif spec.type == "integer":
                values[param_name] = decoder.generate_number(
                    token_list,
                    allow_decimal=False
                )
            elif spec.type == "boolean":
                values[param_name] = decoder.generate_choice(token_list, ["True", "False"])
            else:
                print(f"type {spec.type} not supported yet")
                break
        print(result, values)
                
    
if __name__ == "__main__":
    main()
