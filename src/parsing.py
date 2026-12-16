from typing import Literal
import json

from pydantic import BaseModel, Field


class TypeSpec(BaseModel):
    """The type of a parameter or return value.

    Attributes:
        type: The name of the type.
    """
    type: Literal["number", "string", "boolean", "integer"]


class FunctionDefinition(BaseModel):
    """A function that the model can choose to call.

    Attributes:
        name: The name of the function.
        description: What the function does.
        Parameters: Maps each parameter name to its type.
        returns: The type of the return value.
    """
    name: str
    description: str
    parameters: dict[str, TypeSpec]
    returns: TypeSpec


def read_definitions(path: str) -> list[FunctionDefinition]:
    """Read function definitions form a JSON file.

    Args:
        path: Path to the JSON file withe the function definitions.

    Returns:
        The function definitions found in the file.

    Raises:
        OSError: If the file cannot be opened.
        json.JSONDecodeError: If the file does not contain valid JSON.
        ValueError: If the file does not contain a non-empty list.
        pydantic.ValidationError: If a function definition is invalid.
    """
    definitions: list[FunctionDefinition] = []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Invalid function definitions in '{path}'"
                         ": expected a list of functions")
    if not data:
        raise ValueError(f"No functions defined in '{path}'")
    for function in data:
        definition = FunctionDefinition.model_validate(function)
        definitions.append(definition)
    return definitions


class PromptEntry(BaseModel):
    """A natural_language request into a function call.

    Attributes:
        prompt: The request text. Must not be empty.
    """
    prompt: str = Field(min_length=1)


def read_prompts(path: str) -> list[PromptEntry]:
    """Read prompts from a JSON file.

    Args:
        path: Path to the JSON file with the prompts.

    Returns:
        The prompts found in the file.

    Raises:
        OSError: If the file cannot be opened.
        json.JSONDecodeError: If the file does not contain valid JSON.
        ValueError: If the file does not contain a non-empty list.
        pydanitc.ValidationError: If a promopt is invalid or empy.
    """
    prompts: list[PromptEntry] = []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Invalid prompts in '{path}': expected"
                         " a list of prompts")
    if not data:
        raise ValueError(f"No prompts defined in '{path}'")
    for raw_entry in data:
        entry = PromptEntry.model_validate(raw_entry)
        prompts.append(entry)
    return prompts
