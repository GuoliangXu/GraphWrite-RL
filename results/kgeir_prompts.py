"""Read the four prompt templates from their pinned upstream Python source.
Only the source syntax tree is parsed. The supplied module is never executed.
"""
import ast
import hashlib

UPSTREAM_SHA256 = "5968e6d10cb26645619bade6dd873b55a1c3cdfa177404b90a62844b13633d3c"
NAMES = {"kg_extraction_prompt", "missing_info_prompt", "question_entities_prompt", "reasoning_prompt"}


def templates(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != UPSTREAM_SHA256:
        raise ValueError("The KGEIR source file differs from the pinned upstream revision.")
    found = {}
    for node in ast.walk(ast.parse(data)):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.JoinedStr):
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in NAMES:
            found[target.id] = [part.value if isinstance(part, ast.Constant) else None
                                for part in node.value.values]
    if set(found) != NAMES:
        raise ValueError("Expected all four recorded prompt templates.")
    return found


def paragraph_line(style, position, paragraph):
    title = paragraph["title"]
    text = paragraph["paragraph_text"]
    if style == "numbered":
        return f"[{position}] {title}: {text}\n\n"
    if style == "preview":
        preview = text[:50] + "..." if len(text) > 50 else text
        return f"- {title}: {preview}\n"
    raise ValueError(f"Unknown paragraph format {style}")


def restore_model_prompts(row, source_templates):
    for call in row["model_calls"]:
        template = source_templates[call["prompt_template"]]
        arguments = []
        for value in call["prompt_arguments"]:
            if isinstance(value, dict):
                value = "".join(paragraph_line(value["format"], i + 1, row["source_exposed"][idx])
                                for i, idx in enumerate(value["paragraph_indices"]))
            arguments.append(value)
        if len(arguments) != template.count(None):
            raise ValueError("Incorrect number of prompt arguments.")
        fields = iter(arguments)
        prompt = "".join(next(fields) if part is None else part for part in template)
        if hashlib.sha256(prompt.encode("utf-8")).hexdigest() != call["prompt_sha256"]:
            raise ValueError("Reconstructed KGEIR prompt does not match the recorded input.")
        call["prompt"] = prompt
