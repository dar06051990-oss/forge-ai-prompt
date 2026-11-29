"""Check image instruction routing without importing Forge or Gradio."""
import ast
import unittest
from pathlib import Path

source = Path(__file__).resolve().parents[1] / "scripts" / "forge_ai_prompt.py"
tree = ast.parse(source.read_text(encoding="utf-8"))
names = {"IMAGE_INSTRUCTION", "IMAGE_EDIT_SYSTEM"}
nodes = [node for node in tree.body if (
    isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in names for target in node.targets)
) or (isinstance(node, ast.FunctionDef) and node.name == "_build_image_request")]
ns = {}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), ns)
build = ns["_build_image_request"]

class ImageRequestTests(unittest.TestCase):
    def test_description_only_ignores_text(self):
        self.assertEqual(build("Change background", "preset", False),
                         (ns["IMAGE_INSTRUCTION"], "preset"))

    def test_empty_text_is_description(self):
        self.assertEqual(build("   ", "preset", True),
                         (ns["IMAGE_INSTRUCTION"], "preset"))

    def test_user_changes_take_priority(self):
        instruction = "Напиши промт по картинке но с другим фоном,"
        preset = "Describe only visible objects."
        user, system = build(instruction, preset, True)
        self.assertTrue(user.endswith(instruction))
        self.assertNotIn(ns["IMAGE_INSTRUCTION"], user)
        self.assertIn("invent a suitable different", user)
        self.assertIn(preset, system)
        self.assertIn("take priority", system)
        self.assertIn("even if the preset asks for exact visual fidelity", system)

    def test_no_preset(self):
        user, system = build("Red dress", None, True)
        self.assertTrue(user.endswith("Red dress"))
        self.assertNotIn("Selected preset", system)

    def test_generation_uses_both_return_values(self):
        gen = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_generate")
        assignments = [node for node in ast.walk(gen) if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "_build_image_request"]
        self.assertEqual(len(assignments), 1)
        self.assertEqual([x.id for x in assignments[0].targets[0].elts], ["prompt", "system_prompt"])

if __name__ == "__main__":
    unittest.main()
