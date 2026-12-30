"""Keep guides and examples usable from a source checkout without network access."""
import json
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


class DocumentationTests(unittest.TestCase):
    def test_relative_markdown_links(self):
        pages = list(ROOT.glob("*.md"))
        for directory in ("docs", "examples", "src"):
            pages.extend((ROOT / directory).rglob("*.md"))
        for page in pages:
            text = page.read_text(encoding="utf-8")
            for target in re.findall(r"\]\(([^\s)]+)\)", text):
                url = urlsplit(target)
                if not url.scheme and not url.netloc and url.path:
                    path = (page.parent / unquote(url.path)).resolve()
                    self.assertTrue(path.is_relative_to(ROOT) and path.exists(),
                                    f"{page.relative_to(ROOT)} links to {target}")

    def test_workflow_connections(self):
        for workflow in EXAMPLES.rglob("*.json"):
            if workflow.name.endswith("-api.json") or workflow.name == "front-hug-frame.json":
                continue
            with self.subTest(workflow=workflow.relative_to(ROOT)):
                graph = json.loads(workflow.read_text(encoding="utf-8"))
                nodes = {node["id"]: node for node in graph["nodes"]}
                self.assertTrue(nodes)
                self.assertEqual(len(nodes), len(graph["nodes"]))
                # Packing workflows contain independent output nodes.
                links = {link[0] for link in graph["links"]}
                self.assertEqual(len(links), len(graph["links"]))
                for key, source, output, target, slot, _ in graph["links"]:
                    self.assertGreaterEqual(output, 0)
                    self.assertGreaterEqual(slot, 0)
                    self.assertIn(key, nodes[source]["outputs"][output]["links"])
                    self.assertEqual(nodes[target]["inputs"][slot]["link"], key)
                for node in nodes.values():
                    for port in node.get("inputs", []):
                        if port.get("link") is not None:
                            self.assertIn(port["link"], links)
                    for port in node.get("outputs", []):
                        for link in port.get("links") or []:
                            self.assertIn(link, links)

    def test_api_prompts_have_editable_workflows(self):
        for prompt in EXAMPLES.rglob("*-api.json"):
            with self.subTest(prompt=prompt.relative_to(ROOT)):
                workflow = prompt.with_name(prompt.name.removesuffix("-api.json") + ".json")
                graph = json.loads(workflow.read_text(encoding="utf-8"))
                api = json.loads(prompt.read_text(encoding="utf-8"))
                self.assertTrue(graph["nodes"])
                self.assertTrue(api)
                for node in api.values():
                    self.assertIn("class_type", node)
                    self.assertIn("inputs", node)
